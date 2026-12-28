//! minimind.zig — 单文件 Zig 实现的 MiniMind 从零训练。
//!
//! 这是教学优先的单文件实现：不依赖 Zig 标准库之外的任何第三方库，
//! 从 tokenizer、GEMM、Transformer 前向/反向到各训练模式全部展开写清楚。
//!
//! 阅读地图（自上而下）：
//!   01. 基础工具：日志、时间、路径
//!   02. 命令行参数与模式默认值
//!   03. Unicode 分类与 Tokenizer 加载
//!   04. 模型配置与线程池
//!   05. GEMM 数值内核
//!   06. 模型存储：ModelView / LoraView / Model / Lora / Cache（含反向梯度缓冲）
//!   07. 模型算子：LoRA 线性层、RMSNorm、RoPE、注意力、MoE
//!   08. 模型前向、反向与 CE 损失
//!   09. 优化器：梯度裁剪、AdamW
//!   10. Checkpoint 读写
//!   11. 数据与 Prompt 预处理：Dataset、chat template、pretrain/SFT/DPO 数据
//!   12. 学习率调度
//!   13. 训练模式（按顺序）
//!       13.0 ModeSetup：各模式共用的路径 / 续训 / 数据 / 线程池 / 缓存
//!       13.1 监督训练：pretrain / sft / lora（runSupervised）
//!       13.2 DPO（runDPO）
//!       13.3 GRPO（含 RL 公共函数，runGRPO）
//!       13.4 PPO（Critic + runPPO）
//!       13.5 Agentic RL（工具/多轮 rollout + runAgent）
//!       13.6 知识蒸馏（CE + 教师 KL + runDistill）
//!       13.7 Tokenizer 训练（ByteLevel BPE + runTokenizerTrain）
//!   14. 统一入口：runRL / runTrain / main
//!   15. Unicode 范围表
//!
//! 模式与入口函数速查：
//!   pretrain / sft / lora  ->  runSupervised（共享 ModeSetup）
//!   dpo                    ->  runDPO
//!   grpo / rl              ->  runGRPO
//!   ppo                    ->  runPPO
//!   agent                  ->  runAgent
//!   distill                ->  runDistill
//!   tokenizer              ->  runTokenizerTrain
//!
//! 核心约定：
//!   * 所有数据都是行主序 float32 数组；权重按 PyTorch 布局 [out_dim, in_dim] 存储
//!   * 前向/反向均为手写实现（无自动微分）
//!   * 损失函数通常把 cache.logits 原地改写成 dLogits，再交给 backwardModel
//!   * 前向激活和激活梯度都在 Cache 中：前向值按层保存，激活梯度全局复用
//!   * 训练需要的激活比推理多（反向要读），q_rope/k_rope/attn_p/ln1/ln2/act 等通过重算节省内存
//!   * 各模式默认值与 ../minimind/minimind 对应脚本保持一致
//!   * tokenizer 从 model/tokenizer.json 加载；tokenizer 训练模式可生成新的 tokenizer.json
//!
//! 编译：zig build-exe train.zig -O ReleaseFast
//! 运行：./train --mode pretrain --max_samples 1000

const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;

// ============================================================================
// 01. 基础工具：日志、时间、路径
// ============================================================================

fn writeStdout(io: Io, bytes: []const u8) void {
    Io.File.stdout().writeStreamingAll(io, bytes) catch {};
}

fn writeStderr(io: Io, bytes: []const u8) void {
    Io.File.stderr().writeStreamingAll(io, bytes) catch {};
}

fn logPrint(io: Io, comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const out = std.fmt.bufPrint(&buf, fmt, args) catch {
        writeStdout(io, "(log line too long)\n");
        return;
    };
    writeStdout(io, out);
}

fn die(io: Io, comptime fmt: []const u8, args: anytype) noreturn {
    var buf: [4096]u8 = undefined;
    const out = std.fmt.bufPrint(&buf, "error: " ++ fmt ++ "\n", args) catch "error\n";
    writeStderr(io, out);
    std.process.exit(2);
}

fn nowMillis(io: Io) i64 {
    return Io.Timestamp.now(io, .awake).toMilliseconds();
}

fn pathExists(io: Io, path: []const u8) bool {
    const f = Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

// ============================================================================
// 02. 命令行参数与模式默认值
// ============================================================================

const Mode = enum { pretrain, sft, lora, dpo, grpo, ppo, agent, distill, tokenizer };

const Args = struct {
    mode: Mode = .pretrain,
    tokenizer_path: []const u8 = "model/tokenizer.json",
    data_path: []const u8 = "dataset/pretrain_t2t_mini.jsonl",
    save_dir: []const u8 = "out",
    save_weight: []const u8 = "pretrain",
    epochs: usize = 2,
    batch_size: usize = 32,
    learning_rate: f32 = 5e-4,
    warmup_ratio: f32 = 0.0,
    accumulation_steps: usize = 8,
    grad_clip: f32 = 1.0,
    log_interval: usize = 100,
    save_interval: usize = 1000,
    hidden_size: usize = 768,
    num_hidden_layers: usize = 8,
    max_seq_len: usize = 340,
    num_attention_heads: usize = 8,
    num_key_value_heads: usize = 4,
    intermediate_size: usize = 0, // 0 表示自动计算 ceil(hidden*pi/64)*64
    seed: u64 = 42,
    max_samples: usize = 0, // 0 表示使用全部样本
    threads: usize = 0, // 0 表示使用 CPU 核数
    from_weight: []const u8 = "none",
    from_resume: bool = false,
    sft_system_ratio: f32 = 0.2,
    sft_remove_think_ratio: f32 = 0.2,
    // MoE 配置
    use_moe: bool = false,
    num_experts: usize = 4,
    num_experts_per_tok: usize = 1,
    moe_intermediate_size: usize = 0, // 0 表示复用 intermediate_size
    // LoRA 配置
    lora_rank: usize = 16,
    lora_alpha: f32 = -1, // 小于 0 时 alpha = rank（scaling = 1）
    lora_name: []const u8 = "lora_medical",
    from_lora: []const u8 = "none",
    // DPO / GRPO 公共参数
    beta: f32 = 0.15,
    // 生成 / GRPO / PPO 参数
    max_gen_len: usize = 1024,
    num_generations: usize = 6,
    loss_type: []const u8 = "cispo",
    epsilon: f32 = 0.2,
    epsilon_high: f32 = 5.0,
    thinking_ratio: f32 = 0.9,
    temperature: f32 = 0.8,
    top_k: usize = 50,
    top_p: f32 = 0.85,
    // PPO 参数
    critic_learning_rate: f32 = 5e-7,
    clip_epsilon: f32 = 0.2,
    vf_coef: f32 = 0.5,
    kl_coef: f32 = 0.02,
    gamma: f32 = 1.0,
    lam: f32 = 0.95,
    cliprange_value: f32 = 0.2,
    ppo_update_iters: usize = 2,
    early_stop_kl: f32 = 0.25,
    mini_batch_size: usize = 2,
    // Agent RL 参数
    max_total_len: usize = 2500,
    // 蒸馏参数
    from_student_weight: []const u8 = "none",
    from_teacher_weight: []const u8 = "none",
    student_hidden_size: usize = 0, // 0 表示沿用 hidden_size
    student_num_layers: usize = 0, // 0 表示沿用 num_hidden_layers
    student_use_moe: bool = false,
    teacher_hidden_size: usize = 0, // 0 表示沿用学生 hidden size
    teacher_num_layers: usize = 0, // 0 表示沿用学生层数
    teacher_use_moe: bool = true,
    alpha: f32 = 0.5,
    // Tokenizer 训练参数
    tokenizer_out: []const u8 = "model_learn_tokenizer",
    tokenizer_vocab_size: usize = 6400,
    tokenizer_special_tokens: usize = 36,
};

const ArgIter = struct {
    items: []const []const u8,
    idx: usize = 0,

    fn next(self: *ArgIter) ?[]const u8 {
        if (self.idx >= self.items.len) return null;
        const v = self.items[self.idx];
        self.idx += 1;
        return v;
    }
};

fn parseModeName(s: []const u8) ?Mode {
    if (std.mem.eql(u8, s, "pretrain")) return .pretrain;
    if (std.mem.eql(u8, s, "sft")) return .sft;
    if (std.mem.eql(u8, s, "lora")) return .lora;
    if (std.mem.eql(u8, s, "dpo")) return .dpo;
    if (std.mem.eql(u8, s, "grpo") or std.mem.eql(u8, s, "rl")) return .grpo;
    if (std.mem.eql(u8, s, "ppo")) return .ppo;
    if (std.mem.eql(u8, s, "agent") or std.mem.eql(u8, s, "agent_rl")) return .agent;
    if (std.mem.eql(u8, s, "distill") or std.mem.eql(u8, s, "distillation")) return .distill;
    if (std.mem.eql(u8, s, "tokenizer")) return .tokenizer;
    return null;
}

fn applyModeDefaults(args: *Args, mode: Mode) void {
    args.mode = mode;
    args.tokenizer_path = "model/tokenizer.json";
    switch (mode) {
        .pretrain => {
            args.data_path = "dataset/pretrain_t2t_mini.jsonl";
            args.save_weight = "pretrain";
            args.epochs = 2;
            args.batch_size = 32;
            args.learning_rate = 5e-4;
            args.accumulation_steps = 8;
            args.max_seq_len = 340;
        },
        .sft => {
            args.data_path = "dataset/sft_t2t_mini.jsonl";
            args.save_weight = "full_sft";
            args.epochs = 2;
            args.batch_size = 16;
            args.learning_rate = 1e-5;
            args.accumulation_steps = 1;
            args.max_seq_len = 768;
        },
        .lora => {
            args.data_path = "dataset/lora_medical.jsonl";
            args.save_weight = "lora_medical";
            args.lora_name = "lora_medical";
            args.epochs = 10;
            args.batch_size = 32;
            args.learning_rate = 1e-4;
            args.accumulation_steps = 1;
            args.log_interval = 10;
            args.max_seq_len = 340;
            args.lora_rank = 16;
        },
        .dpo => {
            args.data_path = "dataset/dpo.jsonl";
            args.save_weight = "dpo";
            args.epochs = 1;
            args.batch_size = 4;
            args.learning_rate = 4e-8;
            args.accumulation_steps = 1;
            args.log_interval = 100;
            args.save_interval = 100;
            args.max_seq_len = 1024;
            args.beta = 0.15;
        },
        .grpo => {
            args.data_path = "dataset/rlaif.jsonl";
            args.save_weight = "grpo";
            args.epochs = 1;
            args.batch_size = 2;
            args.learning_rate = 3e-7;
            args.accumulation_steps = 1;
            args.log_interval = 1;
            args.save_interval = 10;
            args.max_seq_len = 768;
            args.max_gen_len = 1024;
            args.num_generations = 6;
            args.beta = 0.1;
            args.loss_type = "cispo";
            args.epsilon = 0.2;
            args.epsilon_high = 5.0;
            args.thinking_ratio = 0.9;
        },
        .ppo => {
            args.data_path = "dataset/rlaif.jsonl";
            args.save_weight = "ppo_actor";
            args.epochs = 1;
            args.batch_size = 2;
            args.learning_rate = 3e-7;
            args.critic_learning_rate = 5e-7;
            args.accumulation_steps = 1;
            args.log_interval = 1;
            args.save_interval = 10;
            args.max_seq_len = 768;
            args.max_gen_len = 1024;
            args.thinking_ratio = 0.9;
            args.clip_epsilon = 0.2;
            args.vf_coef = 0.5;
            args.kl_coef = 0.02;
            args.gamma = 1.0;
            args.lam = 0.95;
            args.cliprange_value = 0.2;
            args.ppo_update_iters = 2;
            args.early_stop_kl = 0.25;
            args.mini_batch_size = 2;
        },
        .agent => {
            args.data_path = "dataset/agent_rl.jsonl";
            args.save_weight = "agent";
            args.epochs = 1;
            args.batch_size = 2;
            args.learning_rate = 3e-7;
            args.accumulation_steps = 1;
            args.log_interval = 1;
            args.save_interval = 10;
            args.max_seq_len = 1024;
            args.max_gen_len = 768;
            args.max_total_len = 2500;
            args.num_generations = 4;
            args.beta = 0.1;
            args.loss_type = "cispo";
            args.epsilon = 0.2;
            args.epsilon_high = 5.0;
            args.thinking_ratio = 0.1;
            args.temperature = 0.8;
            args.top_k = 50;
            args.top_p = 0.85;
        },
        .distill => {
            args.data_path = "dataset/sft_t2t_mini.jsonl";
            args.save_weight = "full_dist";
            args.epochs = 6;
            args.batch_size = 32;
            args.learning_rate = 5e-6;
            args.accumulation_steps = 1;
            args.log_interval = 100;
            args.save_interval = 100;
            args.max_seq_len = 340;
            args.alpha = 0.5;
            args.temperature = 1.5;
        },
        .tokenizer => {
            args.data_path = "dataset/sft_t2t_mini.jsonl";
            args.tokenizer_out = "model_learn_tokenizer";
            args.tokenizer_vocab_size = 6400;
            args.tokenizer_special_tokens = 36;
        },
    }
}

fn parseArgs(alloc: Allocator, argv: []const []const u8, io: Io) !Args {
    // 第一遍扫描先确定 --mode，使各模式默认值与参考脚本一致。
    var mode: Mode = .pretrain;
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const a = argv[i];
        if (std.mem.eql(u8, a, "--mode") and i + 1 < argv.len) {
            mode = parseModeName(argv[i + 1]) orelse die(io, "unknown mode: {s}", .{argv[i + 1]});
        } else if (std.mem.startsWith(u8, a, "--mode=")) {
            const v = a["--mode=".len..];
            mode = parseModeName(v) orelse die(io, "unknown mode: {s}", .{v});
        }
    }

    var args = Args{};
    applyModeDefaults(&args, mode);

    var it = ArgIter{ .items = argv };
    while (it.next()) |raw| {
        var flag = raw;
        var inline_value: ?[]const u8 = null;
        if (std.mem.startsWith(u8, raw, "--")) {
            if (std.mem.indexOfScalar(u8, raw, '=')) |eq| {
                flag = raw[0..eq];
                inline_value = raw[eq + 1 ..];
            }
        }
        if (std.mem.eql(u8, flag, "--help") or std.mem.eql(u8, flag, "-h")) {
            printUsage(io);
            std.process.exit(0);
        }
        const value = inline_value orelse it.next() orelse die(io, "missing value for {s}", .{flag});
        if (std.mem.eql(u8, flag, "--mode")) {
            // 已在前面的扫描中处理
        } else if (std.mem.eql(u8, flag, "--tokenizer_path")) {
            args.tokenizer_path = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--data_path")) {
            args.data_path = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--save_dir")) {
            args.save_dir = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--save_weight")) {
            args.save_weight = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--epochs")) {
            args.epochs = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--batch_size")) {
            args.batch_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--learning_rate")) {
            args.learning_rate = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--warmup_ratio")) {
            args.warmup_ratio = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--accumulation_steps")) {
            args.accumulation_steps = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--grad_clip")) {
            args.grad_clip = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--log_interval")) {
            args.log_interval = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--save_interval")) {
            args.save_interval = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--hidden_size")) {
            args.hidden_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--num_hidden_layers")) {
            args.num_hidden_layers = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--max_seq_len")) {
            args.max_seq_len = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--num_attention_heads")) {
            args.num_attention_heads = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--num_key_value_heads")) {
            args.num_key_value_heads = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--intermediate_size")) {
            args.intermediate_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--seed")) {
            args.seed = try std.fmt.parseInt(u64, value, 10);
        } else if (std.mem.eql(u8, flag, "--max_samples")) {
            args.max_samples = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--threads")) {
            args.threads = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--from_weight")) {
            args.from_weight = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--from_resume")) {
            args.from_resume = (try std.fmt.parseInt(u8, value, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--sft_system_ratio")) {
            args.sft_system_ratio = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--sft_remove_think_ratio")) {
            args.sft_remove_think_ratio = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--use_moe")) {
            args.use_moe = (try std.fmt.parseInt(u8, value, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--num_experts")) {
            args.num_experts = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--num_experts_per_tok")) {
            args.num_experts_per_tok = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--moe_intermediate_size")) {
            args.moe_intermediate_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--lora_rank")) {
            args.lora_rank = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--lora_alpha")) {
            args.lora_alpha = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--lora_name")) {
            args.lora_name = try alloc.dupe(u8, value);
            args.save_weight = args.lora_name;
        } else if (std.mem.eql(u8, flag, "--from_lora")) {
            args.from_lora = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--beta")) {
            args.beta = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--max_gen_len")) {
            args.max_gen_len = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--num_generations")) {
            args.num_generations = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--loss_type")) {
            args.loss_type = try alloc.dupe(u8, value);
            if (!std.mem.eql(u8, args.loss_type, "grpo") and !std.mem.eql(u8, args.loss_type, "cispo"))
                die(io, "loss_type must be grpo or cispo", .{});
        } else if (std.mem.eql(u8, flag, "--epsilon")) {
            args.epsilon = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--epsilon_high")) {
            args.epsilon_high = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--thinking_ratio")) {
            args.thinking_ratio = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--temperature")) {
            args.temperature = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--top_k")) {
            args.top_k = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--top_p")) {
            args.top_p = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--critic_learning_rate")) {
            args.critic_learning_rate = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--clip_epsilon")) {
            args.clip_epsilon = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--vf_coef")) {
            args.vf_coef = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--kl_coef")) {
            args.kl_coef = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--gamma")) {
            args.gamma = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--lam")) {
            args.lam = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--cliprange_value")) {
            args.cliprange_value = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--ppo_update_iters")) {
            args.ppo_update_iters = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--early_stop_kl")) {
            args.early_stop_kl = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--mini_batch_size")) {
            args.mini_batch_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--max_total_len")) {
            args.max_total_len = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--from_student_weight")) {
            args.from_student_weight = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--from_teacher_weight")) {
            args.from_teacher_weight = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--student_hidden_size")) {
            args.student_hidden_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--student_num_layers")) {
            args.student_num_layers = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--student_use_moe")) {
            args.student_use_moe = (try std.fmt.parseInt(u8, value, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--teacher_hidden_size")) {
            args.teacher_hidden_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--teacher_num_layers")) {
            args.teacher_num_layers = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--teacher_use_moe")) {
            args.teacher_use_moe = (try std.fmt.parseInt(u8, value, 10)) != 0;
        } else if (std.mem.eql(u8, flag, "--alpha")) {
            args.alpha = try std.fmt.parseFloat(f32, value);
        } else if (std.mem.eql(u8, flag, "--tokenizer_out")) {
            args.tokenizer_out = try alloc.dupe(u8, value);
        } else if (std.mem.eql(u8, flag, "--tokenizer_vocab_size")) {
            args.tokenizer_vocab_size = try std.fmt.parseInt(usize, value, 10);
        } else if (std.mem.eql(u8, flag, "--tokenizer_special_tokens")) {
            args.tokenizer_special_tokens = try std.fmt.parseInt(usize, value, 10);
        } else {
            die(io, "unknown argument: {s}", .{flag});
        }
    }

    if (args.batch_size == 0 or args.accumulation_steps == 0 or args.max_seq_len < 2 or args.epochs == 0) {
        die(io, "invalid batch_size/accumulation_steps/max_seq_len/epochs", .{});
    }
    if (args.hidden_size % args.num_attention_heads != 0) die(io, "hidden_size must be divisible by num_attention_heads", .{});
    if (args.num_attention_heads % args.num_key_value_heads != 0) die(io, "num_attention_heads must be divisible by num_key_value_heads", .{});
    if (args.use_moe and args.num_experts_per_tok != 1) die(io, "MoE currently supports num_experts_per_tok=1 (MiniMind default)", .{});
    if (args.temperature <= 0 or args.max_gen_len == 0 or args.num_generations == 0 or args.mini_batch_size == 0) {
        die(io, "temperature, max_gen_len, num_generations and mini_batch_size must be positive", .{});
    }
    if (mode == .agent and args.max_total_len < 2) die(io, "max_total_len must be >= 2", .{});
    if (mode == .distill and (args.alpha < 0 or args.alpha > 1)) die(io, "alpha must be in [0, 1]", .{});
    if (mode == .tokenizer) {
        if (args.tokenizer_special_tokens < 27) die(io, "tokenizer_special_tokens must be >= 27", .{});
        if (args.tokenizer_vocab_size <= args.tokenizer_special_tokens + 256) {
            die(io, "tokenizer_vocab_size must be greater than special tokens + 256 byte tokens", .{});
        }
    }
    if (args.lora_name.len > 0 and mode == .lora and std.mem.eql(u8, args.save_weight, "lora_medical") and !std.mem.eql(u8, args.lora_name, "lora_medical")) {
        args.save_weight = args.lora_name;
    }
    return args;
}

fn printUsage(io: Io) void {
    const usage =
        \\minimind.zig - single-file MiniMind trainer
        \\
        \\Usage: train [options]
        \\  --mode pretrain|sft|lora|dpo|grpo|rl|ppo|agent|distill|tokenizer
        \\                                 training stage (default: pretrain)
        \\  --tokenizer_path PATH          tokenizer.json (default: model/tokenizer.json)
        \\  --data_path PATH               JSONL data file (default per mode in dataset/)
        \\  --save_dir DIR                 checkpoint directory (default: out)
        \\  --save_weight NAME             checkpoint prefix (default per mode)
        \\  --from_weight PATH             initialize weights from a .bin checkpoint ("none" = random)
        \\  --from_resume 0|1              resume model + optimizer + epoch/step from *_resume.bin
        \\  --epochs N                     epochs (default per mode)
        \\  --batch_size N                 samples per micro-batch (prompts for RL)
        \\  --learning_rate F              AdamW lr (default per mode)
        \\  --warmup_ratio F               linear warmup fraction of total steps
        \\  --accumulation_steps N         gradient accumulation micro-batches
        \\  --grad_clip F                  global grad norm clip (default: 1.0)
        \\  --log_interval N               log every N steps
        \\  --save_interval N              save every N steps
        \\  --hidden_size N                hidden size (default: 768)
        \\  --num_hidden_layers N          layers (default: 8)
        \\  --num_attention_heads N        query heads (default: 8)
        \\  --num_key_value_heads N        kv heads (default: 4)
        \\  --intermediate_size N          MLP size (default: ceil(hidden*pi/64)*64)
        \\  --max_seq_len N                sequence length (default per mode)
        \\  --seed N                       random seed (default: 42)
        \\  --max_samples N                only index first N jsonl lines (0 = all)
        \\  --threads N                    compute threads (0 = cpu count)
        \\  --use_moe 0|1                  enable MoE MLP (router + experts)
        \\  --num_experts N                MoE experts (default: 4)
        \\  --num_experts_per_tok N        top-k routing (currently 1)
        \\  --moe_intermediate_size N      expert MLP size (default: intermediate_size)
        \\  --lora_rank N                  LoRA rank (default: 16)
        \\  --lora_alpha F                 LoRA alpha (default: rank, scaling=1)
        \\  --lora_name NAME               LoRA checkpoint name (default: lora_medical)
        \\  --from_lora PATH               initialize LoRA weights from an MML1 checkpoint
        \\  --beta F                       DPO beta / GRPO KL beta
        \\  --max_gen_len N                RL max generated tokens
        \\  --num_generations N            GRPO generations per prompt
        \\  --loss_type grpo|cispo         GRPO objective (default: cispo)
        \\  --epsilon F / --epsilon_high F GRPO clipping bounds
        \\  --thinking_ratio F             probability to open <think> in RL prompts
        \\  --temperature F / --top_k N / --top_p F  rollout sampling params
        \\  --critic_learning_rate F       PPO critic lr
        \\  --clip_epsilon F / --vf_coef F / --kl_coef F / --gamma F / --lam F
        \\  --cliprange_value F / --ppo_update_iters N / --early_stop_kl F
        \\  --mini_batch_size N            PPO minibatch size
        \\  --sft_system_ratio F           probability to inject a system prompt
        \\  --sft_remove_think_ratio F     probability to keep empty <think> tags
        \\  --max_total_len N              agent RL max packed sequence length (default: 2500)
        \\  --from_student_weight PATH     distillation student weights ("none" = random)
        \\  --from_teacher_weight PATH     distillation teacher weights ("none" = random)
        \\  --student_hidden_size N        student hidden size (0 = hidden_size)
        \\  --student_num_layers N         student layers (0 = num_hidden_layers)
        \\  --student_use_moe 0|1          student MoE (default: 0)
        \\  --teacher_hidden_size N        teacher hidden size (0 = student hidden)
        \\  --teacher_num_layers N         teacher layers (0 = student layers)
        \\  --teacher_use_moe 0|1          teacher MoE (default: 1)
        \\  --alpha F                      distill loss: alpha*CE + (1-alpha)*KL (default: 0.5)
        \\  --temperature F                sampling temperature (RL) / KD temperature (distill)
        \\  --tokenizer_out DIR            tokenizer training output dir (default: model_learn_tokenizer)
        \\  --tokenizer_vocab_size N       tokenizer training vocab size (default: 6400)
        \\  --tokenizer_special_tokens N   tokenizer training special token count (default: 36)
        \\
    ;
    writeStdout(io, usage);
}

// ============================================================================
// 03. Unicode 分类与 Tokenizer 加载（GPT-2 / ByteLevel 预切分正则）
// ============================================================================

const Range = struct { lo: u21, hi: u21 };

fn inRanges(comptime ranges: []const Range, cp: u21) bool {
    var lo: usize = 0;
    var hi: usize = ranges.len;
    while (lo < hi) {
        const mid = (lo + hi) / 2;
        if (cp < ranges[mid].lo) {
            hi = mid;
        } else if (cp > ranges[mid].hi) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

fn isUnicodeSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

const CharClass = enum { letter, number, space, other };

fn classifyCp(cp: u21) CharClass {
    if (isUnicodeSpace(cp)) return .space;
    if (inRanges(&letter_ranges, cp)) return .letter;
    if (inRanges(&number_ranges, cp)) return .number;
    return .other;
}

const DecodedCp = struct { cp: u21, len: usize };

fn decodeCpAt(s: []const u8, i: usize) DecodedCp {
    const b = s[i];
    if (b < 0x80) return .{ .cp = b, .len = 1 };
    const n = std.unicode.utf8ByteSequenceLength(b) catch return .{ .cp = b, .len = 1 };
    if (i + n > s.len) return .{ .cp = b, .len = 1 };
    const cp = std.unicode.utf8Decode(s[i .. i + n]) catch return .{ .cp = b, .len = 1 };
    return .{ .cp = cp, .len = n };
}

// ============================================================================
// 字节级 BPE tokenizer（tokenizer.json）
// ============================================================================

const AddedToken = struct {
    content: []const u8,
    id: u32,
    special: bool = false,
};

const MergeEntry = struct {
    rank: u32,
    merged: u32,
};

const Tokenizer = struct {
    alloc: Allocator,
    vocab: std.StringHashMap(u32),
    merges: std.AutoHashMap(u64, MergeEntry),
    added: []AddedToken,
    byte_ids: [256]u32,
    by_id: [][]const u8 = &.{},
    special_ids: []bool = &.{},
    vocab_size: u32,
    bos_id: u32 = 1,
    eos_id: u32 = 2,
    pad_id: u32 = 0,
    syms: std.ArrayList(u32) = .empty,
    next_syms: std.ArrayList(u32) = .empty,

    fn gpt2ByteMap() [256]u21 {
        var b2u: [256]u21 = undefined;
        var extra: u21 = 256;
        for (0..256) |b| {
            const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
            if (printable) {
                b2u[b] = @intCast(b);
            } else {
                b2u[b] = extra;
                extra += 1;
            }
        }
        return b2u;
    }

    fn unicodeToByte(b2u: *const [256]u21, cp: u21) !u8 {
        for (b2u, 0..) |c, b| {
            if (c == cp) return @intCast(b);
        }
        return error.InvalidTokenizerUnicode;
    }

    fn decodeKey(alloc: Allocator, b2u: *const [256]u21, key: []const u8) ![]u8 {
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(alloc);
        var i: usize = 0;
        while (i < key.len) {
            const c = decodeCpAt(key, i);
            const b = try unicodeToByte(b2u, c.cp);
            try out.append(alloc, b);
            i += c.len;
        }
        return out.toOwnedSlice(alloc);
    }

    fn load(alloc: Allocator, io: Io, path: []const u8) !Tokenizer {
        const data = try Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(64 * 1024 * 1024));
        defer alloc.free(data);
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, data, .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const model = root.get("model").?.object;

        const b2u = gpt2ByteMap();
        var tok = Tokenizer{
            .alloc = alloc,
            .vocab = std.StringHashMap(u32).init(alloc),
            .merges = std.AutoHashMap(u64, MergeEntry).init(alloc),
            .added = &.{},
            .byte_ids = undefined,
            .vocab_size = 0,
        };

        const vocab_obj = model.get("vocab").?.object;
        try tok.vocab.ensureTotalCapacity(@intCast(vocab_obj.count()));
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const raw = try decodeKey(alloc, &b2u, entry.key_ptr.*);
            const id: u32 = @intCast(entry.value_ptr.*.integer);
            try tok.vocab.put(raw, id);
        }
        tok.vocab_size = @intCast(tok.vocab.count());

        // 建立以 (left_token_id, right_token_id) 为索引的合并表。
        const merges_val = model.get("merges").?.array;
        try tok.merges.ensureTotalCapacity(@intCast(merges_val.items.len));
        var tmp = std.ArrayList(u8).empty;
        defer tmp.deinit(alloc);
        for (merges_val.items, 0..) |mv, rank| {
            var left_key: []const u8 = undefined;
            var right_key: []const u8 = undefined;
            switch (mv) {
                .array => |arr| {
                    left_key = arr.items[0].string;
                    right_key = arr.items[1].string;
                },
                .string => |s| {
                    const sp = std.mem.indexOfScalar(u8, s, ' ') orelse return error.InvalidTokenizerMerges;
                    left_key = s[0..sp];
                    right_key = s[sp + 1 ..];
                },
                else => return error.InvalidTokenizerMerges,
            }
            tmp.clearRetainingCapacity();
            try tmp.ensureTotalCapacity(alloc, left_key.len + right_key.len);
            // 把左右两个 token 还原成原始字节串。
            var left_raw = std.ArrayList(u8).empty;
            defer left_raw.deinit(alloc);
            var right_raw = std.ArrayList(u8).empty;
            defer right_raw.deinit(alloc);
            {
                var i: usize = 0;
                while (i < left_key.len) {
                    const c = decodeCpAt(left_key, i);
                    try left_raw.append(alloc, try unicodeToByte(&b2u, c.cp));
                    i += c.len;
                }
                i = 0;
                while (i < right_key.len) {
                    const c = decodeCpAt(right_key, i);
                    try right_raw.append(alloc, try unicodeToByte(&b2u, c.cp));
                    i += c.len;
                }
            }
            const lid = tok.vocab.get(left_raw.items) orelse return error.InvalidTokenizerMerges;
            const rid = tok.vocab.get(right_raw.items) orelse return error.InvalidTokenizerMerges;
            tmp.appendSliceAssumeCapacity(left_raw.items);
            tmp.appendSliceAssumeCapacity(right_raw.items);
            const merged_id = tok.vocab.get(tmp.items) orelse return error.InvalidTokenizerMerges;
            const key = (@as(u64, lid) << 32) | @as(u64, rid);
            try tok.merges.put(key, .{ .rank = @intCast(rank), .merged = merged_id });
        }

        // 新增（特殊）token。
        const added_val = root.get("added_tokens").?.array;
        const added_buf = try alloc.alloc(AddedToken, added_val.items.len);
        for (added_val.items, 0..) |av, idx| {
            const obj = av.object;
            var special = false;
            if (obj.get("special")) |sv| {
                if (sv == .bool) special = sv.bool;
            }
            added_buf[idx] = .{
                .content = try alloc.dupe(u8, obj.get("content").?.string),
                .id = @intCast(obj.get("id").?.integer),
                .special = special,
            };
        }
        tok.added = added_buf;

        // 反向 id -> 原始字节表，用于解码，并记录特殊 token 标记。
        tok.by_id = try alloc.alloc([]const u8, tok.vocab_size);
        tok.special_ids = try alloc.alloc(bool, tok.vocab_size);
        @memset(tok.special_ids, false);
        var vit2 = tok.vocab.iterator();
        while (vit2.next()) |e| {
            const id: usize = @intCast(e.value_ptr.*);
            if (id < tok.by_id.len) tok.by_id[id] = e.key_ptr.*;
        }
        for (added_buf) |t| {
            if (t.special and t.id < tok.special_ids.len) tok.special_ids[t.id] = true;
        }

        // 字节级字母表：词表中必须包含全部 256 个单字节 token。
        for (0..256) |b| {
            const single = [_]u8{@intCast(b)};
            tok.byte_ids[b] = tok.vocab.get(&single) orelse return error.InvalidTokenizerAlphabet;
        }

        // MiniMind 特殊 token id（与 tokenizer_config.json 保持一致）。
        tok.pad_id = tok.vocab.get("<|endoftext|>") orelse 0;
        tok.bos_id = tok.vocab.get("<|im_start|>") orelse 1;
        tok.eos_id = tok.vocab.get("<|im_end|>") orelse 2;
        return tok;
    }

    fn decodeInto(self: *Tokenizer, ids: []const u32, out: *std.ArrayList(u8), skip_special: bool) !void {
        for (ids) |id| {
            if (id >= self.by_id.len) continue;
            if (skip_special and self.special_ids[id]) continue;
            try out.appendSlice(self.alloc, self.by_id[id]);
        }
    }

    fn encodeInto(self: *Tokenizer, text: []const u8, out: *std.ArrayList(u32), limit: usize) !void {
        var seg_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (out.items.len >= limit) return;
            if (text[i] == '<') {
                var best: ?AddedToken = null;
                for (self.added) |t| {
                    if (text.len - i >= t.content.len and std.mem.eql(u8, text[i .. i + t.content.len], t.content)) {
                        if (best == null or t.content.len > best.?.content.len) best = t;
                    }
                }
                if (best) |t| {
                    if (i > seg_start) try self.pretokenizeRange(text[seg_start..i], out, limit);
                    if (out.items.len >= limit) return;
                    try out.append(self.alloc, t.id);
                    i += t.content.len;
                    seg_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if (seg_start < text.len and out.items.len < limit) {
            try self.pretokenizeRange(text[seg_start..], out, limit);
        }
    }

    fn pretokenizeRange(self: *Tokenizer, bytes: []const u8, out: *std.ArrayList(u32), limit: usize) !void {
        var i: usize = 0;
        while (i < bytes.len and out.items.len < limit) {
            // GPT-2 缩写模式：'s|'t|'re|'ve|'m|'ll|'d（区分大小写）。
            if (bytes[i] == '\'') {
                const contractions = [_][]const u8{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
                var matched = false;
                for (contractions) |pat| {
                    if (i + pat.len <= bytes.len and std.mem.eql(u8, bytes[i .. i + pat.len], pat)) {
                        try self.bpePiece(bytes[i .. i + pat.len], out);
                        i += pat.len;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }

            const c = decodeCpAt(bytes, i);
            // 正则允许在字母/数字/符号前保留一个可选的 ASCII 空格。
            if (bytes[i] == ' ' and i + 1 < bytes.len) {
                const nc = decodeCpAt(bytes, i + 1);
                const ncl = classifyCp(nc.cp);
                if (ncl != .space) {
                    var k = i + 1;
                    while (k < bytes.len) {
                        const cc = decodeCpAt(bytes, k);
                        if (classifyCp(cc.cp) != ncl) break;
                        k += cc.len;
                    }
                    try self.bpePiece(bytes[i..k], out);
                    i = k;
                    continue;
                }
            }

            const cl = classifyCp(c.cp);
            switch (cl) {
                .letter, .number, .other => {
                    var k = i + c.len;
                    while (k < bytes.len) {
                        const cc = decodeCpAt(bytes, k);
                        if (classifyCp(cc.cp) != cl) break;
                        k += cc.len;
                    }
                    try self.bpePiece(bytes[i..k], out);
                    i = k;
                },
                .space => {
                    var k = i;
                    var count: usize = 0;
                    var last_start = i;
                    while (k < bytes.len) {
                        const cc = decodeCpAt(bytes, k);
                        if (classifyCp(cc.cp) != .space) break;
                        last_start = k;
                        count += 1;
                        k += cc.len;
                    }
                    // \s+(?!\S)|\s+：如果空白段后面还有非空白，
                    // 则把最后一个空白留给下一段。
                    if (k == bytes.len or count == 1) {
                        try self.bpePiece(bytes[i..k], out);
                        i = k;
                    } else {
                        try self.bpePiece(bytes[i..last_start], out);
                        i = last_start;
                    }
                },
            }
        }
    }

    fn bpePiece(self: *Tokenizer, piece: []const u8, out: *std.ArrayList(u32)) !void {
        if (piece.len == 0) return;
        self.syms.clearRetainingCapacity();
        try self.syms.ensureTotalCapacity(self.alloc, piece.len);
        for (piece) |b| self.syms.appendAssumeCapacity(self.byte_ids[b]);

        while (self.syms.items.len > 1) {
            const items = self.syms.items;
            var best_key: u64 = 0;
            var best_rank: u32 = std.math.maxInt(u32);
            var best_merged: u32 = 0;
            var found = false;
            var i: usize = 0;
            while (i + 1 < items.len) : (i += 1) {
                const key = (@as(u64, items[i]) << 32) | @as(u64, items[i + 1]);
                if (self.merges.get(key)) |e| {
                    if (e.rank < best_rank) {
                        best_rank = e.rank;
                        best_key = key;
                        best_merged = e.merged;
                        found = true;
                    }
                }
            }
            if (!found) break;

            self.next_syms.clearRetainingCapacity();
            try self.next_syms.ensureTotalCapacity(self.alloc, items.len);
            i = 0;
            while (i < items.len) {
                if (i + 1 < items.len) {
                    const key = (@as(u64, items[i]) << 32) | @as(u64, items[i + 1]);
                    if (key == best_key) {
                        self.next_syms.appendAssumeCapacity(best_merged);
                        i += 2;
                        continue;
                    }
                }
                self.next_syms.appendAssumeCapacity(items[i]);
                i += 1;
            }
            const tmp = self.syms;
            self.syms = self.next_syms;
            self.next_syms = tmp;
        }
        try out.appendSlice(self.alloc, self.syms.items);
    }
};

// ============================================================================
// 04. 模型配置与线程池
// ============================================================================

const Config = struct {
    hidden: usize,
    layers: usize,
    vocab: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    intermediate: usize,
    max_seq: usize,
    rope_theta: f32,
    rms_eps: f32,
    n_rep: usize,
    kv_dim: usize,
    // MoE 配置
    use_moe: bool = false,
    num_experts: usize = 4,
    topk: usize = 1,
    moe_inter: usize = 0,
    norm_topk_prob: bool = true,
    router_aux_coef: f32 = 5e-4,
    // LoRA（0 表示关闭）
    lora_rank: usize = 0,
    lora_scale: f32 = 1.0,

    fn actDim(self: Config) usize {
        return if (self.use_moe) self.moe_inter else self.intermediate;
    }

    fn initWith(args: Args, tok: *const Tokenizer, hidden: usize, layers: usize, use_moe: bool) Config {
        const n_heads = args.num_attention_heads;
        const head_dim = hidden / n_heads;
        const intermediate = if (args.intermediate_size != 0)
            args.intermediate_size
        else
            @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(hidden)) * std.math.pi / 64.0))) * 64;
        const lora_rank = if (args.mode == .lora) args.lora_rank else 0;
        const lora_scale: f32 = if (lora_rank == 0) 1.0 else if (args.lora_alpha < 0) 1.0 else args.lora_alpha / @as(f32, @floatFromInt(lora_rank));
        const max_seq = if (args.mode == .grpo or args.mode == .ppo)
            args.max_seq_len + args.max_gen_len
        else if (args.mode == .agent)
            @max(args.max_total_len, args.max_seq_len + args.max_gen_len)
        else
            args.max_seq_len;
        return .{
            .hidden = hidden,
            .layers = layers,
            .vocab = @intCast(tok.vocab_size),
            .n_heads = n_heads,
            .n_kv_heads = args.num_key_value_heads,
            .head_dim = head_dim,
            .intermediate = intermediate,
            .max_seq = max_seq,
            .rope_theta = 1e6,
            .rms_eps = 1e-6,
            .n_rep = n_heads / args.num_key_value_heads,
            .kv_dim = args.num_key_value_heads * head_dim,
            .use_moe = use_moe,
            .num_experts = args.num_experts,
            .topk = args.num_experts_per_tok,
            .moe_inter = if (args.moe_intermediate_size != 0) args.moe_intermediate_size else intermediate,
            .norm_topk_prob = true,
            .router_aux_coef = 5e-4,
            .lora_rank = lora_rank,
            .lora_scale = lora_scale,
        };
    }

    fn init(args: Args, tok: *const Tokenizer) Config {
        return initWith(args, tok, args.hidden_size, args.num_hidden_layers, args.use_moe);
    }
};

const TaskFn = *const fn (ctx: *anyopaque, tid: usize, n_threads: usize) void;

const Pool = struct {
    io: Io,
    n_threads: usize,
    mutex: Io.Mutex = .init,
    cond_work: Io.Condition = .init,
    cond_done: Io.Condition = .init,
    gen: u64 = 0,
    pending: usize = 0,
    shutdown: bool = false,
    task: ?struct { func: TaskFn, ctx: *anyopaque } = null,
    threads: []std.Thread = &.{},

    fn init(io: Io, alloc: Allocator, requested: usize) !*Pool {
        const cpu = std.Thread.getCpuCount() catch 1;
        var n = if (requested == 0) cpu else requested;
        if (n < 1) n = 1;
        const p = try alloc.create(Pool);
        p.* = .{ .io = io, .n_threads = n };
        if (n > 1) {
            p.threads = try alloc.alloc(std.Thread, n - 1);
            for (0..n - 1) |i| {
                p.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ p, i + 1 });
            }
        }
        return p;
    }

    fn workerMain(p: *Pool, tid: usize) void {
        var local_gen: u64 = 0;
        while (true) {
            p.mutex.lockUncancelable(p.io);
            while (p.gen == local_gen and !p.shutdown) {
                p.cond_work.waitUncancelable(p.io, &p.mutex);
            }
            if (p.shutdown) {
                p.mutex.unlock(p.io);
                return;
            }
            local_gen = p.gen;
            const task = p.task.?;
            p.mutex.unlock(p.io);
            task.func(task.ctx, tid, p.n_threads);
            p.mutex.lockUncancelable(p.io);
            p.pending -= 1;
            if (p.pending == 0) p.cond_done.signal(p.io);
            p.mutex.unlock(p.io);
        }
    }

    fn run(p: *Pool, ctx: *anyopaque, func: TaskFn) void {
        if (p.n_threads == 1) {
            func(ctx, 0, 1);
            return;
        }
        p.mutex.lockUncancelable(p.io);
        p.task = .{ .func = func, .ctx = ctx };
        p.gen += 1;
        p.pending = p.n_threads - 1;
        p.cond_work.broadcast(p.io);
        p.mutex.unlock(p.io);
        func(ctx, 0, p.n_threads);
        p.mutex.lockUncancelable(p.io);
        while (p.pending != 0) p.cond_done.waitUncancelable(p.io, &p.mutex);
        p.mutex.unlock(p.io);
    }

    fn deinit(p: *Pool) void {
        if (p.n_threads > 1) {
            p.mutex.lockUncancelable(p.io);
            p.shutdown = true;
            p.cond_work.broadcast(p.io);
            p.mutex.unlock(p.io);
            for (p.threads) |t| t.join();
        }
    }
};

// ============================================================================
// 05. GEMM 内核（模型中真正的计算核心）
// ============================================================================
//
// 权重布局与 PyTorch 相同：W 的形状为 [out_dim, in_dim]。
//   前向：      y[M,out]   = x[M,in] @ W[out,in]^T        （gemmNT）
//   反向 dx：   dx[M,in]   = dy[M,out] @ W[out,in]        （gemmNN）
//   反向 dW：   dW[out,in] = dy[M,out]^T @ x[M,in]        （gemmTN）
// 三个内核都把连续的内维放在 SIMD lane 中（8 个 f32）。

const V8 = @Vector(8, f32);

inline fn load8(p: []const f32, idx: usize) V8 {
    return p[idx..][0..8].*;
}

inline fn store8(p: []f32, idx: usize, v: V8) void {
    p[idx..][0..8].* = v;
}

inline fn dotSlice(a: []const f32, b: []const f32, n: usize) f32 {
    var acc: V8 = @splat(0);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        acc = @mulAdd(V8, load8(a, i), load8(b, i), acc);
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) sum += a[i] * b[i];
    return sum;
}

inline fn axpySlice(dst: []f32, src: []const f32, alpha: f32, n: usize) void {
    const av: V8 = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        store8(dst, i, @mulAdd(V8, load8(src, i), av, load8(dst, i)));
    }
    while (i < n) : (i += 1) dst[i] += src[i] * alpha;
}

const GemmNTArgs = struct {
    c: []f32,
    a: []const f32,
    b: []const f32,
    M: usize,
    N: usize,
    K: usize,
    accumulate: bool,
    scale: f32 = 1.0,
    m_tiles: usize,
    n_tiles: usize,
};

fn gemmNTTask(ctx: *anyopaque, tid: usize, n_threads: usize) void {
    const args: *GemmNTArgs = @ptrCast(@alignCast(ctx));
    const M = args.M;
    const N = args.N;
    const K = args.K;
    const total = args.m_tiles * args.n_tiles;
    const start = total * tid / n_threads;
    const end = total * (tid + 1) / n_threads;
    for (start..end) |tile| {
        const mb = tile / args.n_tiles;
        const nb = tile % args.n_tiles;
        const m0 = mb * 4;
        const n0 = nb * 2;
        if (m0 + 4 <= M and n0 + 2 <= N) {
            var acc: [4][2]V8 = undefined;
            inline for (0..4) |r| {
                acc[r][0] = @splat(0);
                acc[r][1] = @splat(0);
            }
            var k: usize = 0;
            while (k + 8 <= K) : (k += 8) {
                const a0 = load8(args.a, (m0 + 0) * K + k);
                const a1 = load8(args.a, (m0 + 1) * K + k);
                const a2 = load8(args.a, (m0 + 2) * K + k);
                const a3 = load8(args.a, (m0 + 3) * K + k);
                const b0 = load8(args.b, (n0 + 0) * K + k);
                const b1 = load8(args.b, (n0 + 1) * K + k);
                acc[0][0] = @mulAdd(V8, a0, b0, acc[0][0]);
                acc[0][1] = @mulAdd(V8, a0, b1, acc[0][1]);
                acc[1][0] = @mulAdd(V8, a1, b0, acc[1][0]);
                acc[1][1] = @mulAdd(V8, a1, b1, acc[1][1]);
                acc[2][0] = @mulAdd(V8, a2, b0, acc[2][0]);
                acc[2][1] = @mulAdd(V8, a2, b1, acc[2][1]);
                acc[3][0] = @mulAdd(V8, a3, b0, acc[3][0]);
                acc[3][1] = @mulAdd(V8, a3, b1, acc[3][1]);
            }
            var sums: [4][2]f32 = undefined;
            inline for (0..4) |r| {
                sums[r][0] = @reduce(.Add, acc[r][0]);
                sums[r][1] = @reduce(.Add, acc[r][1]);
            }
            while (k < K) : (k += 1) {
                inline for (0..4) |r| {
                    const av = args.a[(m0 + r) * K + k];
                    sums[r][0] += av * args.b[(n0 + 0) * K + k];
                    sums[r][1] += av * args.b[(n0 + 1) * K + k];
                }
            }
            inline for (0..4) |r| {
                const idx0 = (m0 + r) * N + n0;
                if (args.accumulate) {
                    args.c[idx0 + 0] += sums[r][0] * args.scale;
                    args.c[idx0 + 1] += sums[r][1] * args.scale;
                } else {
                    args.c[idx0 + 0] = sums[r][0] * args.scale;
                    args.c[idx0 + 1] = sums[r][1] * args.scale;
                }
            }
        } else {
            var mr = m0;
            while (mr < @min(m0 + 4, M)) : (mr += 1) {
                var nc = n0;
                while (nc < @min(n0 + 2, N)) : (nc += 1) {
                    const v = dotSlice(args.a[mr * K ..][0..K], args.b[nc * K ..][0..K], K) * args.scale;
                    const idx = mr * N + nc;
                    if (args.accumulate) args.c[idx] += v else args.c[idx] = v;
                }
            }
        }
    }
}

fn gemmNT(pool: *Pool, c: []f32, a: []const f32, b: []const f32, M: usize, N: usize, K: usize, accumulate: bool, scale: f32) void {
    if (M == 0 or N == 0 or K == 0) return;
    var args = GemmNTArgs{
        .c = c,
        .a = a,
        .b = b,
        .M = M,
        .N = N,
        .K = K,
        .accumulate = accumulate,
        .scale = scale,
        .m_tiles = (M + 3) / 4,
        .n_tiles = (N + 1) / 2,
    };
    pool.run(@ptrCast(&args), gemmNTTask);
}

const GemmNNArgs = struct {
    c: []f32,
    a: []const f32,
    b: []const f32,
    M: usize,
    Kdim: usize,
    Ninner: usize,
    accumulate: bool,
    scale: f32 = 1.0,
    m_tiles: usize,
    k_tiles: usize,
};

fn gemmNNTask(ctx: *anyopaque, tid: usize, n_threads: usize) void {
    const args: *GemmNNArgs = @ptrCast(@alignCast(ctx));
    const M = args.M;
    const Kdim = args.Kdim;
    const Ninner = args.Ninner;
    const total = args.m_tiles * args.k_tiles;
    const start = total * tid / n_threads;
    const end = total * (tid + 1) / n_threads;
    for (start..end) |tile| {
        const mb = tile / args.k_tiles;
        const kb = tile % args.k_tiles;
        const m0 = mb * 4;
        const k0 = kb * 16;
        if (m0 + 4 <= M and k0 + 16 <= Kdim) {
            var acc: [4][2]V8 = undefined;
            inline for (0..4) |r| {
                acc[r][0] = @splat(0);
                acc[r][1] = @splat(0);
            }
            for (0..Ninner) |n| {
                const b0 = load8(args.b, n * Kdim + k0);
                const b1 = load8(args.b, n * Kdim + k0 + 8);
                inline for (0..4) |r| {
                    const av: V8 = @splat(args.a[(m0 + r) * Ninner + n]);
                    acc[r][0] = @mulAdd(V8, av, b0, acc[r][0]);
                    acc[r][1] = @mulAdd(V8, av, b1, acc[r][1]);
                }
            }
            inline for (0..4) |r| {
                const idx = (m0 + r) * Kdim + k0;
                if (args.accumulate) {
                    store8(args.c, idx, load8(args.c, idx) + acc[r][0] * @as(V8, @splat(args.scale)));
                    store8(args.c, idx + 8, load8(args.c, idx + 8) + acc[r][1] * @as(V8, @splat(args.scale)));
                } else {
                    store8(args.c, idx, acc[r][0] * @as(V8, @splat(args.scale)));
                    store8(args.c, idx + 8, acc[r][1] * @as(V8, @splat(args.scale)));
                }
            }
        } else {
            var mr = m0;
            while (mr < @min(m0 + 4, M)) : (mr += 1) {
                var kc = k0;
                while (kc < @min(k0 + 16, Kdim)) : (kc += 1) {
                    var sum: f32 = 0;
                    for (0..Ninner) |n| {
                        sum += args.a[mr * Ninner + n] * args.b[n * Kdim + kc];
                    }
                    sum *= args.scale;
                    const idx = mr * Kdim + kc;
                    if (args.accumulate) args.c[idx] += sum else args.c[idx] = sum;
                }
            }
        }
    }
}

fn gemmNN(pool: *Pool, c: []f32, a: []const f32, b: []const f32, M: usize, Kdim: usize, Ninner: usize, accumulate: bool, scale: f32) void {
    if (M == 0 or Kdim == 0 or Ninner == 0) return;
    var args = GemmNNArgs{
        .c = c,
        .a = a,
        .b = b,
        .M = M,
        .Kdim = Kdim,
        .Ninner = Ninner,
        .accumulate = accumulate,
        .scale = scale,
        .m_tiles = (M + 3) / 4,
        .k_tiles = (Kdim + 15) / 16,
    };
    pool.run(@ptrCast(&args), gemmNNTask);
}

const GemmTNArgs = struct {
    c: []f32,
    a: []const f32,
    x: []const f32,
    Nrows: usize,
    Kdim: usize,
    M: usize,
    scale: f32 = 1.0,
    n_tiles: usize,
    k_tiles: usize,
};

fn gemmTNTask(ctx: *anyopaque, tid: usize, n_threads: usize) void {
    const args: *GemmTNArgs = @ptrCast(@alignCast(ctx));
    const Nrows = args.Nrows;
    const Kdim = args.Kdim;
    const M = args.M;
    const total = args.n_tiles * args.k_tiles;
    const start = total * tid / n_threads;
    const end = total * (tid + 1) / n_threads;
    for (start..end) |tile| {
        const nb = tile / args.k_tiles;
        const kb = tile % args.k_tiles;
        const n0 = nb * 4;
        const k0 = kb * 16;
        if (n0 + 4 <= Nrows and k0 + 16 <= Kdim) {
            var acc: [4][2]V8 = undefined;
            inline for (0..4) |r| {
                acc[r][0] = @splat(0);
                acc[r][1] = @splat(0);
            }
            for (0..M) |m| {
                const x0 = load8(args.x, m * Kdim + k0);
                const x1 = load8(args.x, m * Kdim + k0 + 8);
                inline for (0..4) |r| {
                    const av: V8 = @splat(args.a[m * Nrows + n0 + r]);
                    acc[r][0] = @mulAdd(V8, av, x0, acc[r][0]);
                    acc[r][1] = @mulAdd(V8, av, x1, acc[r][1]);
                }
            }
            inline for (0..4) |r| {
                const idx = (n0 + r) * Kdim + k0;
                const sv: V8 = @splat(args.scale);
                store8(args.c, idx, load8(args.c, idx) + acc[r][0] * sv);
                store8(args.c, idx + 8, load8(args.c, idx + 8) + acc[r][1] * sv);
            }
        } else {
            var nr = n0;
            while (nr < @min(n0 + 4, Nrows)) : (nr += 1) {
                var kc = k0;
                while (kc < @min(k0 + 16, Kdim)) : (kc += 1) {
                    var sum: f32 = 0;
                    for (0..M) |m| {
                        sum += args.a[m * Nrows + nr] * args.x[m * Kdim + kc];
                    }
                    args.c[nr * Kdim + kc] += sum * args.scale;
                }
            }
        }
    }
}

fn gemmTN(pool: *Pool, c: []f32, a: []const f32, x: []const f32, Nrows: usize, Kdim: usize, M: usize, scale: f32) void {
    if (Nrows == 0 or Kdim == 0 or M == 0) return;
    var args = GemmTNArgs{
        .c = c,
        .a = a,
        .x = x,
        .Nrows = Nrows,
        .Kdim = Kdim,
        .M = M,
        .scale = scale,
        .n_tiles = (Nrows + 3) / 4,
        .k_tiles = (Kdim + 15) / 16,
    };
    pool.run(@ptrCast(&args), gemmTNTask);
}

// ============================================================================
// 06. 模型存储：ModelView / LoraView / Model / Lora / Cache
// ============================================================================

const MlpViews = struct {
    gate: []f32,
    up: []f32,
    down: []f32,

    fn empty() MlpViews {
        return .{ .gate = &.{}, .up = &.{}, .down = &.{} };
    }
};

const LayerViews = struct {
    q: []f32, // [hidden, hidden]
    k: []f32, // [kv_dim, hidden]
    v: []f32, // [kv_dim, hidden]
    o: []f32, // [hidden, hidden]
    q_norm: []f32, // [head_dim]
    k_norm: []f32, // [head_dim]
    in_ln: []f32, // [hidden]
    post_ln: []f32, // [hidden]
    gate: []f32, // dense MLP: [inter, hidden]（MoE 模式下为空）
    up: []f32, // dense MLP: [inter, hidden]（MoE 模式下为空）
    down: []f32, // dense MLP: [hidden, inter]（MoE 模式下为空）
    router: []f32, // MoE gate: [num_experts, hidden]（dense 模式下为空）
    experts: []MlpViews, // MoE experts（dense 模式下为空）

    fn empty() LayerViews {
        return .{
            .q = &.{},
            .k = &.{},
            .v = &.{},
            .o = &.{},
            .q_norm = &.{},
            .k_norm = &.{},
            .in_ln = &.{},
            .post_ln = &.{},
            .gate = &.{},
            .up = &.{},
            .down = &.{},
            .router = &.{},
            .experts = &.{},
        };
    }
};

const ModelView = struct {
    embed: []f32, // [vocab, hidden]（与 lm_head 共享）
    layers: []LayerViews,
    norm: []f32, // [hidden]

    fn empty() ModelView {
        return .{ .embed = &.{}, .layers = &.{}, .norm = &.{} };
    }

    fn paramCount(cfg: Config) usize {
        const attn_norm = cfg.hidden * cfg.hidden * 2 +
            cfg.kv_dim * cfg.hidden * 2 +
            cfg.head_dim * 2 +
            cfg.hidden * 2;
        const mlp = if (cfg.use_moe)
            cfg.num_experts * cfg.hidden + cfg.num_experts * cfg.moe_inter * cfg.hidden * 3
        else
            cfg.intermediate * cfg.hidden * 3;
        return cfg.vocab * cfg.hidden + cfg.layers * (attn_norm + mlp) + cfg.hidden;
    }

    fn build(alloc: Allocator, buf: []f32, cfg: Config) !ModelView {
        std.debug.assert(buf.len == ModelView.paramCount(cfg));
        var off: usize = 0;
        const embed_len = cfg.vocab * cfg.hidden;
        const embed = buf[off .. off + embed_len];
        off += embed_len;
        const layers = try alloc.alloc(LayerViews, cfg.layers);
        const q_len = cfg.hidden * cfg.hidden;
        const k_len = cfg.kv_dim * cfg.hidden;
        for (0..cfg.layers) |li| {
            var lv: LayerViews = undefined;
            lv.q = buf[off .. off + q_len];
            off += q_len;
            lv.k = buf[off .. off + k_len];
            off += k_len;
            lv.v = buf[off .. off + k_len];
            off += k_len;
            lv.o = buf[off .. off + q_len];
            off += q_len;
            lv.q_norm = buf[off .. off + cfg.head_dim];
            off += cfg.head_dim;
            lv.k_norm = buf[off .. off + cfg.head_dim];
            off += cfg.head_dim;
            lv.in_ln = buf[off .. off + cfg.hidden];
            off += cfg.hidden;
            lv.post_ln = buf[off .. off + cfg.hidden];
            off += cfg.hidden;
            if (cfg.use_moe) {
                lv.gate = buf[off..off];
                lv.up = buf[off..off];
                lv.down = buf[off..off];
                lv.router = buf[off .. off + cfg.num_experts * cfg.hidden];
                off += cfg.num_experts * cfg.hidden;
                const experts = try alloc.alloc(MlpViews, cfg.num_experts);
                for (0..cfg.num_experts) |ei| {
                    var ev: MlpViews = undefined;
                    const ih_len = cfg.moe_inter * cfg.hidden;
                    ev.gate = buf[off .. off + ih_len];
                    off += ih_len;
                    ev.up = buf[off .. off + ih_len];
                    off += ih_len;
                    ev.down = buf[off .. off + cfg.hidden * cfg.moe_inter];
                    off += cfg.hidden * cfg.moe_inter;
                    experts[ei] = ev;
                }
                lv.experts = experts;
            } else {
                const ih_len = cfg.intermediate * cfg.hidden;
                lv.gate = buf[off .. off + ih_len];
                off += ih_len;
                lv.up = buf[off .. off + ih_len];
                off += ih_len;
                lv.down = buf[off .. off + cfg.hidden * cfg.intermediate];
                off += cfg.hidden * cfg.intermediate;
                lv.router = buf[off..off];
                lv.experts = &.{};
            }
            layers[li] = lv;
        }
        const norm = buf[off .. off + cfg.hidden];
        off += cfg.hidden;
        std.debug.assert(off == buf.len);
        return .{ .embed = embed, .layers = layers, .norm = norm };
    }
};

const LoraKind = enum(u2) { q = 0, k = 1, v = 2, o = 3 };

const LoraView = struct {
    layer: usize,
    kind: LoraKind,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    a: []f32, // [rank, in_dim]
    b: []f32, // [out_dim, rank]
    ga: []f32,
    gb: []f32,
    ma: []f32,
    mb: []f32,
    va: []f32,
    vb: []f32,
};

const Lora = struct {
    rank: usize,
    scale: f32,
    params: []f32,
    grads: []f32,
    m: []f32,
    v: []f32,
    targets: []LoraView,
    target_map: []i32, // layers * 4，没有目标时为 -1
    step: u64 = 0,

    fn get(self: *Lora, layer: usize, kind: LoraKind) ?*LoraView {
        const idx = self.target_map[layer * 4 + @backingInt(kind)];
        if (idx < 0) return null;
        return &self.targets[@intCast(idx)];
    }

    fn init(alloc: Allocator, cfg: Config, rank: usize, scale: f32, seed: u64) !Lora {
        const kv_square = cfg.kv_dim == cfg.hidden;
        const per_layer: usize = 2 + @as(usize, if (kv_square) 2 else 0);
        const n_targets = cfg.layers * per_layer;
        const total_params = cfg.layers * (2 * rank * cfg.hidden * 2 + @as(usize, if (kv_square) 2 * rank * cfg.hidden * 2 else 0));
        var params = try alloc.alloc(f32, total_params);
        var grads = try alloc.alloc(f32, total_params);
        var m = try alloc.alloc(f32, total_params);
        var v = try alloc.alloc(f32, total_params);
        @memset(grads, 0);
        @memset(m, 0);
        @memset(v, 0);
        const targets = try alloc.alloc(LoraView, n_targets);
        const target_map = try alloc.alloc(i32, cfg.layers * 4);
        @memset(target_map, -1);
        var rng = std.Random.DefaultPrng.init(seed);
        const rnd = rng.random();
        var off: usize = 0;
        var ti: usize = 0;
        for (0..cfg.layers) |li| {
            const kinds = [_]struct { ck: LoraKind, in: usize, out: usize }{
                .{ .ck = .q, .in = cfg.hidden, .out = cfg.hidden },
                .{ .ck = .k, .in = cfg.hidden, .out = cfg.kv_dim },
                .{ .ck = .v, .in = cfg.hidden, .out = cfg.kv_dim },
                .{ .ck = .o, .in = cfg.hidden, .out = cfg.hidden },
            };
            for (kinds) |kd| {
                if (kd.in != kd.out) continue;
                const alen = rank * kd.in;
                const blen = kd.out * rank;
                const t = LoraView{
                    .layer = li,
                    .kind = kd.ck,
                    .in_dim = kd.in,
                    .out_dim = kd.out,
                    .rank = rank,
                    .a = params[off .. off + alen],
                    .b = params[off + alen .. off + alen + blen],
                    .ga = grads[off .. off + alen],
                    .gb = grads[off + alen .. off + alen + blen],
                    .ma = m[off .. off + alen],
                    .mb = m[off + alen .. off + alen + blen],
                    .va = v[off .. off + alen],
                    .vb = v[off + alen .. off + alen + blen],
                };
                off += alen + blen;
                for (t.a) |*x| x.* = rnd.floatNorm(f32) * 0.02;
                @memset(t.b, 0);
                targets[ti] = t;
                target_map[li * 4 + @backingInt(kd.ck)] = @intCast(ti);
                ti += 1;
            }
        }
        return .{
            .rank = rank,
            .scale = scale,
            .params = params,
            .grads = grads,
            .m = m,
            .v = v,
            .targets = targets,
            .target_map = target_map,
        };
    }
};

const Model = struct {
    alloc: Allocator,
    cfg: Config,
    params: []f32,
    grads: []f32,
    param_view: ModelView, // params 的分区视图
    grad_view: ModelView, // grads 的分区视图
    cos: []f32,           // [max_seq, head_dim/2]
    sin: []f32,
    adam_m: []f32,
    adam_v: []f32,
    adam_step: u64 = 0,
    optimizer_step_count: u64 = 0,
    train_base: bool = true,
    lora: ?*Lora = null,

    /// 需要全量训练时分配 grads / Adam 状态；LoRA 模式传 false，
    /// 只保留基座 params 和 param_view，不分配无用的基座梯度与动量。
    fn initWithState(alloc: Allocator, cfg: Config, seed: u64, with_state: bool) !Model {
        const total = ModelView.paramCount(cfg);
        const params = try alloc.alloc(f32, total);
        const grads: []f32 = if (with_state) try alloc.alloc(f32, total) else &.{};
        const adam_m: []f32 = if (with_state) try alloc.alloc(f32, total) else &.{};
        const adam_v: []f32 = if (with_state) try alloc.alloc(f32, total) else &.{};
        if (with_state) {
            @memset(grads, 0);
            @memset(adam_m, 0);
            @memset(adam_v, 0);
        }

        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        for (params) |*w| w.* = rnd.floatNorm(f32) * 0.02;

        const view = try ModelView.build(alloc, params, cfg);
        const grad_view = if (with_state) try ModelView.build(alloc, grads, cfg) else ModelView.empty();

        @memset(view.norm, 1.0);
        for (view.layers) |lv| {
            @memset(lv.q_norm, 1.0);
            @memset(lv.k_norm, 1.0);
            @memset(lv.in_ln, 1.0);
            @memset(lv.post_ln, 1.0);
        }

        const half = cfg.head_dim / 2;
        const cos = try alloc.alloc(f32, cfg.max_seq * half);
        const sin = try alloc.alloc(f32, cfg.max_seq * half);
        const theta_f: f64 = @floatCast(cfg.rope_theta);
        for (0..cfg.max_seq) |t| {
            for (0..half) |i| {
                const exp_f = 2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(cfg.head_dim));
                const inv_freq = 1.0 / std.math.pow(f64, theta_f, exp_f);
                const angle = @as(f64, @floatFromInt(t)) * inv_freq;
                cos[t * half + i] = @floatCast(@cos(angle));
                sin[t * half + i] = @floatCast(@sin(angle));
            }
        }
        return .{
            .alloc = alloc,
            .cfg = cfg,
            .params = params,
            .grads = grads,
            .param_view = view,
            .grad_view = grad_view,
            .cos = cos,
            .sin = sin,
            .adam_m = adam_m,
            .adam_v = adam_v,
            .train_base = with_state,
        };
    }

    fn init(alloc: Allocator, cfg: Config, seed: u64) !Model {
        return initWithState(alloc, cfg, seed, true);
    }

    fn initParamsOnly(alloc: Allocator, cfg: Config, seed: u64) !Model {
        return initWithState(alloc, cfg, seed, false);
    }

    fn initInference(alloc: Allocator, cfg: Config, seed: u64) !Model {
        return initWithState(alloc, cfg, seed, false);
    }

    fn cloneForRef(alloc: Allocator, src: *const Model) !Model {
        const params = try alloc.dupe(f32, src.params);
        const view = try ModelView.build(alloc, params, src.cfg);
        return .{
            .alloc = alloc,
            .cfg = src.cfg,
            .params = params,
            .grads = &.{},
            .param_view = view,
            .grad_view = ModelView.empty(),
            .cos = src.cos,
            .sin = src.sin,
            .adam_m = &.{},
            .adam_v = &.{},
            .train_base = false,
            .lora = null,
        };
    }

    fn cloneForTrain(alloc: Allocator, src: *const Model) !Model {
        const params = try alloc.dupe(f32, src.params);
        const grads = try alloc.alloc(f32, params.len);
        const adam_m = try alloc.alloc(f32, params.len);
        const adam_v = try alloc.alloc(f32, params.len);
        @memset(grads, 0);
        @memset(adam_m, 0);
        @memset(adam_v, 0);
        const view = try ModelView.build(alloc, params, src.cfg);
        const grad_view = try ModelView.build(alloc, grads, src.cfg);
        return .{
            .alloc = alloc,
            .cfg = src.cfg,
            .params = params,
            .grads = grads,
            .param_view = view,
            .grad_view = grad_view,
            .cos = src.cos,
            .sin = src.sin,
            .adam_m = adam_m,
            .adam_v = adam_v,
            .train_base = true,
            .lora = null,
        };
    }

    fn initLora(model: *Model, rank: usize, scale: f32, seed: u64) !void {
        const ls = try model.alloc.create(Lora);
        ls.* = try Lora.init(model.alloc, model.cfg, rank, scale, seed);
        model.lora = ls;
        model.train_base = false;
    }
};

const LayerCache = struct {
    // 每层前向激活：反向时需要，因此按层保存。
    h_in: []f32,         // [T, H] 层输入（残差主干）
    q_pre: []f32,        // [T, H] q_proj 输出（q_norm 之前）
    k_pre: []f32,        // [T, KV] k_proj 输出（k_norm 之前）
    v: []f32,            // [T, KV] v_proj 输出
    attn_concat: []f32,  // [T, H] attention 输出（o_proj 之前）
    h_mid: []f32,        // [T, H] h_in + o_proj(attn)
    gate_pre: []f32,     // [T, act_dim] dense gate 输出 / MoE 选中 expert 的 gate
    up: []f32,           // [T, act_dim] dense up 输出 / MoE 选中 expert 的 up
    moe_scores: []f32,   // [T, E] MoE router 概率（仅 MoE）
    moe_idx: []u32,      // [T] MoE 选中 expert 下标（仅 MoE）
    moe_out: []f32,      // [T, H] MoE 选中 expert 输出（仅 MoE）
};

/// 激活缓存：同时保存前向激活（h）和前向临时缓冲，以及反向传播所需的
/// 激活梯度（d*）。反向梯度是全局临时缓冲，逐层反向时复用，不按层保存。
const Cache = struct {
    layers: []LayerCache,
    // 全局前向激活
    h_final: []f32,      // [T, H] 最后一层输出，最终 norm 的输入
    normed: []f32,       // [T, H] 最终 norm 输出，lm_head 的输入
    logits: []f32,       // [T, V]，损失函数会原地改写成 dLogits

    // 各层共享的前向临时缓冲（每层复用，不按层保存）
    ln1: []f32,          // [T, H] RMSNorm(h_in) 的临时结果
    ln2: []f32,          // [T, H] RMSNorm(h_mid) 的临时结果
    q_rope: []f32,       // [T, H] 当前层 q 经过 q_norm + RoPE 的临时结果
    k_rope: []f32,       // [T, KV] 当前层 k 经过 k_norm + RoPE 的临时结果
    attn_p: []f32,       // [T, n_heads, T] 当前层注意力概率
    act: []f32,          // [T, act_dim] SwiGLU 激活的临时结果

    // 反向传播的激活梯度（全局复用，不按层保存）
    dH: []f32,           // [T, H] 当前层输出梯度；反向结束时复写为输入梯度
    dH_mid: []f32,       // [T, H] h_mid 的梯度
    dNormed: []f32,      // [T, H] normed 的梯度
    dLn2: []f32,         // [T, H] ln2 的梯度
    dAct: []f32,         // [T, act_dim] MLP 激活的梯度
    dGate: []f32,        // [T, act_dim] MLP gate 的梯度
    dUp: []f32,          // [T, act_dim] MLP up 的梯度
    dAttnConcat: []f32,  // [T, H] attention 输出梯度
    dQ_rope: []f32,      // [T, H] attention 反向后 q 的梯度（原地做 RoPE 反向）
    dK_rope: []f32,      // [T, KV] attention 反向后 k 的梯度（原地做 RoPE 反向）
    dV: []f32,           // [T, KV] v 的梯度
    dQ_pre: []f32,       // [T, H] q_norm 反向后的 q_proj 梯度
    dK_pre: []f32,       // [T, KV] k_norm 反向后的 k_proj 梯度
    dLn1: []f32,         // [T, H] q/k/v 投影反向后的 ln1 梯度
    dp_buf: []f32,       // [T] attention softmax 反向的临时缓冲
    lora_h: []f32,       // [T, rank] LoRA h = x @ A^T 临时缓冲
    dLoraH: []f32,       // [T, rank] LoRA dh = dy @ B 临时缓冲

    // MoE 专用临时缓冲（dense 模式下为空）
    moe_tokens: []u32,       // [T] 当前 expert 处理的 token 下标
    moe_x: []f32,            // [T, H] 选中 token 的输入
    moe_tmp_h: []f32,        // [T, H] 前向 expert 输出 / 反向 dy 临时缓冲
    moe_gate: []f32,         // [T, M] 前向 gate / 反向 dGate 临时缓冲
    moe_up: []f32,           // [T, M] 前向 up / 反向 dUp 临时缓冲
    moe_dact: []f32,         // [T, M] 选中 token 的 dAct
    moe_dln2: []f32,         // [T, H] 选中 token 的 dLn2
    moe_dlogits: []f32,      // [T, E] router logits 梯度（STE + aux）
    moe_dlogits_aux: []f32,  // [T, E] router logits 的 aux 梯度
    moe_loads: []f32,        // [E] 每个 expert 的 token 负载比例
    aux_loss: f64 = 0,

    fn init(alloc: Allocator, cfg: Config) !Cache {
        return initWithMode(alloc, cfg, true);
    }

    /// 只做前向（例如蒸馏教师模型）：不分配任何反向梯度缓冲。
    fn initForwardOnly(alloc: Allocator, cfg: Config) !Cache {
        return initWithMode(alloc, cfg, false);
    }

    fn initWithMode(alloc: Allocator, cfg: Config, need_backward: bool) !Cache {
        const T = cfg.max_seq;
        const H = cfg.hidden;
        const act_dim = cfg.actDim();
        const KV = cfg.kv_dim;
        const lora_len = T * cfg.lora_rank;
        const layers = try alloc.alloc(LayerCache, cfg.layers);
        for (layers) |*lc| {
            lc.* = .{
                .h_in = try alloc.alloc(f32, T * H),
                .q_pre = try alloc.alloc(f32, T * H),
                .k_pre = try alloc.alloc(f32, T * KV),
                .v = try alloc.alloc(f32, T * KV),
                .attn_concat = try alloc.alloc(f32, T * H),
                .h_mid = try alloc.alloc(f32, T * H),
                .gate_pre = try alloc.alloc(f32, T * act_dim),
                .up = try alloc.alloc(f32, T * act_dim),
                .moe_scores = if (cfg.use_moe) try alloc.alloc(f32, T * cfg.num_experts) else &.{},
                .moe_idx = if (cfg.use_moe) try alloc.alloc(u32, T) else &.{},
                .moe_out = if (cfg.use_moe) try alloc.alloc(f32, T * H) else &.{},
            };
        }
        return .{
            .layers = layers,
            .h_final = try alloc.alloc(f32, T * H),
            .normed = try alloc.alloc(f32, T * H),
            .logits = try alloc.alloc(f32, T * cfg.vocab),
            .ln1 = try alloc.alloc(f32, T * H),
            .ln2 = try alloc.alloc(f32, T * H),
            .q_rope = try alloc.alloc(f32, T * H),
            .k_rope = try alloc.alloc(f32, T * KV),
            .attn_p = try alloc.alloc(f32, T * cfg.n_heads * T),
            .act = try alloc.alloc(f32, T * act_dim),
            .dH = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dH_mid = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dNormed = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dLn2 = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dAct = if (need_backward) try alloc.alloc(f32, T * act_dim) else &.{},
            .dGate = if (need_backward) try alloc.alloc(f32, T * act_dim) else &.{},
            .dUp = if (need_backward) try alloc.alloc(f32, T * act_dim) else &.{},
            .dAttnConcat = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dQ_rope = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dK_rope = if (need_backward) try alloc.alloc(f32, T * KV) else &.{},
            .dV = if (need_backward) try alloc.alloc(f32, T * KV) else &.{},
            .dQ_pre = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dK_pre = if (need_backward) try alloc.alloc(f32, T * KV) else &.{},
            .dLn1 = if (need_backward) try alloc.alloc(f32, T * H) else &.{},
            .dp_buf = if (need_backward) try alloc.alloc(f32, T) else &.{},
            .lora_h = if (cfg.lora_rank > 0) try alloc.alloc(f32, lora_len) else &.{},
            .dLoraH = if (need_backward and cfg.lora_rank > 0) try alloc.alloc(f32, lora_len) else &.{},
            .moe_tokens = if (cfg.use_moe) try alloc.alloc(u32, T) else &.{},
            .moe_x = if (cfg.use_moe) try alloc.alloc(f32, T * H) else &.{},
            .moe_tmp_h = if (cfg.use_moe) try alloc.alloc(f32, T * H) else &.{},
            .moe_gate = if (cfg.use_moe) try alloc.alloc(f32, T * act_dim) else &.{},
            .moe_up = if (cfg.use_moe) try alloc.alloc(f32, T * act_dim) else &.{},
            .moe_dact = if (need_backward and cfg.use_moe) try alloc.alloc(f32, T * act_dim) else &.{},
            .moe_dln2 = if (need_backward and cfg.use_moe) try alloc.alloc(f32, T * H) else &.{},
            .moe_dlogits = if (need_backward and cfg.use_moe) try alloc.alloc(f32, T * cfg.num_experts) else &.{},
            .moe_dlogits_aux = if (need_backward and cfg.use_moe) try alloc.alloc(f32, T * cfg.num_experts) else &.{},
            .moe_loads = if (need_backward and cfg.use_moe) try alloc.alloc(f32, cfg.num_experts) else &.{},
        };
    }
};

// ============================================================================
// 07. 模型算子：LoRA 线性层、RMSNorm、RoPE、注意力、MoE
// ============================================================================

// ---- 小型数学辅助函数 ----

inline fn linearFwd(pool: *Pool, x: []const f32, w: []const f32, y: []f32, rows: usize, in_dim: usize, out_dim: usize, accumulate: bool) void {
    gemmNT(pool, y, x, w, rows, out_dim, in_dim, accumulate, 1.0);
}

inline fn linearBwdInput(pool: *Pool, dy: []const f32, w: []const f32, dx: []f32, rows: usize, in_dim: usize, out_dim: usize, accumulate: bool) void {
    gemmNN(pool, dx, dy, w, rows, in_dim, out_dim, accumulate, 1.0);
}

inline fn linearBwdWeight(pool: *Pool, dy: []const f32, x: []const f32, dw: []f32, rows: usize, in_dim: usize, out_dim: usize) void {
    gemmTN(pool, dw, dy, x, out_dim, in_dim, rows, 1.0);
}

fn linearFwdLora(pool: *Pool, lora: ?*Lora, layer: usize, kind: LoraKind, x: []const f32, w: []const f32, y: []f32, rows: usize, in_dim: usize, out_dim: usize, accumulate: bool, h_buf: []f32) void {
    linearFwd(pool, x, w, y, rows, in_dim, out_dim, accumulate);
    if (lora) |ls| {
        if (ls.get(layer, kind)) |t| {
            gemmNT(pool, h_buf, x, t.a, rows, t.rank, in_dim, false, 1.0);
            gemmNT(pool, y, h_buf, t.b, rows, out_dim, t.rank, true, ls.scale);
        }
    }
}

/// 线性层反向（可选 LoRA 分支）。基座输入梯度始终计算（需要往前传），
/// 但基座权重梯度只在调用方 train_base=true 时写入；LoRA 的 h 和 dh
/// 使用 Cache 中共享的临时缓冲，不再为每层单独保存。
fn linearBwdInputLora(
    model: *Model,
    pool: *Pool,
    layer: usize,
    kind: LoraKind,
    dy: []const f32,
    w: []const f32,
    dx: []f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    accumulate_dx: bool,
    x_lora: []const f32,
    lora_h_buf: []f32,
    lora_dh_buf: []f32,
) void {
    linearBwdInput(pool, dy, w, dx, rows, in_dim, out_dim, accumulate_dx);
    if (model.lora) |ls| {
        if (ls.get(layer, kind)) |t| {
            gemmNT(pool, lora_h_buf, x_lora, t.a, rows, t.rank, in_dim, false, 1.0);
            gemmNN(pool, lora_dh_buf, dy, t.b, rows, t.rank, out_dim, false, 1.0);
            gemmNN(pool, dx, lora_dh_buf, t.a, rows, in_dim, t.rank, true, ls.scale);
            gemmTN(pool, t.gb, dy, lora_h_buf, out_dim, t.rank, rows, ls.scale);
            gemmTN(pool, t.ga, lora_dh_buf, x_lora, t.rank, in_dim, rows, ls.scale);
        }
    }
}

fn rmsnormForward(x: []const f32, weight: []const f32, out: []f32, rows: usize, dim: usize, eps: f32) void {
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const orow = out[r * dim ..][0..dim];
        var ss: f32 = 0;
        for (xr) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dim)) + eps);
        for (0..dim) |i| orow[i] = xr[i] * inv * weight[i];
    }
}

fn rmsnormBackward(x: []const f32, dy: []const f32, weight: []const f32, dweight: []f32, dx: []f32, rows: usize, dim: usize, eps: f32) void {
    const inv_dim: f32 = 1.0 / @as(f32, @floatFromInt(dim));
    const update_w = dweight.len > 0;
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const dyr = dy[r * dim ..][0..dim];
        const dxr = dx[r * dim ..][0..dim];
        var ss: f32 = 0;
        for (xr) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss * inv_dim + eps);
        var dot: f32 = 0;
        for (0..dim) |i| {
            const xhat = xr[i] * inv;
            const g = dyr[i] * weight[i];
            dot += g * xhat;
            if (update_w) dweight[i] += dyr[i] * xhat;
        }
        dot *= inv_dim;
        for (0..dim) |i| {
            const xhat = xr[i] * inv;
            const g = dyr[i] * weight[i];
            dxr[i] = inv * (g - xhat * dot);
        }
    }
}

fn ropeForward(x: []f32, cos: []const f32, sin: []const f32, T: usize, heads: usize, dim: usize) void {
    const half = dim / 2;
    for (0..T) |t| {
        const c = cos[t * half ..][0..half];
        const s = sin[t * half ..][0..half];
        for (0..heads) |h| {
            const base = t * heads * dim + h * dim;
            for (0..half) |i| {
                const a = x[base + i];
                const b = x[base + half + i];
                x[base + i] = a * c[i] - b * s[i];
                x[base + half + i] = b * c[i] + a * s[i];
            }
        }
    }
}

fn ropeBackward(dy: []const f32, cos: []const f32, sin: []const f32, dx: []f32, T: usize, heads: usize, dim: usize) void {
    const half = dim / 2;
    for (0..T) |t| {
        const c = cos[t * half ..][0..half];
        const s = sin[t * half ..][0..half];
        for (0..heads) |h| {
            const base = t * heads * dim + h * dim;
            for (0..half) |i| {
                const a = dy[base + i];
                const b = dy[base + half + i];
                dx[base + i] = a * c[i] + b * s[i];
                dx[base + half + i] = -a * s[i] + b * c[i];
            }
        }
    }
}

fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

/// 计算当前层的因果注意力概率 P[t, h, j] = softmax(q_t·k_j / sqrt(D))。
/// 前向用它得到 attention 输出；反向中会按需重新计算，不按层保存 attn_p。
fn fillAttentionProb(cfg: Config, q_rope: []const f32, k_rope: []const f32, attn_p: []f32, T: usize) void {
    const H = cfg.hidden;
    const KV = cfg.kv_dim;
    const D = cfg.head_dim;
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    for (0..T) |t| {
        for (0..cfg.n_heads) |h| {
            const hkv = h / cfg.n_rep;
            const q = q_rope[t * H + h * D ..][0..D];
            const pbase = (t * cfg.n_heads + h) * T;
            const p = attn_p[pbase .. pbase + T];
            var max_score: f32 = -std.math.inf(f32);
            for (0..t + 1) |j| {
                const kptr = k_rope[j * KV + hkv * D ..][0..D];
                const sc = dotSlice(q, kptr, D) * inv_sqrt_d;
                p[j] = sc;
                if (sc > max_score) max_score = sc;
            }
            var sum_exp: f32 = 0;
            for (0..t + 1) |j| {
                const e = @exp(p[j] - max_score);
                p[j] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..t + 1) |j| p[j] *= inv_sum;
        }
    }
}

fn attentionForward(cfg: Config, q_rope: []const f32, k_rope: []const f32, lc: *LayerCache, attn_p: []f32, T: usize) void {
    fillAttentionProb(cfg, q_rope, k_rope, attn_p, T);
    const H = cfg.hidden;
    const KV = cfg.kv_dim;
    const D = cfg.head_dim;
    for (0..T) |t| {
        for (0..cfg.n_heads) |h| {
            const hkv = h / cfg.n_rep;
            const pbase = (t * cfg.n_heads + h) * T;
            const p = attn_p[pbase .. pbase + T];
            const out = lc.attn_concat[t * H + h * D ..][0..D];
            @memset(out, 0);
            for (0..t + 1) |j| {
                const vptr = lc.v[j * KV + hkv * D ..][0..D];
                axpySlice(out, vptr, p[j], D);
            }
        }
    }
}

fn attentionBackward(cfg: Config, lc: *LayerCache, cache: *Cache, T: usize) void {
    const H = cfg.hidden;
    const D = cfg.head_dim;
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    @memset(cache.dQ_rope[0 .. T * H], 0);
    @memset(cache.dK_rope[0 .. T * cfg.kv_dim], 0);
    @memset(cache.dV[0 .. T * cfg.kv_dim], 0);

    for (0..T) |t| {
        for (0..cfg.n_heads) |h| {
            const hkv = h / cfg.n_rep;
            const q = cache.q_rope[t * H + h * D ..][0..D];
            const pbase = (t * cfg.n_heads + h) * T;
            const p = cache.attn_p[pbase .. pbase + T];
            const dout = cache.dAttnConcat[t * H + h * D ..][0..D];
            var sum_pdp: f32 = 0;
            for (0..t + 1) |j| {
                const vptr = lc.v[j * cfg.kv_dim + hkv * D ..][0..D];
                const dp = dotSlice(dout, vptr, D);
                cache.dp_buf[j] = dp;
                sum_pdp += p[j] * dp;
            }
            const dq = cache.dQ_rope[t * H + h * D ..][0..D];
            for (0..t + 1) |j| {
                const ds = p[j] * (cache.dp_buf[j] - sum_pdp) * inv_sqrt_d;
                const kptr = cache.k_rope[j * cfg.kv_dim + hkv * D ..][0..D];
                const dkptr = cache.dK_rope[j * cfg.kv_dim + hkv * D ..][0..D];
                const vgrad = cache.dV[j * cfg.kv_dim + hkv * D ..][0..D];
                axpySlice(dq, kptr, ds, D);
                axpySlice(dkptr, q, ds, D);
                axpySlice(vgrad, dout, p[j], D);
            }
        }
    }
}

// ---- MoE（top-1 路由、straight-through 权重、router aux loss）----

fn moeForward(model: *Model, cache: *Cache, pool: *Pool, lc: *LayerCache, lv: LayerViews, h_mid: []const f32, h_out: []f32, T: usize) void {
    const cfg = model.cfg;
    const H = cfg.hidden;
    const M = cfg.moe_inter;
    const E = cfg.num_experts;
    const ln2 = cache.ln2;
    gemmNT(pool, lc.moe_scores, ln2, lv.router, T, E, H, false, 1.0);
    for (0..T) |t| {
        const row = lc.moe_scores[t * E ..][0..E];
        var maxv: f32 = -std.math.inf(f32);
        var best: u32 = 0;
        for (row, 0..) |v, e| {
            if (v > maxv) {
                maxv = v;
                best = @intCast(e);
            }
        }
        var sum_e: f32 = 0;
        for (row) |*v| {
            v.* = @exp(v.* - maxv);
            sum_e += v.*;
        }
        const inv = 1.0 / sum_e;
        for (row) |*v| v.* *= inv;
        lc.moe_idx[t] = best;
    }

    @memcpy(h_out[0 .. T * H], h_mid[0 .. T * H]);
    for (0..E) |e| {
        var n: usize = 0;
        for (0..T) |t| {
            if (lc.moe_idx[t] == e) {
                cache.moe_tokens[n] = @intCast(t);
                n += 1;
            }
        }
        if (n == 0) continue;
        const ex = lv.experts[e];
        for (0..n) |k| {
            const t = cache.moe_tokens[k];
            @memcpy(cache.moe_x[k * H ..][0..H], ln2[t * H ..][0..H]);
        }
        linearFwd(pool, cache.moe_x[0 .. n * H], ex.gate, cache.moe_gate[0 .. n * M], n, H, M, false);
        linearFwd(pool, cache.moe_x[0 .. n * H], ex.up, cache.moe_up[0 .. n * M], n, H, M, false);
        for (0..n * M) |i| cache.act[i] = silu(cache.moe_gate[i]) * cache.moe_up[i];
        linearFwd(pool, cache.act[0 .. n * M], ex.down, cache.moe_tmp_h[0 .. n * H], n, M, H, false);
        for (0..n) |k| {
            const t = cache.moe_tokens[k];
            @memcpy(lc.moe_out[t * H ..][0..H], cache.moe_tmp_h[k * H ..][0..H]);
            for (0..H) |i| h_out[t * H + i] += cache.moe_tmp_h[k * H + i];
            @memcpy(lc.gate_pre[t * M ..][0..M], cache.moe_gate[k * M ..][0..M]);
            @memcpy(lc.up[t * M ..][0..M], cache.moe_up[k * M ..][0..M]);
        }
    }
    // Router 辅助损失（与 MOEFeedForward 公式相同：load * mean_score * E * coef）。
    var aux: f64 = 0;
    for (0..E) |e| {
        var count: usize = 0;
        for (0..T) |t| {
            if (lc.moe_idx[t] == e) count += 1;
        }
        var score_sum: f64 = 0;
        for (0..T) |t| score_sum += lc.moe_scores[t * E + e];
        const load = @as(f64, @floatFromInt(count)) / @as(f64, @floatFromInt(T));
        aux += load * (score_sum / @as(f64, @floatFromInt(T)));
    }
    aux *= @as(f64, @floatFromInt(E)) * @as(f64, cfg.router_aux_coef);
    cache.aux_loss += aux;
}

fn moeBackward(model: *Model, lc: *LayerCache, cache: *Cache, pool: *Pool, lv: LayerViews, gl: LayerViews, T: usize, aux_grad_scale: f32) void {
    const cfg = model.cfg;
    const H = cfg.hidden;
    const M = cfg.moe_inter;
    const E = cfg.num_experts;
    const ln2 = cache.ln2;
    const train_base = model.train_base;
    @memset(cache.dLn2[0 .. T * H], 0);

    // Experts（专家）。
    for (0..E) |e| {
        var n: usize = 0;
        for (0..T) |t| {
            if (lc.moe_idx[t] == e) {
                cache.moe_tokens[n] = @intCast(t);
                n += 1;
            }
        }
        if (n == 0) continue;
        const ex_p = lv.experts[e];
        const ex_g = if (train_base) gl.experts[e] else MlpViews.empty();
        for (0..n) |k| {
            const t = cache.moe_tokens[k];
            @memcpy(cache.moe_x[k * H ..][0..H], ln2[t * H ..][0..H]);
            @memcpy(cache.moe_tmp_h[k * H ..][0..H], cache.dH[t * H ..][0..H]);
            @memcpy(cache.moe_gate[k * M ..][0..M], lc.gate_pre[t * M ..][0..M]);
            @memcpy(cache.moe_up[k * M ..][0..M], lc.up[t * M ..][0..M]);
        }
        linearBwdInput(pool, cache.moe_tmp_h[0 .. n * H], ex_p.down, cache.moe_dact[0 .. n * M], n, M, H, false);
        // 重算 SwiGLU 激活，用于 down 权重梯度。
        for (0..n * M) |i| cache.act[i] = silu(cache.moe_gate[i]) * cache.moe_up[i];
        if (train_base) linearBwdWeight(pool, cache.moe_tmp_h[0 .. n * H], cache.act[0 .. n * M], ex_g.down, n, M, H);
        // SwiGLU 反向，直接复写 moe_gate/moe_up 为 dGate/dUp。
        for (0..n * M) |i| {
            const g = cache.moe_gate[i];
            const u = cache.moe_up[i];
            const sig = 1.0 / (1.0 + @exp(-g));
            const dsilu = sig * (1.0 + g * (1.0 - sig));
            const da = cache.moe_dact[i];
            cache.moe_gate[i] = da * u * dsilu;
            cache.moe_up[i] = da * g * sig;
        }
        linearBwdInput(pool, cache.moe_gate[0 .. n * M], ex_p.gate, cache.moe_dln2[0 .. n * H], n, H, M, false);
        linearBwdInput(pool, cache.moe_up[0 .. n * M], ex_p.up, cache.moe_dln2[0 .. n * H], n, H, M, true);
        if (train_base) {
            linearBwdWeight(pool, cache.moe_gate[0 .. n * M], cache.moe_x[0 .. n * H], ex_g.gate, n, H, M);
            linearBwdWeight(pool, cache.moe_up[0 .. n * M], cache.moe_x[0 .. n * H], ex_g.up, n, H, M);
        }
        for (0..n) |k| {
            const t = cache.moe_tokens[k];
            for (0..H) |i| cache.dLn2[t * H + i] += cache.moe_dln2[k * H + i];
        }
    }

    // Router（straight-through top-1 权重梯度 + 辅助损失梯度）。
    for (0..E) |e| {
        var count: usize = 0;
        for (0..T) |t| {
            if (lc.moe_idx[t] == e) count += 1;
        }
        cache.moe_loads[e] = @as(f32, @floatFromInt(count)) / @as(f32, @floatFromInt(T));
    }
    const daux_const = aux_grad_scale * cfg.router_aux_coef * @as(f32, @floatFromInt(E)) / @as(f32, @floatFromInt(T));
    for (0..T) |t| {
        const scores = lc.moe_scores[t * E ..][0..E];
        const dout = cache.dH[t * H ..][0..H];
        const mout = lc.moe_out[t * H ..][0..H];
        const g_ste = dotSlice(mout, dout, H);
        const sel = lc.moe_idx[t];
        var sum_aux: f32 = 0;
        for (0..E) |e| sum_aux += scores[e] * daux_const * cache.moe_loads[e];
        for (0..E) |e| {
            const daux_log = scores[e] * (daux_const * cache.moe_loads[e] - sum_aux);
            var dste_log: f32 = 0;
            if (e == sel) {
                dste_log = scores[e] * (g_ste - scores[sel] * g_ste);
            } else {
                dste_log = -scores[e] * scores[sel] * g_ste;
            }
            cache.moe_dlogits[t * E + e] = daux_log + dste_log;
            cache.moe_dlogits_aux[t * E + e] = daux_log;
        }
    }
    // straight-through top-1 使用 gate(x.detach())：梯度传到
    // router 权重，不传到 router 输入。只有 aux loss 的梯度流向 x。
    linearBwdInput(pool, cache.moe_dlogits_aux[0 .. T * E], lv.router, cache.dLn2[0 .. T * H], T, H, E, true);
    if (train_base) linearBwdWeight(pool, cache.moe_dlogits[0 .. T * E], ln2[0 .. T * H], gl.router, T, H, E);
}

fn forwardBackbone(model: *Model, cache: *Cache, pool: *Pool, tokens: []const u32, T: usize) void {
    const cfg = model.cfg;
    const H = cfg.hidden;
    const KV = cfg.kv_dim;
    const D = cfg.head_dim;
    cache.aux_loss = 0;

    const first = &cache.layers[0];
    for (0..T) |t| {
        const tok_idx = tokens[t];
        @memcpy(first.h_in[t * H ..][0..H], model.param_view.embed[tok_idx * H ..][0..H]);
    }
    for (0..cfg.layers) |li| {
        const lv = model.param_view.layers[li];
        const lc = &cache.layers[li];
        const out = if (li + 1 < cfg.layers) cache.layers[li + 1].h_in else cache.h_final;

        // 前向临时缓冲 ln1/ln2/q_rope/k_rope/attn_p/act 在各层复用。
        rmsnormForward(lc.h_in, lv.in_ln, cache.ln1, T, H, cfg.rms_eps);
        linearFwdLora(pool, model.lora, li, .q, cache.ln1, lv.q, lc.q_pre, T, H, H, false, cache.lora_h);
        linearFwdLora(pool, model.lora, li, .k, cache.ln1, lv.k, lc.k_pre, T, H, KV, false, cache.lora_h);
        linearFwdLora(pool, model.lora, li, .v, cache.ln1, lv.v, lc.v, T, H, KV, false, cache.lora_h);

        rmsnormForward(lc.q_pre, lv.q_norm, cache.q_rope, T * cfg.n_heads, D, cfg.rms_eps);
        rmsnormForward(lc.k_pre, lv.k_norm, cache.k_rope, T * cfg.n_kv_heads, D, cfg.rms_eps);
        ropeForward(cache.q_rope, model.cos, model.sin, T, cfg.n_heads, D);
        ropeForward(cache.k_rope, model.cos, model.sin, T, cfg.n_kv_heads, D);
        attentionForward(cfg, cache.q_rope, cache.k_rope, lc, cache.attn_p, T);

        @memcpy(lc.h_mid[0 .. T * H], lc.h_in[0 .. T * H]);
        linearFwdLora(pool, model.lora, li, .o, lc.attn_concat, lv.o, lc.h_mid, T, H, H, true, cache.lora_h);

        rmsnormForward(lc.h_mid, lv.post_ln, cache.ln2, T, H, cfg.rms_eps);
        if (cfg.use_moe) {
            moeForward(model, cache, pool, lc, lv, lc.h_mid, out, T);
        } else {
            const I = cfg.intermediate;
            linearFwd(pool, cache.ln2, lv.gate, lc.gate_pre, T, H, I, false);
            linearFwd(pool, cache.ln2, lv.up, lc.up, T, H, I, false);
            for (0..T * I) |idx| cache.act[idx] = silu(lc.gate_pre[idx]) * lc.up[idx];
            @memcpy(out[0 .. T * H], lc.h_mid[0 .. T * H]);
            linearFwd(pool, cache.act, lv.down, out, T, I, H, true);
        }
    }
    rmsnormForward(cache.h_final, model.param_view.norm, cache.normed, T, H, cfg.rms_eps);
}

fn forwardLMHead(model: *Model, cache: *Cache, pool: *Pool, T: usize) void {
    const cfg = model.cfg;
    gemmNT(pool, cache.logits, cache.normed, model.param_view.embed, T, cfg.vocab, cfg.hidden, false, 1.0);
}

fn forwardModel(model: *Model, cache: *Cache, pool: *Pool, tokens: []const u32, T: usize) void {
    forwardBackbone(model, cache, pool, tokens, T);
    forwardLMHead(model, cache, pool, T);
}

fn backwardBackbone(model: *Model, cache: *Cache, pool: *Pool, tokens: []const u32, T: usize, aux_grad_scale: f32) void {
    const cfg = model.cfg;
    const H = cfg.hidden;
    const KV = cfg.kv_dim;
    const D = cfg.head_dim;
    const train_base = model.train_base;
    const empty = @as([]f32, &.{});

    rmsnormBackward(cache.h_final, cache.dNormed, model.param_view.norm, if (train_base) model.grad_view.norm else empty, cache.dH, T, H, cfg.rms_eps);

    var li: usize = cfg.layers;
    while (li > 0) {
        li -= 1;
        const lv = model.param_view.layers[li];
        const gl = if (train_base) model.grad_view.layers[li] else LayerViews.empty();
        const lc = &cache.layers[li];

        // 重算 ln2，用于 MLP 反向；前向没有按层保存它。
        rmsnormForward(lc.h_mid, lv.post_ln, cache.ln2, T, H, cfg.rms_eps);
        if (cfg.use_moe) {
            moeBackward(model, lc, cache, pool, lv, gl, T, aux_grad_scale);
            rmsnormBackward(lc.h_mid, cache.dLn2, lv.post_ln, if (train_base) gl.post_ln else empty, cache.dH_mid, T, H, cfg.rms_eps);
            for (0..T * H) |idx| cache.dH_mid[idx] += cache.dH[idx];
        } else {
            const I = cfg.intermediate;
            linearBwdInput(pool, cache.dH, lv.down, cache.dAct, T, I, H, false);
            for (0..T * I) |idx| cache.act[idx] = silu(lc.gate_pre[idx]) * lc.up[idx];
            if (train_base) linearBwdWeight(pool, cache.dH, cache.act, gl.down, T, I, H);
            for (0..T * I) |idx| {
                const g = lc.gate_pre[idx];
                const u = lc.up[idx];
                const sig = 1.0 / (1.0 + @exp(-g));
                const s = g * sig;
                const dsilu = sig * (1.0 + g * (1.0 - sig));
                const da = cache.dAct[idx];
                cache.dGate[idx] = da * u * dsilu;
                cache.dUp[idx] = da * s;
            }
            linearBwdInput(pool, cache.dGate, lv.gate, cache.dLn2, T, H, I, false);
            if (train_base) linearBwdWeight(pool, cache.dGate, cache.ln2, gl.gate, T, H, I);
            linearBwdInput(pool, cache.dUp, lv.up, cache.dLn2, T, H, I, true);
            if (train_base) linearBwdWeight(pool, cache.dUp, cache.ln2, gl.up, T, H, I);
            rmsnormBackward(lc.h_mid, cache.dLn2, lv.post_ln, if (train_base) gl.post_ln else empty, cache.dH_mid, T, H, cfg.rms_eps);
            for (0..T * H) |idx| cache.dH_mid[idx] += cache.dH[idx];
        }

        // 注意力分支。
        linearBwdInputLora(model, pool, li, .o, cache.dH_mid, lv.o, cache.dAttnConcat, T, H, H, false, lc.attn_concat, cache.lora_h, cache.dLoraH);
        if (train_base) linearBwdWeight(pool, cache.dH_mid, lc.attn_concat, gl.o, T, H, H);

        // 重算 q_rope / k_rope，再重算注意力概率并反向（共享缓冲在反向时被复用）。
        rmsnormForward(lc.q_pre, lv.q_norm, cache.q_rope, T * cfg.n_heads, D, cfg.rms_eps);
        ropeForward(cache.q_rope, model.cos, model.sin, T, cfg.n_heads, D);
        rmsnormForward(lc.k_pre, lv.k_norm, cache.k_rope, T * cfg.n_kv_heads, D, cfg.rms_eps);
        ropeForward(cache.k_rope, model.cos, model.sin, T, cfg.n_kv_heads, D);
        fillAttentionProb(cfg, cache.q_rope, cache.k_rope, cache.attn_p, T);
        attentionBackward(cfg, lc, cache, T);

        ropeBackward(cache.dQ_rope, model.cos, model.sin, cache.dQ_rope, T, cfg.n_heads, D);
        ropeBackward(cache.dK_rope, model.cos, model.sin, cache.dK_rope, T, cfg.n_kv_heads, D);
        rmsnormBackward(lc.q_pre, cache.dQ_rope, lv.q_norm, if (train_base) gl.q_norm else empty, cache.dQ_pre, T * cfg.n_heads, D, cfg.rms_eps);
        rmsnormBackward(lc.k_pre, cache.dK_rope, lv.k_norm, if (train_base) gl.k_norm else empty, cache.dK_pre, T * cfg.n_kv_heads, D, cfg.rms_eps);

        // 重算 ln1，供 q/k/v 投影反向使用。
        rmsnormForward(lc.h_in, lv.in_ln, cache.ln1, T, H, cfg.rms_eps);
        linearBwdInputLora(model, pool, li, .q, cache.dQ_pre, lv.q, cache.dLn1, T, H, H, false, cache.ln1, cache.lora_h, cache.dLoraH);
        if (train_base) linearBwdWeight(pool, cache.dQ_pre, cache.ln1, gl.q, T, H, H);
        linearBwdInputLora(model, pool, li, .k, cache.dK_pre, lv.k, cache.dLn1, T, H, KV, true, cache.ln1, cache.lora_h, cache.dLoraH);
        if (train_base) linearBwdWeight(pool, cache.dK_pre, cache.ln1, gl.k, T, H, KV);
        linearBwdInputLora(model, pool, li, .v, cache.dV, lv.v, cache.dLn1, T, H, KV, true, cache.ln1, cache.lora_h, cache.dLoraH);
        if (train_base) linearBwdWeight(pool, cache.dV, cache.ln1, gl.v, T, H, KV);

        rmsnormBackward(lc.h_in, cache.dLn1, lv.in_ln, if (train_base) gl.in_ln else empty, cache.dH, T, H, cfg.rms_eps);
        for (0..T * H) |idx| cache.dH[idx] += cache.dH_mid[idx];
    }

    if (train_base) {
        for (0..T) |t| {
            const tok_idx = tokens[t];
            const gbase = model.grad_view.embed[tok_idx * H ..][0..H];
            const dbase = cache.dH[t * H ..][0..H];
            for (0..H) |i| gbase[i] += dbase[i];
        }
    }
}

fn backwardModel(
    model: *Model,
    cache: *Cache,
    pool: *Pool,
    tokens: []const u32,
    T: usize,
    aux_grad_scale: f32,
) void {
    const cfg = model.cfg;
    const H = cfg.hidden;
    const V = cfg.vocab;
    linearBwdInput(pool, cache.logits, model.param_view.embed, cache.dNormed, T, H, V, false);
    if (model.train_base) linearBwdWeight(pool, cache.logits, cache.normed, model.grad_view.embed, T, H, V);
    backwardBackbone(model, cache, pool, tokens, T, aux_grad_scale);
}

fn ceLossAndGrad(logits: []f32, labels: []const i32, T: usize, V: usize, grad_scale: f32) f64 {
    var loss_sum: f64 = 0;
    for (1..T) |t| {
        const target = labels[t];
        if (target < 0) continue;
        const row = logits[(t - 1) * V ..][0..V];
        var max_val: f32 = -std.math.inf(f32);
        for (row) |x| {
            if (x > max_val) max_val = x;
        }
        var sum_exp: f64 = 0;
        for (row) |*x| {
            const e = @exp(x.* - max_val);
            x.* = e;
            sum_exp += e;
        }
        const inv_sum: f32 = @floatCast(1.0 / sum_exp);
        loss_sum += -@log(@as(f64, @floatCast(row[@intCast(target)] * inv_sum)));
        const scale = grad_scale * inv_sum;
        for (row, 0..) |*x, vi| {
            var g = x.* * scale;
            if (vi == @as(usize, @intCast(target))) g -= grad_scale;
            x.* = g;
        }
    }
    for (0..T) |t| {
        if (t >= T - 1 or labels[t + 1] < 0) {
            @memset(logits[t * V ..][0..V], 0);
        }
    }
    return loss_sum;
}

const TrainStepLoss = struct {
    ce_sum: f64,
    aux_loss: f64,
};

fn forwardBackward(
    model: *Model,
    cache: *Cache,
    pool: *Pool,
    tokens: []const u32,
    labels: []const i32,
    T: usize,
    ce_grad_scale: f32,
    aux_grad_scale: f32,
) TrainStepLoss {
    forwardBackbone(model, cache, pool, tokens, T);
    forwardLMHead(model, cache, pool, T);
    const ce_sum = ceLossAndGrad(cache.logits, labels, T, model.cfg.vocab, ce_grad_scale);
    const aux = cache.aux_loss;
    backwardModel(model, cache, pool, tokens, T, aux_grad_scale);
    return .{ .ce_sum = ce_sum, .aux_loss = aux };
}

// ============================================================================
// 09. 优化器：梯度裁剪、AdamW
// ============================================================================

fn clipGradNorm(grads: []f32, max_norm: f32) f32 {
    var sumsq: f64 = 0;
    for (grads) |g| sumsq += @as(f64, g) * @as(f64, g);
    const norm: f32 = @floatCast(@sqrt(sumsq));
    if (max_norm > 0 and norm > max_norm) {
        const coef = max_norm / (norm + 1e-6);
        for (grads) |*g| g.* *= coef;
    }
    return norm;
}

fn adamwUpdate(params: []f32, grads: []const f32, m: []f32, v: []f32, step: u64, lr: f32, weight_decay: f32) void {
    const beta1: f32 = 0.9;
    const beta2: f32 = 0.999;
    const eps: f32 = 1e-8;
    const bias1: f32 = 1.0 - @as(f32, @floatCast(std.math.pow(f64, @floatCast(beta1), @as(f64, @floatFromInt(step)))));
    const bias2: f32 = 1.0 - @as(f32, @floatCast(std.math.pow(f64, @floatCast(beta2), @as(f64, @floatFromInt(step)))));
    const step_size = lr / bias1;
    const inv_bias2_sqrt: f32 = 1.0 / @sqrt(bias2);
    const one_minus_b1: f32 = 1.0 - beta1;
    const one_minus_b2: f32 = 1.0 - beta2;
    for (params, 0..) |*p, i| {
        const g = grads[i];
        if (weight_decay != 0) p.* *= (1.0 - lr * weight_decay);
        const mval = beta1 * m[i] + one_minus_b1 * g;
        const vval = beta2 * v[i] + one_minus_b2 * g * g;
        m[i] = mval;
        v[i] = vval;
        const denom = @sqrt(vval) * inv_bias2_sqrt + eps;
        p.* -= step_size * mval / denom;
    }
}

fn adamwStep(model: *Model, lr: f32, weight_decay: f32) void {
    model.adam_step += 1;
    model.optimizer_step_count += 1;
    adamwUpdate(model.params, model.grads, model.adam_m, model.adam_v, model.adam_step, lr, weight_decay);
}

fn adamwStepLora(lora: *Lora, lr: f32, weight_decay: f32) void {
    lora.step += 1;
    adamwUpdate(lora.params, lora.grads, lora.m, lora.v, lora.step, lr, weight_decay);
}

// ============================================================================
// 10. Checkpoint（检查点）
// ============================================================================

const ckpt_magic_model = "MMZ1";
const ckpt_magic_resume = "MMR1";
const ckpt_magic_lora = "MML1";
const ckpt_magic_lora_resume = "MMLR";
const ckpt_version: u32 = 2;
const ckpt_header_len: usize = 88;

fn readU32(bytes: []const u8, off: *usize) u32 {
    const v = std.mem.readInt(u32, bytes[off.*..][0..4], .little);
    off.* += 4;
    return v;
}

fn readU64(bytes: []const u8, off: *usize) u64 {
    const v = std.mem.readInt(u64, bytes[off.*..][0..8], .little);
    off.* += 8;
    return v;
}

fn appendU32(buf: *std.ArrayList(u8), alloc: Allocator, v: u32) !void {
    var tmp: [4]u8 = undefined;
    std.mem.writeInt(u32, &tmp, v, .little);
    try buf.appendSlice(alloc, &tmp);
}

fn appendU64(buf: *std.ArrayList(u8), alloc: Allocator, v: u64) !void {
    var tmp: [8]u8 = undefined;
    std.mem.writeInt(u64, &tmp, v, .little);
    try buf.appendSlice(alloc, &tmp);
}

fn appendF32(buf: *std.ArrayList(u8), alloc: Allocator, v: f32) !void {
    try appendU32(buf, alloc, @bitCast(v));
}

fn encodeHeader(alloc: Allocator, magic: []const u8, cfg: Config, extra: u64) ![]u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(alloc);
    try buf.appendSlice(alloc, magic);
    try appendU32(&buf, alloc, ckpt_version);
    try appendU32(&buf, alloc, @intCast(cfg.hidden));
    try appendU32(&buf, alloc, @intCast(cfg.layers));
    try appendU32(&buf, alloc, @intCast(cfg.vocab));
    try appendU32(&buf, alloc, @intCast(cfg.n_heads));
    try appendU32(&buf, alloc, @intCast(cfg.n_kv_heads));
    try appendU32(&buf, alloc, @intCast(cfg.head_dim));
    try appendU32(&buf, alloc, @intCast(cfg.intermediate));
    try appendU32(&buf, alloc, @intCast(cfg.max_seq));
    try appendF32(&buf, alloc, cfg.rope_theta);
    try appendF32(&buf, alloc, cfg.rms_eps);
    try appendU64(&buf, alloc, extra);
    try appendU32(&buf, alloc, @intCast(@as(u32, if (cfg.use_moe) 1 else 0)));
    try appendU32(&buf, alloc, @intCast(cfg.num_experts));
    try appendU32(&buf, alloc, @intCast(cfg.topk));
    try appendU32(&buf, alloc, @intCast(cfg.moe_inter));
    try appendU32(&buf, alloc, @intCast(@as(u32, if (cfg.norm_topk_prob) 1 else 0)));
    try appendF32(&buf, alloc, cfg.router_aux_coef);
    try appendU32(&buf, alloc, @intCast(cfg.lora_rank));
    try appendF32(&buf, alloc, cfg.lora_scale);
    std.debug.assert(buf.items.len == ckpt_header_len);
    return buf.toOwnedSlice(alloc);
}

const ParsedHeader = struct {
    cfg: Config,
    extra: u64,
    data_offset: usize,
};

fn parseHeader(data: []const u8, magic: []const u8) !ParsedHeader {
    if (data.len < ckpt_header_len or !std.mem.eql(u8, data[0..4], magic)) return error.InvalidCheckpoint;
    var off: usize = 4;
    const version = readU32(data, &off);
    if (version != ckpt_version) return error.UnsupportedCheckpointVersion;
    const hidden = @as(usize, readU32(data, &off));
    const layers = @as(usize, readU32(data, &off));
    const vocab = @as(usize, readU32(data, &off));
    const n_heads = @as(usize, readU32(data, &off));
    const n_kv_heads = @as(usize, readU32(data, &off));
    const head_dim = @as(usize, readU32(data, &off));
    const intermediate = @as(usize, readU32(data, &off));
    const max_seq = @as(usize, readU32(data, &off));
    const theta: f32 = @bitCast(readU32(data, &off));
    const eps: f32 = @bitCast(readU32(data, &off));
    const extra = readU64(data, &off);
    const use_moe = readU32(data, &off) != 0;
    const num_experts = @as(usize, readU32(data, &off));
    const topk = @as(usize, readU32(data, &off));
    const moe_inter = @as(usize, readU32(data, &off));
    const norm_topk_prob = readU32(data, &off) != 0;
    const router_aux_coef: f32 = @bitCast(readU32(data, &off));
    const lora_rank = @as(usize, readU32(data, &off));
    const lora_scale: f32 = @bitCast(readU32(data, &off));
    return .{
        .cfg = .{
            .hidden = hidden,
            .layers = layers,
            .vocab = vocab,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .intermediate = intermediate,
            .max_seq = max_seq,
            .rope_theta = theta,
            .rms_eps = eps,
            .n_rep = n_heads / n_kv_heads,
            .kv_dim = n_kv_heads * head_dim,
            .use_moe = use_moe,
            .num_experts = num_experts,
            .topk = topk,
            .moe_inter = moe_inter,
            .norm_topk_prob = norm_topk_prob,
            .router_aux_coef = router_aux_coef,
            .lora_rank = lora_rank,
            .lora_scale = lora_scale,
        },
        .extra = extra,
        .data_offset = off,
    };
}

fn cfgCompatibleBase(a: Config, b: Config) bool {
    return a.hidden == b.hidden and a.layers == b.layers and a.vocab == b.vocab and
        a.n_heads == b.n_heads and a.n_kv_heads == b.n_kv_heads and a.head_dim == b.head_dim and
        a.intermediate == b.intermediate and a.use_moe == b.use_moe and a.num_experts == b.num_experts and
        a.topk == b.topk and a.moe_inter == b.moe_inter and a.norm_topk_prob == b.norm_topk_prob;
}

fn writeModelFile(io: Io, alloc: Allocator, path: []const u8, model: *const Model) !void {
    const header = try encodeHeader(alloc, ckpt_magic_model, model.cfg, @intCast(model.params.len));
    defer alloc.free(header);
    const f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(model.params));
}

fn writeResumeFile(io: Io, alloc: Allocator, path: []const u8, model: *const Model, epoch: usize, step_in_epoch: usize) !void {
    const header = try encodeHeader(alloc, ckpt_magic_resume, model.cfg, @intCast(model.params.len));
    defer alloc.free(header);
    const f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(model.params));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(model.adam_m));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(model.adam_v));
    var tail: [24]u8 = undefined;
    std.mem.writeInt(u64, tail[0..8], model.adam_step, .little);
    std.mem.writeInt(u32, tail[8..12], @intCast(epoch), .little);
    std.mem.writeInt(u32, tail[12..16], @intCast(step_in_epoch), .little);
    std.mem.writeInt(u64, tail[16..24], model.optimizer_step_count, .little);
    try f.writeStreamingAll(io, &tail);
}

fn writeLoraFile(io: Io, alloc: Allocator, path: []const u8, model: *const Model) !void {
    const lora = model.lora orelse return error.NoLora;
    const header = try encodeHeader(alloc, ckpt_magic_lora, model.cfg, @intCast(lora.params.len));
    defer alloc.free(header);
    const f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(lora.params));
}

fn writeLoraResumeFile(io: Io, alloc: Allocator, path: []const u8, model: *const Model, epoch: usize, step_in_epoch: usize) !void {
    const lora = model.lora orelse return error.NoLora;
    const header = try encodeHeader(alloc, ckpt_magic_lora_resume, model.cfg, @intCast(lora.params.len));
    defer alloc.free(header);
    const f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(lora.params));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(lora.m));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(lora.v));
    var tail: [16]u8 = undefined;
    std.mem.writeInt(u64, tail[0..8], lora.step, .little);
    std.mem.writeInt(u32, tail[8..12], @intCast(epoch), .little);
    std.mem.writeInt(u32, tail[12..16], @intCast(step_in_epoch), .little);
    try f.writeStreamingAll(io, &tail);
}

const LoadedCheckpoint = struct {
    mm: Io.File.MemoryMap,
    header: ParsedHeader,
};

fn mapCheckpoint(io: Io, path: []const u8, magic: []const u8) !LoadedCheckpoint {
    const f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const st = try f.stat(io);
    var mm = try Io.File.MemoryMap.create(io, f, .{ .len = @intCast(st.size), .protection = .{ .read = true } });
    errdefer mm.destroy(io);
    const header = try parseHeader(mm.memory, magic);
    return .{ .mm = mm, .header = header };
}

fn loadModelFile(io: Io, path: []const u8, model: *Model) !void {
    var lc = try mapCheckpoint(io, path, ckpt_magic_model);
    defer lc.mm.destroy(io);
    if (!cfgCompatibleBase(lc.header.cfg, model.cfg)) return error.CheckpointConfigMismatch;
    const need = model.params.len * 4;
    if (lc.mm.memory.len < lc.header.data_offset + need) return error.CheckpointTruncated;
    @memcpy(std.mem.sliceAsBytes(model.params), lc.mm.memory[lc.header.data_offset .. lc.header.data_offset + need]);
}

fn loadResumeFile(io: Io, path: []const u8, model: *Model, epoch: *usize, step_in_epoch: *usize) !void {
    var lc = try mapCheckpoint(io, path, ckpt_magic_resume);
    defer lc.mm.destroy(io);
    if (!cfgCompatibleBase(lc.header.cfg, model.cfg)) return error.CheckpointConfigMismatch;
    const n = model.params.len;
    const need = lc.header.data_offset + n * 12 + 24;
    if (lc.mm.memory.len < need) return error.CheckpointTruncated;
    var off = lc.header.data_offset;
    @memcpy(std.mem.sliceAsBytes(model.params), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    @memcpy(std.mem.sliceAsBytes(model.adam_m), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    @memcpy(std.mem.sliceAsBytes(model.adam_v), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    model.adam_step = std.mem.readInt(u64, lc.mm.memory[off..][0..8], .little);
    epoch.* = std.mem.readInt(u32, lc.mm.memory[off + 8 ..][0..4], .little);
    step_in_epoch.* = std.mem.readInt(u32, lc.mm.memory[off + 12 ..][0..4], .little);
    model.optimizer_step_count = std.mem.readInt(u64, lc.mm.memory[off + 16 ..][0..8], .little);
}

fn loadLoraFile(io: Io, path: []const u8, model: *Model) !void {
    const lora = model.lora orelse return error.NoLora;
    var lc = try mapCheckpoint(io, path, ckpt_magic_lora);
    defer lc.mm.destroy(io);
    if (!cfgCompatibleBase(lc.header.cfg, model.cfg)) return error.CheckpointConfigMismatch;
    if (lc.header.cfg.lora_rank != lora.rank) return error.CheckpointConfigMismatch;
    const need = lora.params.len * 4;
    if (lc.mm.memory.len < lc.header.data_offset + need) return error.CheckpointTruncated;
    @memcpy(std.mem.sliceAsBytes(lora.params), lc.mm.memory[lc.header.data_offset .. lc.header.data_offset + need]);
}

fn loadLoraResumeFile(io: Io, path: []const u8, model: *Model, epoch: *usize, step_in_epoch: *usize) !void {
    const lora = model.lora orelse return error.NoLora;
    var lc = try mapCheckpoint(io, path, ckpt_magic_lora_resume);
    defer lc.mm.destroy(io);
    if (!cfgCompatibleBase(lc.header.cfg, model.cfg)) return error.CheckpointConfigMismatch;
    if (lc.header.cfg.lora_rank != lora.rank) return error.CheckpointConfigMismatch;
    const n = lora.params.len;
    const need = lc.header.data_offset + n * 12 + 16;
    if (lc.mm.memory.len < need) return error.CheckpointTruncated;
    var off = lc.header.data_offset;
    @memcpy(std.mem.sliceAsBytes(lora.params), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    @memcpy(std.mem.sliceAsBytes(lora.m), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    @memcpy(std.mem.sliceAsBytes(lora.v), lc.mm.memory[off .. off + n * 4]);
    off += n * 4;
    lora.step = std.mem.readInt(u64, lc.mm.memory[off..][0..8], .little);
    epoch.* = std.mem.readInt(u32, lc.mm.memory[off + 8 ..][0..4], .little);
    step_in_epoch.* = std.mem.readInt(u32, lc.mm.memory[off + 12 ..][0..4], .little);
}

// ============================================================================
// 11. 数据与 Prompt 预处理：Dataset、chat template、pretrain/SFT/DPO 数据
// ============================================================================

const LineRange = struct { start: u64, end: u64 };

const Dataset = struct {
    mm: Io.File.MemoryMap,
    lines: []LineRange,

    fn load(io: Io, alloc: Allocator, path: []const u8, max_samples: usize) !Dataset {
        const f = try Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        const st = try f.stat(io);
        var mm = try Io.File.MemoryMap.create(io, f, .{ .len = @intCast(st.size), .protection = .{ .read = true } });
        errdefer mm.destroy(io);
        const data = mm.memory;
        var ranges = std.ArrayList(LineRange).empty;
        var pos: usize = 0;
        while (pos < data.len) {
            if (max_samples != 0 and ranges.items.len >= max_samples) break;
            const rel = std.mem.indexOfScalarPos(u8, data, pos, '\n');
            const end = rel orelse data.len;
            var line_start = pos;
            var line_end = end;
            // 跳过空行。
            while (line_start < line_end and (data[line_start] == ' ' or data[line_start] == '\t' or data[line_start] == '\r')) line_start += 1;
            while (line_end > line_start and (data[line_end - 1] == ' ' or data[line_end - 1] == '\t' or data[line_end - 1] == '\r')) line_end -= 1;
            if (line_end > line_start) {
                try ranges.append(alloc, .{ .start = @intCast(line_start), .end = @intCast(line_end) });
            }
            pos = end + 1;
        }
        const lines = try ranges.toOwnedSlice(alloc);
        return .{ .mm = mm, .lines = lines };
    }

    fn line(self: *const Dataset, idx: usize) []const u8 {
        const r = self.lines[idx];
        return self.mm.memory[@intCast(r.start)..@intCast(r.end)];
    }
};

const SftMsg = struct {
    role: []const u8,
    content: []const u8,
    reasoning: ?[]const u8,
    tool_calls: ?std.json.Value,
};

const system_prompts = [_][]const u8{
    "你是一个知识丰富的AI，尽力为用户提供准确的信息。",
    "你是minimind，一个小巧但有用的语言模型。",
    "你是一个专业的AI助手，请提供有价值的回答。",
    "你是minimind，请尽力帮助用户解决问题。",
    "你是一个可靠的AI，请给出准确的回答。",
    "You are a helpful AI assistant.",
    "You are minimind, a lightweight intelligent assistant.",
    "You are a friendly chatbot. Please answer the user's questions carefully.",
    "You are a knowledgeable AI. Try your best to provide accurate information.",
    "You are minimind, a small but useful language model.",
};

fn jsonTruthy(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
        .integer => |i| i != 0,
        .float => |f| f != 0,
        else => true,
    };
}

fn writeJsonPy(out: *std.ArrayList(u8), alloc: Allocator, v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(alloc, "null"),
        .bool => |b| try out.appendSlice(alloc, if (b) "true" else "false"),
        .integer => |i| {
            var tmp: [32]u8 = undefined;
            try out.appendSlice(alloc, try std.fmt.bufPrint(&tmp, "{d}", .{i}));
        },
        .float => |f| {
            var tmp: [64]u8 = undefined;
            try out.appendSlice(alloc, try std.fmt.bufPrint(&tmp, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(alloc, s),
        .string => |s| try writeJsonString(out, alloc, s),
        .array => |arr| {
            try out.append(alloc, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx != 0) try out.appendSlice(alloc, ", ");
                try writeJsonPy(out, alloc, item);
            }
            try out.append(alloc, ']');
        },
        .object => |obj| {
            try out.append(alloc, '{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |e| {
                if (!first) try out.appendSlice(alloc, ", ");
                first = false;
                try writeJsonString(out, alloc, e.key_ptr.*);
                try out.appendSlice(alloc, ": ");
                try writeJsonPy(out, alloc, e.value_ptr.*);
            }
            try out.append(alloc, '}');
        },
    }
}

fn writeJsonString(out: *std.ArrayList(u8), alloc: Allocator, s: []const u8) !void {
    try out.append(alloc, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            0x08 => try out.appendSlice(alloc, "\\b"),
            0x0C => try out.appendSlice(alloc, "\\f"),
            else => {
                if (c < 0x20) {
                    var tmp: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{c});
                    try out.appendSlice(alloc, esc);
                } else {
                    try out.append(alloc, c);
                }
            },
        }
    }
    try out.append(alloc, '"');
}

fn extractMsg(temp: Allocator, obj: std.json.ObjectMap) !SftMsg {
    const role = if (obj.get("role")) |v| (if (v == .string) v.string else "") else "";
    const content = if (obj.get("content")) |v| (if (v == .string) v.string else "") else "";
    var reasoning: ?[]const u8 = null;
    if (obj.get("reasoning_content")) |v| {
        if (v == .string) reasoning = v.string;
    }
    var tool_calls: ?std.json.Value = null;
    if (obj.get("tool_calls")) |v| {
        switch (v) {
            .string => |s| {
                if (s.len > 0) {
                    const parsed = std.json.parseFromSliceLeaky(std.json.Value, temp, s, .{}) catch null;
                    if (parsed) |pv| tool_calls = pv;
                }
            },
            .array, .object => tool_calls = v,
            else => {},
        }
    }
    return .{ .role = role, .content = content, .reasoning = reasoning, .tool_calls = tool_calls };
}

const PromptOpts = struct {
    system_ratio: f32 = 0.2,
    add_generation_prompt: bool = false,
    open_thinking: bool = false,
};

fn buildPrompt(
    alloc: Allocator,
    temp: Allocator,
    rng: std.Random,
    conv_items: []const std.json.Value,
    opts: PromptOpts,
    prompt: *std.ArrayList(u8),
) !void {
    if (conv_items.len == 0) return error.InvalidData;

    var msgs = try temp.alloc(SftMsg, conv_items.len);
    var any_tools = false;
    var tools_val: ?std.json.Value = null;
    for (conv_items, 0..) |cv, i| {
        const obj = cv.object;
        msgs[i] = try extractMsg(temp, obj);
        if (obj.get("tools")) |tv| {
            if (jsonTruthy(tv)) {
                any_tools = true;
                var parsed_tools: ?std.json.Value = null;
                if (tv == .string) {
                    parsed_tools = std.json.parseFromSliceLeaky(std.json.Value, temp, tv.string, .{}) catch null;
                } else {
                    parsed_tools = tv;
                }
                if (tools_val == null) tools_val = parsed_tools;
            }
        }
    }

    var add_sys = false;
    var sys_prompt: []const u8 = "";
    if (!any_tools and !std.mem.eql(u8, msgs[0].role, "system")) {
        if (rng.float(f32) < opts.system_ratio) {
            add_sys = true;
            sys_prompt = system_prompts[rng.uintLessThan(usize, system_prompts.len)];
        }
    }
    const total_msgs = conv_items.len + @as(usize, if (add_sys) 1 else 0);
    const MsgAt = struct {
        fn get(ms: []const SftMsg, idx: usize, has_sys: bool, sp: []const u8) SftMsg {
            if (has_sys) {
                if (idx == 0) return .{ .role = "system", .content = sp, .reasoning = null, .tool_calls = null };
                return ms[idx - 1];
            }
            return ms[idx];
        }
    };

    prompt.clearRetainingCapacity();
    if (tools_val != null) {
        try prompt.appendSlice(alloc, "<|im_start|>system\n");
        const first = MsgAt.get(msgs, 0, add_sys, sys_prompt);
        if (std.mem.eql(u8, first.role, "system")) {
            try prompt.appendSlice(alloc, first.content);
            try prompt.appendSlice(alloc, "\n\n");
        }
        try prompt.appendSlice(alloc, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        switch (tools_val.?) {
            .array => |arr| {
                for (arr.items) |tool| {
                    try prompt.append(alloc, '\n');
                    try writeJsonPy(prompt, alloc, tool);
                }
            },
            else => {
                try prompt.append(alloc, '\n');
                try writeJsonPy(prompt, alloc, tools_val.?);
            },
        }
        try prompt.appendSlice(alloc, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    } else {
        const first = MsgAt.get(msgs, 0, add_sys, sys_prompt);
        if (std.mem.eql(u8, first.role, "system")) {
            try prompt.appendSlice(alloc, "<|im_start|>system\n");
            try prompt.appendSlice(alloc, first.content);
            try prompt.appendSlice(alloc, "<|im_end|>\n");
        }
    }

    for (0..total_msgs) |i| {
        const m = MsgAt.get(msgs, i, add_sys, sys_prompt);
        if (std.mem.eql(u8, m.role, "user") or (std.mem.eql(u8, m.role, "system") and i != 0)) {
            try prompt.appendSlice(alloc, "<|im_start|>");
            try prompt.appendSlice(alloc, m.role);
            try prompt.append(alloc, '\n');
            try prompt.appendSlice(alloc, m.content);
            try prompt.appendSlice(alloc, "<|im_end|>\n");
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            var reasoning: []const u8 = "";
            var content_eff: []const u8 = m.content;
            if (m.reasoning) |r| {
                reasoning = r;
            } else if (std.mem.indexOf(u8, content_eff, "</think>")) |idx| {
                var before = std.mem.trimEnd(u8, content_eff[0..idx], "\n");
                if (std.mem.lastIndexOf(u8, before, "<think>")) |ti| {
                    before = before[ti + "<think>".len ..];
                }
                reasoning = std.mem.trimStart(u8, before, "\n");
                const last_close = std.mem.lastIndexOf(u8, content_eff, "</think>").?;
                content_eff = std.mem.trimStart(u8, content_eff[last_close + "</think>".len ..], "\n");
            }
            try prompt.appendSlice(alloc, "<|im_start|>assistant\n<think>\n");
            try prompt.appendSlice(alloc, std.mem.trim(u8, reasoning, "\n"));
            try prompt.appendSlice(alloc, "\n</think>\n\n");
            try prompt.appendSlice(alloc, std.mem.trimStart(u8, content_eff, "\n"));

            if (m.tool_calls) |tc_val| {
                if (tc_val == .array) {
                    for (tc_val.array.items, 0..) |tc_raw, k| {
                        if ((k == 0 and content_eff.len > 0) or k != 0) try prompt.append(alloc, '\n');
                        var tc = tc_raw;
                        if (tc == .object and tc.object.get("function") != null) tc = tc.object.get("function").?;
                        const name = if (tc == .object) (if (tc.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "") else "";
                        try prompt.appendSlice(alloc, "<tool_call>\n{\"name\": \"");
                        try prompt.appendSlice(alloc, name);
                        try prompt.appendSlice(alloc, "\", \"arguments\": ");
                        if (tc == .object) {
                            if (tc.object.get("arguments")) |av| {
                                if (av == .string) {
                                    try prompt.appendSlice(alloc, av.string);
                                } else {
                                    try writeJsonPy(prompt, alloc, av);
                                }
                            }
                        }
                        try prompt.appendSlice(alloc, "}\n</tool_call>");
                    }
                }
            }
            try prompt.appendSlice(alloc, "<|im_end|>\n");
        } else if (std.mem.eql(u8, m.role, "tool")) {
            const prev_is_tool = i > 0 and std.mem.eql(u8, MsgAt.get(msgs, i - 1, add_sys, sys_prompt).role, "tool");
            const next_is_tool = i + 1 < total_msgs and std.mem.eql(u8, MsgAt.get(msgs, i + 1, add_sys, sys_prompt).role, "tool");
            if (!prev_is_tool) try prompt.appendSlice(alloc, "<|im_start|>user");
            try prompt.appendSlice(alloc, "\n<tool_response>\n");
            try prompt.appendSlice(alloc, m.content);
            try prompt.appendSlice(alloc, "\n</tool_response>");
            if (!next_is_tool) try prompt.appendSlice(alloc, "<|im_end|>\n");
        }
    }
    if (opts.add_generation_prompt) {
        try prompt.appendSlice(alloc, "<|im_start|>assistant\n");
        if (opts.open_thinking) {
            try prompt.appendSlice(alloc, "<think>\n");
        } else {
            try prompt.appendSlice(alloc, "<think>\n\n</think>\n\n");
        }
    }
}

fn postProcessSftPromptForced(prompt: *std.ArrayList(u8), remove: bool) void {
    const needle = "<think>\n\n</think>\n\n";
    if (!remove) return;
    if (std.mem.indexOf(u8, prompt.items, needle) == null) return;
    var write: usize = 0;
    var read: usize = 0;
    while (read < prompt.items.len) {
        if (read + needle.len <= prompt.items.len and std.mem.eql(u8, prompt.items[read .. read + needle.len], needle)) {
            read += needle.len;
        } else {
            prompt.items[write] = prompt.items[read];
            write += 1;
            read += 1;
        }
    }
    prompt.shrinkRetainingCapacity(write);
}

fn postProcessSftPrompt(prompt: *std.ArrayList(u8), rng: std.Random, remove_think_ratio: f32) void {
    const remove = rng.float(f32) > remove_think_ratio;
    postProcessSftPromptForced(prompt, remove);
}

fn startsWithIds(haystack: []const u32, needle: []const u32) bool {
    if (haystack.len < needle.len) return false;
    return std.mem.eql(u32, haystack[0..needle.len], needle);
}

fn generateSftLabels(input_ids: []const u32, labels: []i32, bos_id: []const u32, eos_id: []const u32) void {
    @memset(labels, -100);
    var i: usize = 0;
    while (i < input_ids.len) {
        if (startsWithIds(input_ids[i..], bos_id)) {
            const start = i + bos_id.len;
            var end = start;
            while (end < input_ids.len) : (end += 1) {
                if (startsWithIds(input_ids[end..], eos_id)) break;
            }
            const lim = @min(end + eos_id.len, input_ids.len);
            var j = start;
            while (j < lim) : (j += 1) labels[j] = @intCast(input_ids[j]);
            i = if (end < input_ids.len) end + eos_id.len else input_ids.len;
        } else {
            i += 1;
        }
    }
}

const Sample = struct { tokens: []u32, labels: []i32 };

const Batch = struct {
    samples: []Sample,
    len: usize = 0,
    valid_total: usize = 0,

    fn init(alloc: Allocator, batch_size: usize, max_seq: usize) !Batch {
        const samples = try alloc.alloc(Sample, batch_size);
        for (samples) |*s| {
            s.* = .{ .tokens = try alloc.alloc(u32, max_seq), .labels = try alloc.alloc(i32, max_seq) };
        }
        return .{ .samples = samples };
    }
};

const SamplePrep = struct {
    alloc: Allocator,
    tok: *Tokenizer,
    args: Args,
    rng: std.Random.DefaultPrng,
    tok_buf: std.ArrayList(u32) = .empty,
    prompt_buf: std.ArrayList(u8) = .empty,
    prompt_buf2: std.ArrayList(u8) = .empty,
    bos_id: []u32,
    eos_id: []u32,
    temp_arena: std.heap.ArenaAllocator,

    fn init(alloc: Allocator, tok: *Tokenizer, args: Args, seed: u64) !SamplePrep {
        var bos_list = std.ArrayList(u32).empty;
        try tok.encodeInto("<|im_start|>assistant\n", &bos_list, 32);
        var eos_list = std.ArrayList(u32).empty;
        try tok.encodeInto("<|im_end|>\n", &eos_list, 32);

        return .{
            .alloc = alloc,
            .tok = tok,
            .args = args,
            .rng = std.Random.DefaultPrng.init(seed),
            .tok_buf = .empty,
            .prompt_buf = .empty,
            .prompt_buf2 = .empty,
            .bos_id = try alloc.dupe(u32, bos_list.items),
            .eos_id = try alloc.dupe(u32, eos_list.items),
            .temp_arena = std.heap.ArenaAllocator.init(alloc),
        };
    }
};

fn preparePretrainSample(prep: *SamplePrep, line: []const u8, tokens: []u32, labels: []i32) !void {
    const temp = prep.temp_arena.allocator();
    const root_val = try std.json.parseFromSliceLeaky(std.json.Value, temp, line, .{});
    const text = root_val.object.get("text") orelse return error.InvalidData;
    const text_str = if (text == .string) text.string else return error.InvalidData;
    const T = tokens.len;

    prep.tok_buf.clearRetainingCapacity();
    try prep.tok.encodeInto(text_str, &prep.tok_buf, T - 2);
    tokens[0] = prep.tok.bos_id;
    const n = @min(prep.tok_buf.items.len, T - 2);
    @memcpy(tokens[1 .. 1 + n], prep.tok_buf.items[0..n]);
    tokens[1 + n] = prep.tok.eos_id;
    var pos = 2 + n;
    while (pos < T) : (pos += 1) tokens[pos] = prep.tok.pad_id;
    for (0..T) |i| {
        labels[i] = if (tokens[i] == prep.tok.pad_id) -100 else @intCast(tokens[i]);
    }
}

fn prepareSftSample(prep: *SamplePrep, line: []const u8, tokens: []u32, labels: []i32) !void {
    const temp = prep.temp_arena.allocator();
    const root_val = try std.json.parseFromSliceLeaky(std.json.Value, temp, line, .{});
    const convs = root_val.object.get("conversations") orelse return error.InvalidData;
    const rng = prep.rng.random();
    try buildPrompt(prep.alloc, temp, rng, convs.array.items, .{ .system_ratio = prep.args.sft_system_ratio }, &prep.prompt_buf);
    postProcessSftPrompt(&prep.prompt_buf, rng, prep.args.sft_remove_think_ratio);

    const T = tokens.len;
    prep.tok_buf.clearRetainingCapacity();
    try prep.tok.encodeInto(prep.prompt_buf.items, &prep.tok_buf, T);
    const n = @min(prep.tok_buf.items.len, T);
    @memcpy(tokens[0..n], prep.tok_buf.items[0..n]);
    var pos = n;
    while (pos < T) : (pos += 1) tokens[pos] = prep.tok.pad_id;
    generateSftLabels(tokens, labels, prep.bos_id, prep.eos_id);
}

fn prepareLine(prep: *SamplePrep, mode: Mode, line: []const u8, tokens: []u32, labels: []i32) !void {
    if (mode == .pretrain) {
        try preparePretrainSample(prep, line, tokens, labels);
    } else {
        try prepareSftSample(prep, line, tokens, labels);
    }
    // 字符串拷贝完成后重置临时 JSON 分配。
    _ = prep.temp_arena.reset(.retain_capacity);
}

// ---- DPO 数据 ----

const DpoPair = struct {
    xc: []u32,
    yc: []u32,
    mc: []f32,
    xr: []u32,
    yr: []u32,
    mr: []f32,
};

const DpoBatch = struct {
    pairs: []DpoPair,
    len: usize = 0,
    seq_len: usize = 0,

    fn init(alloc: Allocator, batch_size: usize, max_seq_len: usize) !DpoBatch {
        const T = max_seq_len - 1;
        const pairs = try alloc.alloc(DpoPair, batch_size);
        for (pairs) |*p| {
            p.* = .{
                .xc = try alloc.alloc(u32, T),
                .yc = try alloc.alloc(u32, T),
                .mc = try alloc.alloc(f32, T),
                .xr = try alloc.alloc(u32, T),
                .yr = try alloc.alloc(u32, T),
                .mr = try alloc.alloc(f32, T),
            };
        }
        return .{ .pairs = pairs, .seq_len = T };
    }
};

fn prepareDpoSide(
    prep: *SamplePrep,
    temp: Allocator,
    convs: []const std.json.Value,
    prompt: *std.ArrayList(u8),
    remove_empty: bool,
    x_out: []u32,
    y_out: []u32,
    m_out: []f32,
) !void {
    const rng = prep.rng.random();
    try buildPrompt(prep.alloc, temp, rng, convs, .{ .system_ratio = 0 }, prompt);
    postProcessSftPromptForced(prompt, remove_empty);
    const max_len = x_out.len + 1;
    prep.tok_buf.clearRetainingCapacity();
    try prep.tok.encodeInto(prompt.items, &prep.tok_buf, max_len);
    const full = try temp.alloc(u32, max_len);
    const labels = try temp.alloc(i32, max_len);
    const n = @min(prep.tok_buf.items.len, max_len);
    @memcpy(full[0..n], prep.tok_buf.items[0..n]);
    var pos = n;
    while (pos < max_len) : (pos += 1) full[pos] = prep.tok.pad_id;
    generateSftLabels(full, labels, prep.bos_id, prep.eos_id);
    for (0..max_len - 1) |t| {
        x_out[t] = full[t];
        y_out[t] = full[t + 1];
        m_out[t] = if (labels[t + 1] >= 0) 1.0 else 0.0;
    }
}

fn prepareDpoPair(prep: *SamplePrep, line: []const u8, pair: *DpoPair) !void {
    const temp = prep.temp_arena.allocator();
    const root_val = try std.json.parseFromSliceLeaky(std.json.Value, temp, line, .{});
    const chosen = root_val.object.get("chosen") orelse return error.InvalidData;
    const rejected = root_val.object.get("rejected") orelse return error.InvalidData;
    const rng = prep.rng.random();
    const remove_empty = rng.float(f32) > prep.args.sft_remove_think_ratio;
    try prepareDpoSide(prep, temp, chosen.array.items, &prep.prompt_buf, remove_empty, pair.xc, pair.yc, pair.mc);
    try prepareDpoSide(prep, temp, rejected.array.items, &prep.prompt_buf2, remove_empty, pair.xr, pair.yr, pair.mr);
    _ = prep.temp_arena.reset(.retain_capacity);
}

fn ckptBasePath(alloc: Allocator, dir: []const u8, name: []const u8, cfg: Config) ![]u8 {
    const moe_suffix = if (cfg.use_moe) "_moe" else "";
    return std.fmt.allocPrint(alloc, "{s}/{s}_{d}{s}", .{ dir, name, cfg.hidden, moe_suffix });
}

// ============================================================================
// 12. 学习率调度
// ============================================================================

fn getLr(step: usize, total_steps: usize, lr: f32, warmup_ratio: f32) f32 {
    const warmup: usize = if (warmup_ratio > 0)
        @max(1, @as(usize, @intFromFloat(@as(f64, @floatFromInt(total_steps)) * @as(f64, @floatCast(warmup_ratio)))))
    else
        0;
    if (warmup > 0 and step <= warmup) {
        return lr * @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(warmup));
    }
    const denom = @max(@as(usize, 1), total_steps - warmup);
    const angle = std.math.pi * @as(f64, @floatFromInt(step - warmup)) / @as(f64, @floatFromInt(denom));
    return lr * @as(f32, @floatCast(0.1 + 0.45 * (1.0 + @cos(angle))));
}

fn cosineSchedLr(update_index: usize, total_steps: usize, base_lr: f32) f32 {
    const eta_min = base_lr / 10.0;
    if (total_steps == 0) return base_lr;
    const t: f64 = @floatFromInt(@min(update_index, total_steps));
    const tm: f64 = @floatFromInt(total_steps);
    const factor: f32 = @floatCast(0.5 * (1.0 + @cos(std.math.pi * t / tm)));
    return eta_min + (base_lr - eta_min) * factor;
}

// ============================================================================
// 13. 训练模式
// ============================================================================
// 每个模式都按同一顺序阅读：入口函数 → 数据准备（第 11 节）→ 前向/损失 →
// 反向/梯度缩放 → 优化器 → 日志与保存。
// 监督模式 pretrain / sft / lora 共享 ModeSetup 与 runSupervised；
// DPO、GRPO、PPO、Agent、蒸馏、Tokenizer 训练各自独立成节。

// ============================================================================
// 13.0 训练模式公共设施：ModeSetup
// ============================================================================

/// 监督训练和 DPO 共用的初始化结果：checkpoint 路径、续训状态、
/// 线程池、mmap 数据集、激活缓存、样本预处理和打乱后的索引。
const ModeSetup = struct {
    io: Io,
    cfg: Config,
    model_path: []const u8,
    resume_path: []const u8,
    start_epoch: usize,
    resume_step: usize,
    pool: *Pool,
    dataset: Dataset,
    cache: Cache,
    prep: SamplePrep,
    indices: []u32,
    iters: usize,

    fn init(alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !ModeSetup {
        const cfg = model.cfg;
        const weight_name = if (args.mode == .lora) args.lora_name else args.save_weight;
        const base_path = try ckptBasePath(alloc, args.save_dir, weight_name, cfg);
        const model_path = try std.fmt.allocPrint(alloc, "{s}.bin", .{base_path});
        const resume_path = try std.fmt.allocPrint(alloc, "{s}_resume.bin", .{base_path});

        var start_epoch: usize = 0;
        var resume_step: usize = 0;
        if (args.from_resume) {
            if (pathExists(io, resume_path)) {
                if (args.mode == .lora) {
                    try loadLoraResumeFile(io, resume_path, model, &start_epoch, &resume_step);
                    logPrint(io, "Resumed LoRA from {s} (epoch {d}, step {d}, optimizer_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, model.lora.?.step });
                } else {
                    try loadResumeFile(io, resume_path, model, &start_epoch, &resume_step);
                    logPrint(io, "Resumed from {s} (epoch {d}, step {d}, optimizer_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, model.adam_step });
                }
            } else {
                logPrint(io, "No resume checkpoint at {s}, starting fresh\n", .{resume_path});
            }
        }

        try Io.Dir.cwd().createDirPath(io, args.save_dir);
        const pool = try Pool.init(io, alloc, args.threads);
        logPrint(io, "Indexing dataset {s} ...\n", .{args.data_path});
        const dataset = try Dataset.load(io, alloc, args.data_path, args.max_samples);
        if (dataset.lines.len == 0) die(io, "dataset is empty: {s}", .{args.data_path});
        logPrint(io, "Dataset samples: {d}, threads: {d}\n", .{ dataset.lines.len, pool.n_threads });

        const cache = try Cache.init(alloc, cfg);
        const prep = try SamplePrep.init(alloc, tok, args, args.seed);
        const indices = try alloc.alloc(u32, dataset.lines.len);
        for (indices, 0..) |*v, i| v.* = @intCast(i);
        const iters = (dataset.lines.len + args.batch_size - 1) / args.batch_size;

        return .{
            .io = io,
            .cfg = cfg,
            .model_path = model_path,
            .resume_path = resume_path,
            .start_epoch = start_epoch,
            .resume_step = resume_step,
            .pool = pool,
            .dataset = dataset,
            .cache = cache,
            .prep = prep,
            .indices = indices,
            .iters = iters,
        };
    }

    fn deinit(self: *ModeSetup) void {
        self.pool.deinit();
        self.dataset.mm.destroy(self.io);
    }
};

// ============================================================================
// 13.1 监督训练：pretrain / sft / lora
// ============================================================================

/// pretrain / sft / lora 共用同一个监督训练循环：
/// 差别只在 prepareLine 的数据准备、优化器更新对象（LoRA 或全量参数）以及保存格式。
fn runSupervised(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    _ = init;
    var setup = try ModeSetup.init(alloc, io, tok, model, args);
    defer setup.deinit();

    const cfg = setup.cfg;
    const pool = setup.pool;
    const indices = setup.indices;
    const iters = setup.iters;
    const total_steps = args.epochs * iters;

    var batch = try Batch.init(alloc, args.batch_size, cfg.max_seq);
    logPrint(io, "Training mode={s}, epochs={d}, iters/epoch={d}, total_steps={d}, batch_size={d}, accumulation_steps={d}, lr={d}\n", .{
        @tagName(args.mode), args.epochs, iters, total_steps, args.batch_size, args.accumulation_steps, args.learning_rate,
    });

    var epoch: usize = setup.start_epoch;
    var first_epoch_skip: usize = setup.resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == setup.start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        const epoch_start_ms = nowMillis(io);
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_in_batch = sample_end - sample_start;
            batch.len = n_in_batch;
            batch.valid_total = 0;
            for (0..n_in_batch) |bi| {
                try prepareLine(&setup.prep, args.mode, setup.dataset.line(indices[sample_start + bi]), batch.samples[bi].tokens, batch.samples[bi].labels);
                var valid: usize = 0;
                for (batch.samples[bi].labels[1..]) |lab| {
                    if (lab >= 0) valid += 1;
                }
                batch.valid_total += valid;
            }
            const lr = getLr(epoch * iters + step, total_steps, args.learning_rate, args.warmup_ratio);
            var ce_sum: f64 = 0;
            var aux_sum: f64 = 0;
            if (batch.valid_total > 0) {
                const ce_scale: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(batch.valid_total)));
                const aux_scale: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(n_in_batch)));
                for (0..n_in_batch) |bi| {
                    const res = forwardBackward(
                        model,
                        &setup.cache,
                        pool,
                        batch.samples[bi].tokens,
                        batch.samples[bi].labels,
                        cfg.max_seq,
                        ce_scale,
                        aux_scale,
                    );
                    ce_sum += res.ce_sum;
                    aux_sum += res.aux_loss;
                }
            }
            const ce_mean: f64 = if (batch.valid_total > 0) ce_sum / @as(f64, @floatFromInt(batch.valid_total)) else 0.0;
            const aux_avg = aux_sum / @as(f64, @floatFromInt(n_in_batch));
            const current_loss = ce_mean + aux_avg;

            if (step % args.accumulation_steps == 0 or step == iters) {
                if (args.mode == .lora) {
                    const lora = model.lora.?;
                    _ = clipGradNorm(lora.grads, args.grad_clip);
                    adamwStepLora(lora, lr, 0.01);
                    @memset(lora.grads, 0);
                } else {
                    _ = clipGradNorm(model.grads, args.grad_clip);
                    adamwStep(model, lr, 0.01);
                    @memset(model.grads, 0);
                }
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const spend_ms = nowMillis(io) - epoch_start_ms;
                const done = step - skip;
                const eta_min: i64 = if (done > 0) @divTrunc(spend_ms * @as(i64, @intCast(iters - step)), @as(i64, @intCast(done)) * 60000) else 0;
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), loss: {d:.4}, logits_loss: {d:.4}, aux_loss: {d:.4}, lr: {d:.8}, epoch_time: {d}min\n", .{
                    epoch + 1, args.epochs, step, iters, current_loss, ce_mean, aux_avg, lr, eta_min,
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                if (args.mode == .lora) {
                    try writeLoraFile(io, alloc, setup.model_path, model);
                    try writeLoraResumeFile(io, alloc, setup.resume_path, model, epoch, step);
                } else {
                    try writeModelFile(io, alloc, setup.model_path, model);
                    try writeResumeFile(io, alloc, setup.resume_path, model, epoch, step);
                }
                logPrint(io, "Saved {s} and {s}\n", .{ setup.model_path, setup.resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.2 DPO：直接偏好优化
// ============================================================================

// ---- DPO 辅助函数 ----

fn maskedLogProbSum(model: *Model, cache: *Cache, pool: *Pool, tokens: []const u32, targets: []const u32, mask: []const f32, T: usize, V: usize) f64 {
    forwardModel(model, cache, pool, tokens, T);
    var sum: f64 = 0;
    for (0..T) |t| {
        if (mask[t] <= 0) continue;
        const row = cache.logits[t * V ..][0..V];
        var max_val: f32 = -std.math.inf(f32);
        for (row) |x| {
            if (x > max_val) max_val = x;
        }
        var sum_exp: f64 = 0;
        for (row) |x| sum_exp += @exp(x - max_val);
        const logp = @as(f64, @floatCast(row[targets[t]] - max_val)) - @log(sum_exp);
        sum += logp;
    }
    return sum;
}

fn prepareDpoLogitGrads(logits: []f32, targets: []const u32, mask: []const f32, grad_scalar: f32, T: usize, V: usize) void {
    for (0..T) |t| {
        const row = logits[t * V ..][0..V];
        if (mask[t] <= 0) {
            @memset(row, 0);
            continue;
        }
        var max_val: f32 = -std.math.inf(f32);
        for (row) |x| {
            if (x > max_val) max_val = x;
        }
        var sum_exp: f64 = 0;
        for (row) |*x| {
            const e = @exp(x.* - max_val);
            x.* = e;
            sum_exp += e;
        }
        const g = grad_scalar * mask[t];
        const scale = -g / @as(f32, @floatCast(sum_exp));
        for (row) |*x| x.* *= scale;
        row[targets[t]] += g;
    }
}

fn dpoPairLoss(x: f32) struct { loss: f32, deriv: f32 } {
    if (x >= 0) {
        const e = @exp(-x);
        return .{ .loss = @log(1.0 + e), .deriv = -e / (1.0 + e) };
    } else {
        const e = @exp(x);
        return .{ .loss = -x + @log(1.0 + e), .deriv = -1.0 / (1.0 + e) };
    }
}

/// DPO：先算参考/策略模型对 chosen/rejected 的 masked logprob，
/// 再用 DPO 损失和 logits 梯度反传。
fn runDPO(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    _ = init;
    var setup = try ModeSetup.init(alloc, io, tok, model, args);
    defer setup.deinit();

    const cfg = setup.cfg;
    const pool = setup.pool;
    const indices = setup.indices;
    const iters = setup.iters;
    const total_steps = args.epochs * iters;

    var ref_model = try Model.cloneForRef(alloc, model);
    var dpo_batch = try DpoBatch.init(alloc, args.batch_size, args.max_seq_len);
    const T = args.max_seq_len - 1;
    const V = cfg.vocab;
    logPrint(io, "Training mode=dpo, epochs={d}, iters/epoch={d}, pairs/batch={d}, seq_len={d}, beta={d}\n", .{ args.epochs, iters, args.batch_size, T, args.beta });

    var epoch: usize = setup.start_epoch;
    var first_epoch_skip: usize = setup.resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == setup.start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        const epoch_start_ms = nowMillis(io);
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_pairs = sample_end - sample_start;
            dpo_batch.len = n_pairs;
            for (0..n_pairs) |bi| {
                try prepareDpoPair(&setup.prep, setup.dataset.line(indices[sample_start + bi]), &dpo_batch.pairs[bi]);
            }
            const lr = getLr(epoch * iters + step, total_steps, args.learning_rate, args.warmup_ratio);
            const aux_scale: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(2 * n_pairs)));
            var dpo_loss_sum: f64 = 0;
            var aux_sum: f64 = 0;
            const beta: f32 = args.beta;
            for (0..n_pairs) |i| {
                const p = &dpo_batch.pairs[i];
                const ref_c = maskedLogProbSum(&ref_model, &setup.cache, pool, p.xc, p.yc, p.mc, T, V);
                const ref_r = maskedLogProbSum(&ref_model, &setup.cache, pool, p.xr, p.yr, p.mr, T, V);
                const pol_c = maskedLogProbSum(model, &setup.cache, pool, p.xc, p.yc, p.mc, T, V);
                const pol_r = maskedLogProbSum(model, &setup.cache, pool, p.xr, p.yr, p.mr, T, V);
                const x: f32 = beta * @as(f32, @floatCast((pol_c - pol_r) - (ref_c - ref_r)));
                const pl = dpoPairLoss(x);
                dpo_loss_sum += pl.loss;
                const pair_scale: f64 = 1.0 / (@as(f64, @floatFromInt(args.accumulation_steps)) * @as(f64, @floatFromInt(n_pairs)));
                const grad_c: f32 = @floatCast(pair_scale * @as(f64, pl.deriv) * @as(f64, beta));
                const grad_r: f32 = -grad_c;

                forwardModel(model, &setup.cache, pool, p.xc, T);
                const aux_c = setup.cache.aux_loss;
                prepareDpoLogitGrads(setup.cache.logits, p.yc, p.mc, grad_c, T, V);
                backwardModel(model, &setup.cache, pool, p.xc, T, aux_scale);
                aux_sum += aux_c;

                forwardModel(model, &setup.cache, pool, p.xr, T);
                const aux_r = setup.cache.aux_loss;
                prepareDpoLogitGrads(setup.cache.logits, p.yr, p.mr, grad_r, T, V);
                backwardModel(model, &setup.cache, pool, p.xr, T, aux_scale);
                aux_sum += aux_r;
            }
            const dpo_loss_val = dpo_loss_sum / @as(f64, @floatFromInt(n_pairs));
            const aux_avg = aux_sum / @as(f64, @floatFromInt(2 * n_pairs));
            const current_loss = dpo_loss_val + aux_avg;

            if (step % args.accumulation_steps == 0 or step == iters) {
                _ = clipGradNorm(model.grads, args.grad_clip);
                adamwStep(model, lr, 0.01);
                @memset(model.grads, 0);
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const spend_ms = nowMillis(io) - epoch_start_ms;
                const done = step - skip;
                const eta_min: i64 = if (done > 0) @divTrunc(spend_ms * @as(i64, @intCast(iters - step)), @as(i64, @intCast(done)) * 60000) else 0;
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), loss: {d:.4}, dpo_loss: {d:.4}, aux_loss: {d:.4}, learning_rate: {d:.8}, epoch_time: {d:.3}min\n", .{
                    epoch + 1, args.epochs, step, iters, current_loss, dpo_loss_val, aux_avg, lr, @as(f64, @floatFromInt(eta_min)),
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                try writeModelFile(io, alloc, setup.model_path, model);
                try writeResumeFile(io, alloc, setup.resume_path, model, epoch, step);
                logPrint(io, "Saved {s} and {s}\n", .{ setup.model_path, setup.resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.3 GRPO（别名 rl）：RL 公共函数 + GRPO / CISPO 训练循环
// ============================================================================

const TokenScore = struct { logit: f32, idx: u32 };

fn tokenScoreLess(_: void, a: TokenScore, b: TokenScore) bool {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.idx < b.idx;
}

fn sampleToken(raw_row: []const f32, sorter: []TokenScore, temperature: f32, top_k: usize, top_p: f32, rng: std.Random, raw_logp: *f32) u32 {
    const V = raw_row.len;
    var maxv: f32 = -std.math.inf(f32);
    for (raw_row) |x| {
        if (x > maxv) maxv = x;
    }
    var sum_exp: f64 = 0;
    for (raw_row) |x| sum_exp += @exp(x - maxv);
    const lse: f32 = maxv + @as(f32, @floatCast(@log(sum_exp)));
    for (0..V) |i| sorter[i] = .{ .logit = raw_row[i] / temperature, .idx = @intCast(i) };
    std.mem.sort(TokenScore, sorter[0..V], {}, tokenScoreLess);
    const k = if (top_k > 0 and top_k < V) top_k else V;
    const max_scaled = sorter[0].logit;
    var denom: f64 = 0;
    for (0..k) |j| denom += @exp(sorter[j].logit - max_scaled);
    var kept: usize = k;
    if (top_p < 1.0 and denom > 0) {
        var cum: f64 = 0;
        for (0..k) |j| {
            if (j > 0 and cum > @as(f64, @floatCast(top_p))) {
                kept = j;
                break;
            }
            cum += @exp(sorter[j].logit - max_scaled) / denom;
        }
    }
    var kept_sum: f64 = 0;
    for (0..kept) |j| kept_sum += @exp(sorter[j].logit - max_scaled);
    const u = rng.float(f64) * kept_sum;
    var acc: f64 = 0;
    var chosen: u32 = sorter[0].idx;
    for (0..kept) |j| {
        acc += @exp(sorter[j].logit - max_scaled);
        chosen = sorter[j].idx;
        if (u <= acc) break;
    }
    raw_logp.* = raw_row[chosen] - lse;
    return chosen;
}

const RLSeq = struct {
    tokens: []u32,
    prompt_len: usize = 0,
    completion_len: usize = 0,
    old_logps: []f32,
    ref_logps: []f32,
    old_values: []f32,
    token_adv: []f32,
    token_ret: []f32,
    reward: f32 = 0,
    advantage: f32 = 0,
};

fn allocRLSeq(alloc: Allocator, cfg: Config, max_gen: usize) !RLSeq {
    return .{
        .tokens = try alloc.alloc(u32, cfg.max_seq),
        .old_logps = try alloc.alloc(f32, max_gen),
        .ref_logps = try alloc.alloc(f32, max_gen),
        .old_values = try alloc.alloc(f32, max_gen),
        .token_adv = try alloc.alloc(f32, max_gen),
        .token_ret = try alloc.alloc(f32, max_gen),
    };
}

const RLContext = struct {
    alloc: Allocator,
    io: Io,
    tok: *Tokenizer,
    args: Args,
    cfg: Config,
    pool: *Pool,
    cache: *Cache,
    prep: *SamplePrep,
    sorter: []TokenScore,
    decode_buf: std.ArrayList(u8) = .empty,
    rep_tokens: std.ArrayList(u64) = .empty,
    rep_word: std.ArrayList(u8) = .empty,
};

fn isCjk(cp: u21) bool {
    return switch (cp) {
        0x3007 => true,
        0x3040...0x30FF => true,
        0x3400...0x4DBF => true,
        0x4E00...0x9FFF => true,
        0xF900...0xFAFF => true,
        0xAC00...0xD7AF => true,
        0x20000...0x2EE5F => true,
        0x2F800...0x2FA1F => true,
        0x30000...0x3347F => true,
        else => false,
    };
}

fn stripUtf8(s: []const u8) []const u8 {
    var i: usize = 0;
    while (i < s.len) {
        const c = decodeCpAt(s, i);
        if (!isUnicodeSpace(c.cp)) break;
        i += c.len;
    }
    var end = i;
    var j = i;
    while (j < s.len) {
        const c = decodeCpAt(s, j);
        if (!isUnicodeSpace(c.cp)) end = j + c.len;
        j += c.len;
    }
    return s[i..end];
}

fn utf8Len(s: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < s.len) {
        const c = decodeCpAt(s, i);
        i += c.len;
        n += 1;
    }
    return n;
}

fn computeRepPenalty(ctx: *RLContext, text: []const u8) f32 {
    const alloc = ctx.alloc;
    ctx.rep_tokens.clearRetainingCapacity();
    ctx.rep_word.clearRetainingCapacity();
    const FlushFn = struct {
        fn flush(ctx2: *RLContext) !void {
            if (ctx2.rep_word.items.len == 0) return;
            const h = std.hash.Wyhash.hash(0, ctx2.rep_word.items);
            try ctx2.rep_tokens.append(ctx2.alloc, h);
            ctx2.rep_word.clearRetainingCapacity();
        }
    };
    var i: usize = 0;
    while (i < text.len) {
        const c = decodeCpAt(text, i);
        var cp = c.cp;
        if (cp >= 'A' and cp <= 'Z') cp = cp + 32;
        i += c.len;
        if (isCjk(cp)) {
            FlushFn.flush(ctx) catch return 0;
            const buf = [_]u8{ @intCast(cp & 0xFF), @intCast((cp >> 8) & 0xFF), @intCast((cp >> 16) & 0xFF) };
            ctx.rep_tokens.append(alloc, std.hash.Wyhash.hash(1, &buf)) catch return 0;
        } else if (classifyCp(cp) == .letter or classifyCp(cp) == .number or cp == '_') {
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &enc) catch 0;
            ctx.rep_word.appendSlice(alloc, enc[0..n]) catch return 0;
        } else if (isUnicodeSpace(cp)) {
            FlushFn.flush(ctx) catch return 0;
        } else {
            FlushFn.flush(ctx) catch return 0;
            var enc: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &enc) catch 0;
            ctx.rep_tokens.append(alloc, std.hash.Wyhash.hash(2, enc[0..n])) catch return 0;
        }
    }
    FlushFn.flush(ctx) catch return 0;
    const toks = ctx.rep_tokens.items;
    if (toks.len < 3) return 0.0;
    var seen = std.AutoHashMap(u64, void).init(std.heap.page_allocator);
    defer seen.deinit();
    var total: usize = 0;
    var uniq: usize = 0;
    var p: usize = 0;
    while (p + 3 <= toks.len) : (p += 1) {
        const key = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(toks[p .. p + 3]));
        total += 1;
        if (!seen.contains(key)) {
            seen.put(key, {}) catch return 0;
            uniq += 1;
        }
    }
    if (total == 0) return 0.0;
    const un = total - uniq;
    return @min(@as(f32, 0.5), @as(f32, @floatFromInt(un)) / @as(f32, @floatFromInt(total)));
}

fn computeRuleReward(ctx: *RLContext, response: []const u8) f32 {
    var reward: f32 = 0;
    const stripped = stripUtf8(response);
    const l1 = utf8Len(stripped);
    if (l1 >= 20 and l1 <= 800) reward += 0.5 else reward -= 0.5;
    var answer: []const u8 = response;
    const close_tag = "</think>";
    if (std.mem.indexOf(u8, response, close_tag)) |idx| {
        const thinking = response[0..idx];
        const tl = utf8Len(stripUtf8(thinking));
        if (tl >= 20 and tl <= 300) reward += 1.0 else reward -= 0.5;
        var count: usize = 0;
        var pos: usize = 0;
        while (pos < response.len) {
            if (std.mem.indexOf(u8, response[pos..], close_tag)) |off| {
                count += 1;
                pos = pos + off + close_tag.len;
            } else break;
        }
        if (count == 1) reward += 0.25 else reward -= 0.25;
        answer = stripUtf8(response[idx + close_tag.len ..]);
    }
    reward -= computeRepPenalty(ctx, answer);
    return reward;
}

fn prepareRlaifPromptTokens(prep: *SamplePrep, line: []const u8, out: *std.ArrayList(u32)) !void {
    const temp = prep.temp_arena.allocator();
    const root_val = try std.json.parseFromSliceLeaky(std.json.Value, temp, line, .{});
    const convs = root_val.object.get("conversations") orelse return error.InvalidData;
    const items = convs.array.items;
    if (items.len < 2) return error.InvalidData;
    const rng = prep.rng.random();
    const use_thinking = rng.float(f32) < prep.args.thinking_ratio;
    try buildPrompt(prep.alloc, temp, rng, items[0 .. items.len - 1], .{
        .system_ratio = prep.args.sft_system_ratio,
        .add_generation_prompt = true,
        .open_thinking = use_thinking,
    }, &prep.prompt_buf);
    prep.tok_buf.clearRetainingCapacity();
    const limit = prep.prompt_buf.items.len + 64;
    try prep.tok.encodeInto(prep.prompt_buf.items, &prep.tok_buf, limit);
    const total = prep.tok_buf.items.len;
    const maxp = prep.args.max_seq_len;
    const start = if (total > maxp) total - maxp else 0;
    out.clearRetainingCapacity();
    try out.appendSlice(prep.alloc, prep.tok_buf.items[start..total]);
    _ = prep.temp_arena.reset(.retain_capacity);
}

fn generateSequence(ctx: *RLContext, model: *Model, prompt_ids: []const u32, rng: std.Random, seq: *RLSeq) !void {
    const cfg = ctx.cfg;
    const args = ctx.args;
    const P = prompt_ids.len;
    if (P >= cfg.max_seq) return error.PromptTooLong;
    @memcpy(seq.tokens[0..P], prompt_ids);
    seq.prompt_len = P;
    const max_new = @min(args.max_gen_len, cfg.max_seq - P);
    var c: usize = 0;
    while (c < max_new) {
        const T = P + c;
        forwardModel(model, ctx.cache, ctx.pool, seq.tokens[0..T], T);
        const row = ctx.cache.logits[(T - 1) * cfg.vocab ..][0..cfg.vocab];
        var raw_lp: f32 = 0;
        const tok_id = sampleToken(row, ctx.sorter, args.temperature, args.top_k, args.top_p, rng, &raw_lp);
        seq.tokens[T] = tok_id;
        seq.old_logps[c] = raw_lp;
        c += 1;
        if (tok_id == ctx.tok.eos_id) break;
    }
    seq.completion_len = c;
    ctx.decode_buf.clearRetainingCapacity();
    try ctx.tok.decodeInto(seq.tokens[P .. P + c], &ctx.decode_buf, true);
    seq.reward = computeRuleReward(ctx, ctx.decode_buf.items);
}

fn computeSeqRawLogp(row_logits: []const f32, target: u32) f32 {
    var maxv: f32 = -std.math.inf(f32);
    for (row_logits) |x| {
        if (x > maxv) maxv = x;
    }
    var sum: f64 = 0;
    for (row_logits) |x| sum += @exp(x - maxv);
    return (row_logits[target] - maxv) - @as(f32, @floatCast(@log(sum)));
}

/// GRPO / CISPO：每条 prompt 采样一组回复，按组内奖励计算 advantage，
/// 再做带 KL 约束的策略梯度更新。
fn runGRPO(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    _ = init;
    const cfg = model.cfg;
    const V = cfg.vocab;
    const base_weight_name = args.save_weight;
    const base_path = try ckptBasePath(alloc, args.save_dir, base_weight_name, cfg);
    const model_path = try std.fmt.allocPrint(alloc, "{s}.bin", .{base_path});
    const resume_path = try std.fmt.allocPrint(alloc, "{s}_resume.bin", .{base_path});

    var ref_model = try Model.cloneForRef(alloc, model);

    var start_epoch: usize = 0;
    var resume_step: usize = 0;
    if (args.from_resume) {
        if (pathExists(io, resume_path)) {
            try loadResumeFile(io, resume_path, model, &start_epoch, &resume_step);
            logPrint(io, "Resumed from {s} (epoch {d}, step {d}, optimizer_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, model.adam_step });
        } else logPrint(io, "No resume checkpoint at {s}, starting fresh\n", .{resume_path});
    }
    try Io.Dir.cwd().createDirPath(io, args.save_dir);
    const pool = try Pool.init(io, alloc, args.threads);
    defer pool.deinit();
    var dataset = try Dataset.load(io, alloc, args.data_path, args.max_samples);
    defer dataset.mm.destroy(io);
    if (dataset.lines.len == 0) die(io, "dataset is empty: {s}", .{args.data_path});
    var cache = try Cache.init(alloc, cfg);
    var prep = try SamplePrep.init(alloc, tok, args, args.seed);
    const sorter = try alloc.alloc(TokenScore, V);
    var ctx = RLContext{
        .alloc = alloc,
        .io = io,
        .tok = tok,
        .args = args,
        .cfg = cfg,
        .pool = pool,
        .cache = &cache,
        .prep = &prep,
        .sorter = sorter,
    };

    const indices = try alloc.alloc(u32, dataset.lines.len);
    for (indices, 0..) |*v, i| v.* = @intCast(i);
    const iters = (dataset.lines.len + args.batch_size - 1) / args.batch_size;
    const updates_per_epoch = (iters + args.accumulation_steps - 1) / args.accumulation_steps;
    const total_updates = @max(@as(usize, 1), updates_per_epoch * args.epochs);
    logPrint(io, "Training mode=grpo, epochs={d}, iters/epoch={d}, batch_size={d}, num_generations={d}, max_gen_len={d}, loss_type={s}\n", .{
        args.epochs, iters, args.batch_size, args.num_generations, args.max_gen_len, args.loss_type,
    });

    var gen_arena = std.heap.ArenaAllocator.init(alloc);
    defer gen_arena.deinit();

    var epoch: usize = start_epoch;
    var first_epoch_skip: usize = resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            _ = gen_arena.reset(.retain_capacity);
            const ga = gen_arena.allocator();
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_prompts = sample_end - sample_start;
            const G = args.num_generations;
            const n_seq = n_prompts * G;
            const seqs = try ga.alloc(RLSeq, n_seq);
            var prompt_buf = std.ArrayList(u32).empty;
            var gen_rng = std.Random.DefaultPrng.init(args.seed + 1000 + @as(u64, epoch) * 100000 + step);
            const gr = gen_rng.random();
            for (0..n_prompts) |pi| {
                try prepareRlaifPromptTokens(&prep, dataset.line(indices[sample_start + pi]), &prompt_buf);
                for (0..G) |gi| {
                    const seq = &seqs[pi * G + gi];
                    seq.* = try allocRLSeq(ga, cfg, args.max_gen_len);
                    try generateSequence(&ctx, model, prompt_buf.items, gr, seq);
                }
                var rsum: f64 = 0;
                for (0..G) |gi| rsum += seqs[pi * G + gi].reward;
                const mean = rsum / @as(f64, @floatFromInt(G));
                var sq: f64 = 0;
                for (0..G) |gi| {
                    const d = @as(f64, seqs[pi * G + gi].reward) - mean;
                    sq += d * d;
                }
                const grp_std = @sqrt(sq / @as(f64, @floatFromInt(G)));
                for (0..G) |gi| {
                    const s = &seqs[pi * G + gi];
                    s.advantage = @floatCast((@as(f64, s.reward) - mean) / (grp_std + 1e-4));
                }
            }

            const beta = args.beta;
            const eps = args.epsilon;
            const eps_high = args.epsilon_high;
            const is_cispo = std.mem.eql(u8, args.loss_type, "cispo");
            const aux_scale: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(n_seq)));
            var policy_loss_sum: f64 = 0;
            var aux_sum: f64 = 0;
            var reward_sum: f64 = 0;
            var adv_sum: f64 = 0;
            var adv_sq: f64 = 0;
            var kl_sum: f64 = 0;
            var len_sum: f64 = 0;
            var token_total: usize = 0;

            for (0..n_seq) |si2| {
                const seq = &seqs[si2];
                const P = seq.prompt_len;
                const C = seq.completion_len;
                if (C == 0) continue;
                const T = P + C;
                reward_sum += seq.reward;
                adv_sum += seq.advantage;
                adv_sq += @as(f64, seq.advantage) * @as(f64, seq.advantage);
                len_sum += @floatFromInt(C);
                token_total += C;

                // 参考模型的 log-probs。
                forwardModel(&ref_model, &cache, pool, seq.tokens[0..T], T);
                for (0..C) |r| {
                    const row = cache.logits[(P - 1 + r) * V ..][0..V];
                    seq.ref_logps[r] = computeSeqRawLogp(row, seq.tokens[P + r]);
                }
                // 策略模型前向。
                forwardModel(model, &cache, pool, seq.tokens[0..T], T);
                const aux_val = cache.aux_loss;
                aux_sum += aux_val;
                // 把不预测 completion token 的 logits 行清零。
                for (0..P - 1) |t| @memset(cache.logits[t * V ..][0..V], 0);
                @memset(cache.logits[(T - 1) * V ..][0..V], 0);

                const seq_token_weight: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(n_seq)) * @as(f32, @floatFromInt(C)));
                var seq_loss_sum: f64 = 0;
                for (0..C) |r| {
                    const row = cache.logits[(P - 1 + r) * V ..][0..V];
                    const target = seq.tokens[P + r];
                    var maxv: f32 = -std.math.inf(f32);
                    for (row) |x| {
                        if (x > maxv) maxv = x;
                    }
                    const raw_target = row[target];
                    var sum_exp: f64 = 0;
                    for (row) |*x| {
                        const e = @exp(x.* - maxv);
                        x.* = e;
                        sum_exp += e;
                    }
                    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
                    const lp: f32 = raw_target - maxv - @as(f32, @floatCast(@log(sum_exp)));
                    const ref_lp = seq.ref_logps[r];
                    const old_lp = seq.old_logps[r];
                    const kl = ref_lp - lp;
                    const exp_kl = @exp(kl);
                    const klterm = exp_kl - kl - 1.0;
                    const ratio = @exp(lp - old_lp);
                    const A = seq.advantage;
                    var per_loss: f32 = 0;
                    var d_dlp: f32 = 0;
                    if (is_cispo) {
                        const cr = @min(ratio, eps_high);
                        per_loss = -(cr * A * lp - beta * klterm);
                        d_dlp = -(cr * A) + beta * (1.0 - exp_kl);
                    } else {
                        const clipped = @min(@max(ratio, 1.0 - eps), 1.0 + eps);
                        const l1 = ratio * A;
                        const l2 = clipped * A;
                        const chosen = @min(l1, l2);
                        per_loss = -(chosen - beta * klterm);
                        var dr: f32 = 0;
                        if (l1 <= l2) {
                            dr = A;
                        } else if (ratio >= 1.0 - eps and ratio <= 1.0 + eps) {
                            dr = A;
                        } else {
                            dr = 0;
                        }
                        d_dlp = -(dr * ratio) + beta * (1.0 - exp_kl);
                    }
                    seq_loss_sum += per_loss;
                    kl_sum += @as(f64, kl);
                    const g = seq_token_weight * d_dlp;
                    const mul = inv_sum * (-g);
                    for (row) |*x| x.* *= mul;
                    row[target] += g;
                }
                policy_loss_sum += seq_loss_sum / @as(f64, @floatFromInt(C));
                backwardModel(model, &cache, pool, seq.tokens[0..T], T, aux_scale);
            }
            const policy_loss_val = policy_loss_sum / @as(f64, @floatFromInt(n_seq));
            const aux_avg = aux_sum / @as(f64, @floatFromInt(n_seq));
            const current_loss = policy_loss_val + aux_avg;

            if (step % args.accumulation_steps == 0 or step == iters) {
                const lr_used = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
                if (args.grad_clip > 0) _ = clipGradNorm(model.grads, args.grad_clip);
                adamwStep(model, lr_used, 0.01);
                @memset(model.grads, 0);
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const logged_lr = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
                const avg_reward = reward_sum / @as(f64, @floatFromInt(n_seq));
                const avg_adv = adv_sum / @as(f64, @floatFromInt(n_seq));
                const adv_std: f64 = if (n_seq > 1) blk: {
                    const var_num = (adv_sq - @as(f64, @floatFromInt(n_seq)) * avg_adv * avg_adv) / @as(f64, @floatFromInt(n_seq - 1));
                    break :blk @sqrt(@max(@as(f64, 0), var_num));
                } else 0;
                const avg_kl = kl_sum / @as(f64, @floatFromInt(@max(token_total, 1)));
                const avg_len = len_sum / @as(f64, @floatFromInt(n_seq));
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), Reward: {d:.4}, KL_ref: {d:.4}, Adv Std: {d:.4}, Adv Mean: {d:.4}, Actor Loss: {d:.4}, Avg Response Len: {d:.2}, Learning Rate: {d:.8}\n", .{
                    epoch + 1, args.epochs, step, iters, avg_reward, avg_kl, adv_std, avg_adv, current_loss, avg_len, logged_lr,
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                try writeModelFile(io, alloc, model_path, model);
                try writeResumeFile(io, alloc, resume_path, model, epoch, step);
                logPrint(io, "Saved {s} and {s}\n", .{ model_path, resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.4 PPO：Critic + PPO 训练循环
// ============================================================================

const Critic = struct {
    model: Model,
    vw: []f32, // [H]
    vb: []f32, // [1]
    gvw: []f32,
    gvb: []f32,
    mvw: []f32,
    mvb: []f32,
    vvw: []f32,
    vvb: []f32,
    normed2: []f32, // [T, H] critic 第二次 norm 输出
    values: []f32, // [T] critic 输出值

    fn init(alloc: Allocator, actor: *const Model, seed: u64) !Critic {
        const H = actor.cfg.hidden;
        const T = actor.cfg.max_seq;
        const m = try Model.cloneForTrain(alloc, actor);
        const vw = try alloc.alloc(f32, H);
        const vb = try alloc.alloc(f32, 1);
        const gvw = try alloc.alloc(f32, H);
        const gvb = try alloc.alloc(f32, 1);
        const mvw = try alloc.alloc(f32, H);
        const mvb = try alloc.alloc(f32, 1);
        const vvw = try alloc.alloc(f32, H);
        const vvb = try alloc.alloc(f32, 1);
        const normed2 = try alloc.alloc(f32, T * H);
        const values = try alloc.alloc(f32, T);
        @memset(gvw, 0);
        @memset(gvb, 0);
        @memset(mvw, 0);
        @memset(mvb, 0);
        @memset(vvw, 0);
        @memset(vvb, 0);
        var prng = std.Random.DefaultPrng.init(seed);
        const rnd = prng.random();
        const bound = 1.0 / @sqrt(@as(f32, @floatFromInt(H)));
        for (vw) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * bound;
        vb[0] = (rnd.float(f32) * 2.0 - 1.0) * bound;
        return .{
            .model = m,
            .vw = vw,
            .vb = vb,
            .gvw = gvw,
            .gvb = gvb,
            .mvw = mvw,
            .mvb = mvb,
            .vvw = vvw,
            .vvb = vvb,
            .normed2 = normed2,
            .values = values,
        };
    }
};

fn criticForward(critic: *Critic, cache: *Cache, pool: *Pool, tokens: []const u32, T: usize) void {
    const cfg = critic.model.cfg;
    const H = cfg.hidden;
    forwardBackbone(&critic.model, cache, pool, tokens, T);
    rmsnormForward(cache.normed, critic.model.param_view.norm, critic.normed2, T, H, cfg.rms_eps);
    for (0..T) |t| {
        const row = critic.normed2[t * H ..][0..H];
        var v: f32 = critic.vb[0];
        for (0..H) |i| v += row[i] * critic.vw[i];
        critic.values[t] = v;
    }
}

fn criticBackward(critic: *Critic, cache: *Cache, pool: *Pool, tokens: []const u32, T: usize, dValues: []const f32) void {
    const cfg = critic.model.cfg;
    const H = cfg.hidden;
    @memset(cache.dH_mid[0 .. T * H], 0);
    var db: f32 = 0;
    for (0..T) |t| {
        const dv = dValues[t];
        if (dv == 0) continue;
        db += dv;
        const n2 = critic.normed2[t * H ..][0..H];
        const dy = cache.dH_mid[t * H ..][0..H];
        for (0..H) |i| {
            critic.gvw[i] += dv * n2[i];
            dy[i] = dv * critic.vw[i];
        }
    }
    critic.gvb[0] += db;
    rmsnormBackward(cache.normed, cache.dH_mid, critic.model.param_view.norm, critic.model.grad_view.norm, cache.dNormed, T, H, cfg.rms_eps);
    backwardBackbone(&critic.model, cache, pool, tokens, T, 0.0);
}

fn zeroCriticGrads(critic: *Critic) void {
    @memset(critic.model.grads, 0);
    @memset(critic.gvw, 0);
    @memset(critic.gvb, 0);
}

fn clipCriticGrads(critic: *Critic, max_norm: f32) f32 {
    var sumsq: f64 = 0;
    for (critic.model.grads) |g| sumsq += @as(f64, g) * @as(f64, g);
    for (critic.gvw) |g| sumsq += @as(f64, g) * @as(f64, g);
    for (critic.gvb) |g| sumsq += @as(f64, g) * @as(f64, g);
    const norm: f32 = @floatCast(@sqrt(sumsq));
    if (max_norm > 0 and norm > max_norm) {
        const coef = max_norm / (norm + 1e-6);
        for (critic.model.grads) |*g| g.* *= coef;
        for (critic.gvw) |*g| g.* *= coef;
        for (critic.gvb) |*g| g.* *= coef;
    }
    return norm;
}

fn adamwStepCritic(critic: *Critic, lr: f32, weight_decay: f32) void {
    critic.model.adam_step += 1;
    const step = critic.model.adam_step;
    adamwUpdate(critic.model.params, critic.model.grads, critic.model.adam_m, critic.model.adam_v, step, lr, weight_decay);
    adamwUpdate(critic.vw, critic.gvw, critic.mvw, critic.vvw, step, lr, weight_decay);
    adamwUpdate(critic.vb, critic.gvb, critic.mvb, critic.vvb, step, lr, weight_decay);
}

const ckpt_magic_ppo_resume = "MMPR";

fn copyOutF32(data: []const u8, off: *usize, dst: []f32) void {
    const nb = dst.len * 4;
    @memcpy(std.mem.sliceAsBytes(dst), data[off.* .. off.* + nb]);
    off.* += nb;
}

fn writePpoResumeFile(io: Io, alloc: Allocator, path: []const u8, actor: *const Model, critic: *const Critic, epoch: usize, step_in_epoch: usize) !void {
    const header = try encodeHeader(alloc, ckpt_magic_ppo_resume, actor.cfg, @intCast(actor.params.len));
    defer alloc.free(header);
    const f = try Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, header);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(actor.params));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(actor.adam_m));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(actor.adam_v));
    var b8: [8]u8 = undefined;
    std.mem.writeInt(u64, &b8, actor.adam_step, .little);
    try f.writeStreamingAll(io, &b8);
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.model.params));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.vw));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.vb));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.model.adam_m));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.model.adam_v));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.mvw));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.mvb));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.vvw));
    try f.writeStreamingAll(io, std.mem.sliceAsBytes(critic.vvb));
    std.mem.writeInt(u64, &b8, critic.model.adam_step, .little);
    try f.writeStreamingAll(io, &b8);
    var b4: [8]u8 = undefined;
    std.mem.writeInt(u32, b4[0..4], @intCast(epoch), .little);
    std.mem.writeInt(u32, b4[4..8], @intCast(step_in_epoch), .little);
    try f.writeStreamingAll(io, &b4);
}

fn loadPpoResumeFile(io: Io, path: []const u8, actor: *Model, critic: *Critic, epoch: *usize, step_in_epoch: *usize) !void {
    var lc = try mapCheckpoint(io, path, ckpt_magic_ppo_resume);
    defer lc.mm.destroy(io);
    if (!cfgCompatibleBase(lc.header.cfg, actor.cfg)) return error.CheckpointConfigMismatch;
    const n = actor.params.len;
    const H = actor.cfg.hidden;
    const data = lc.mm.memory;
    const need = lc.header.data_offset + 4 * (6 * n + 3 * (H + 1)) + 8 * 3;
    if (data.len < need) return error.CheckpointTruncated;
    var off = lc.header.data_offset;
    copyOutF32(data, &off, actor.params);
    copyOutF32(data, &off, actor.adam_m);
    copyOutF32(data, &off, actor.adam_v);
    actor.adam_step = std.mem.readInt(u64, data[off..][0..8], .little);
    off += 8;
    copyOutF32(data, &off, critic.model.params);
    copyOutF32(data, &off, critic.vw);
    copyOutF32(data, &off, critic.vb);
    copyOutF32(data, &off, critic.model.adam_m);
    copyOutF32(data, &off, critic.model.adam_v);
    copyOutF32(data, &off, critic.mvw);
    copyOutF32(data, &off, critic.mvb);
    copyOutF32(data, &off, critic.vvw);
    copyOutF32(data, &off, critic.vvb);
    critic.model.adam_step = std.mem.readInt(u64, data[off..][0..8], .little);
    off += 8;
    epoch.* = std.mem.readInt(u32, data[off..][0..4], .little);
    step_in_epoch.* = std.mem.readInt(u32, data[off + 4 ..][0..4], .little);
}

fn ppoOptimizerStep(model: *Model, critic: *Critic, args: Args, total_updates: usize) void {
    if (args.grad_clip > 0) {
        _ = clipGradNorm(model.grads, args.grad_clip);
        _ = clipCriticGrads(critic, args.grad_clip);
    }
    const actor_lr = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
    const critic_lr = cosineSchedLr(critic.model.adam_step, total_updates, args.critic_learning_rate);
    adamwStep(model, actor_lr, 0.01);
    adamwStepCritic(critic, critic_lr, 0.01);
    @memset(model.grads, 0);
    zeroCriticGrads(critic);
}

/// PPO：Actor 采样 + Critic 估值 + GAE，再对 policy/value 分别做裁剪更新。
fn runPPO(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    _ = init;
    const cfg = model.cfg;
    const V = cfg.vocab;
    const base_path = try ckptBasePath(alloc, args.save_dir, args.save_weight, cfg);
    const model_path = try std.fmt.allocPrint(alloc, "{s}.bin", .{base_path});
    const resume_path = try std.fmt.allocPrint(alloc, "{s}_resume.bin", .{base_path});

    var ref_model = try Model.cloneForRef(alloc, model);
    var critic = try Critic.init(alloc, model, args.seed + 7);

    var start_epoch: usize = 0;
    var resume_step: usize = 0;
    if (args.from_resume) {
        if (pathExists(io, resume_path)) {
            try loadPpoResumeFile(io, resume_path, model, &critic, &start_epoch, &resume_step);
            logPrint(io, "Resumed PPO from {s} (epoch {d}, step {d}, actor_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, model.adam_step });
        } else logPrint(io, "No resume checkpoint at {s}, starting fresh\n", .{resume_path});
    }
    try Io.Dir.cwd().createDirPath(io, args.save_dir);
    const pool = try Pool.init(io, alloc, args.threads);
    defer pool.deinit();
    var dataset = try Dataset.load(io, alloc, args.data_path, args.max_samples);
    defer dataset.mm.destroy(io);
    if (dataset.lines.len == 0) die(io, "dataset is empty: {s}", .{args.data_path});
    var cache = try Cache.init(alloc, cfg);
    var prep = try SamplePrep.init(alloc, tok, args, args.seed);
    const sorter = try alloc.alloc(TokenScore, V);
    var ctx = RLContext{
        .alloc = alloc,
        .io = io,
        .tok = tok,
        .args = args,
        .cfg = cfg,
        .pool = pool,
        .cache = &cache,
        .prep = &prep,
        .sorter = sorter,
    };
    const indices = try alloc.alloc(u32, dataset.lines.len);
    for (indices, 0..) |*v, i| v.* = @intCast(i);
    const iters = (dataset.lines.len + args.batch_size - 1) / args.batch_size;
    const mini_batch = @max(@as(usize, 1), @min(args.mini_batch_size, args.batch_size));
    const mb_factor = @max(@as(usize, 1), (args.batch_size + args.mini_batch_size - 1) / @max(@as(usize, 1), args.mini_batch_size));
    const raw_total = iters * args.epochs * args.ppo_update_iters * mb_factor;
    const total_updates = @max(@as(usize, 1), (raw_total + args.accumulation_steps - 1) / args.accumulation_steps);
    logPrint(io, "Training mode=ppo, epochs={d}, iters/epoch={d}, batch_size={d}, max_gen_len={d}, ppo_update_iters={d}, mini_batch_size={d}\n", .{
        args.epochs, iters, args.batch_size, args.max_gen_len, args.ppo_update_iters, mini_batch,
    });

    var gen_arena = std.heap.ArenaAllocator.init(alloc);
    defer gen_arena.deinit();

    var epoch: usize = start_epoch;
    var first_epoch_skip: usize = resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        var grad_accum_step: usize = 0;
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            _ = gen_arena.reset(.retain_capacity);
            const ga = gen_arena.allocator();
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_prompts = sample_end - sample_start;
            const seqs = try ga.alloc(RLSeq, n_prompts);
            var prompt_buf = std.ArrayList(u32).empty;
            var gen_rng = std.Random.DefaultPrng.init(args.seed + 3000 + @as(u64, epoch) * 100000 + step);
            const gr = gen_rng.random();
            var adv_sum: f64 = 0;
            var adv_sq_sum: f64 = 0;
            var adv_tokens: usize = 0;
            var reward_sum: f64 = 0;
            var len_sum: f64 = 0;

            for (0..n_prompts) |pi| {
                const seq = &seqs[pi];
                try prepareRlaifPromptTokens(&prep, dataset.line(indices[sample_start + pi]), &prompt_buf);
                seq.* = try allocRLSeq(ga, cfg, args.max_gen_len);
                try generateSequence(&ctx, model, prompt_buf.items, gr, seq);
                const P = seq.prompt_len;
                const C = seq.completion_len;
                const T = P + C;
                reward_sum += seq.reward;
                len_sum += @floatFromInt(C);
                if (C == 0) continue;
                criticForward(&critic, &cache, pool, seq.tokens[0..T], T);
                for (0..C) |r| seq.old_values[r] = critic.values[P - 1 + r];
                forwardModel(&ref_model, &cache, pool, seq.tokens[0..T], T);
                for (0..C) |r| {
                    const row = cache.logits[(P - 1 + r) * V ..][0..V];
                    seq.ref_logps[r] = computeSeqRawLogp(row, seq.tokens[P + r]);
                }
                var lastgaelam: f32 = 0;
                var t: usize = C;
                while (t > 0) {
                    t -= 1;
                    const nv = if (t + 1 < C) seq.old_values[t + 1] else 0;
                    const tok_reward: f32 = if (t == C - 1) seq.reward else 0;
                    const delta = tok_reward + args.gamma * nv - seq.old_values[t];
                    lastgaelam = delta + args.gamma * args.lam * lastgaelam;
                    seq.token_adv[t] = lastgaelam;
                    seq.token_ret[t] = lastgaelam + seq.old_values[t];
                    adv_sum += lastgaelam;
                    adv_sq_sum += @as(f64, lastgaelam) * @as(f64, lastgaelam);
                    adv_tokens += 1;
                }
            }
            if (adv_tokens > 0) {
                const adv_mean = adv_sum / @as(f64, @floatFromInt(adv_tokens));
                const adv_var = @max(@as(f64, 0), adv_sq_sum / @as(f64, @floatFromInt(adv_tokens)) - adv_mean * adv_mean);
                const inv_std: f32 = @floatCast(1.0 / @sqrt(adv_var + 1e-8));
                const mean_f: f32 = @floatCast(adv_mean);
                for (0..n_prompts) |pi| {
                    const seq = &seqs[pi];
                    for (0..seq.completion_len) |r| seq.token_adv[r] = (seq.token_adv[r] - mean_f) * inv_std;
                }
            }

            const perm = try ga.alloc(u32, n_prompts);
            var stop_ppo = false;
            var policy_loss_sum: f64 = 0;
            var value_loss_sum: f64 = 0;
            var kl_sum: f64 = 0;
            var kl_ref_sum: f64 = 0;
            var clipfrac_sum: f64 = 0;
            var aux_loss_sum: f64 = 0;
            var log_count: usize = 0;

            var ppo_epoch: usize = 0;
            while (ppo_epoch < args.ppo_update_iters and !stop_ppo) : (ppo_epoch += 1) {
                var mb_prng = std.Random.DefaultPrng.init(args.seed + 7000 + @as(u64, epoch) * 1000000 + @as(u64, step) * 100 + ppo_epoch);
                const mr = mb_prng.random();
                for (perm, 0..) |*p, idx| p.* = @intCast(idx);
                var si2: usize = n_prompts;
                while (si2 > 1) {
                    si2 -= 1;
                    const j = mr.uintLessThan(usize, si2 + 1);
                    const tmp = perm[si2];
                    perm[si2] = perm[j];
                    perm[j] = tmp;
                }
                var pos: usize = 0;
                while (pos < n_prompts) {
                    const mb_n = @min(mini_batch, n_prompts - pos);
                    var mb_tokens: usize = 0;
                    var kl_approx_sum: f64 = 0;
                    for (0..mb_n) |j| {
                        const seq = &seqs[perm[pos + j]];
                        const P = seq.prompt_len;
                        const C = seq.completion_len;
                        if (C == 0) continue;
                        const T = P + C;
                        forwardModel(model, &cache, pool, seq.tokens[0..T], T);
                        for (0..C) |r| {
                            const row = cache.logits[(P - 1 + r) * V ..][0..V];
                            const lp = computeSeqRawLogp(row, seq.tokens[P + r]);
                            const lr_ = lp - seq.old_logps[r];
                            kl_approx_sum += 0.5 * @as(f64, lr_) * @as(f64, lr_);
                            mb_tokens += 1;
                        }
                    }
                    const approx_kl: f64 = if (mb_tokens > 0) kl_approx_sum / @as(f64, @floatFromInt(mb_tokens)) else 0;
                    if (approx_kl > args.early_stop_kl) stop_ppo = true;
                    const zero_grads = stop_ppo;

                    var policy_token_sum: f64 = 0;
                    var value_token_sum: f64 = 0;
                    var kl_ref_token_sum: f64 = 0;
                    var clipfrac_num: f64 = 0;
                    var aux_seq_sum: f64 = 0;
                    const token_weight: f32 = if (mb_tokens > 0 and !zero_grads)
                        1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(mb_tokens)))
                    else
                        0.0;
                    const aux_scale: f32 = if (zero_grads) 0.0 else 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(mb_n)));

                    for (0..mb_n) |j| {
                        const seq = &seqs[perm[pos + j]];
                        const P = seq.prompt_len;
                        const C = seq.completion_len;
                        if (C == 0) continue;
                        const T = P + C;

                        forwardModel(model, &cache, pool, seq.tokens[0..T], T);
                        aux_seq_sum += cache.aux_loss;
                        for (0..P - 1) |t| @memset(cache.logits[t * V ..][0..V], 0);
                        @memset(cache.logits[(T - 1) * V ..][0..V], 0);
                        for (0..C) |r| {
                            const row = cache.logits[(P - 1 + r) * V ..][0..V];
                            const target = seq.tokens[P + r];
                            var maxv: f32 = -std.math.inf(f32);
                            for (row) |x| {
                                if (x > maxv) maxv = x;
                            }
                            const raw_target = row[target];
                            var sum_exp: f64 = 0;
                            for (row) |*x| {
                                const e = @exp(x.* - maxv);
                                x.* = e;
                                sum_exp += e;
                            }
                            const inv_sum: f32 = @floatCast(1.0 / sum_exp);
                            const lp: f32 = raw_target - maxv - @as(f32, @floatCast(@log(sum_exp)));
                            const log_ratio = lp - seq.old_logps[r];
                            const ratio = @exp(log_ratio);
                            const clipped = @min(@max(ratio, 1.0 - args.clip_epsilon), 1.0 + args.clip_epsilon);
                            const A = seq.token_adv[r];
                            const l1 = -A * ratio;
                            const l2 = -A * clipped;
                            const chosen = @max(l1, l2);
                            var d_policy: f32 = 0;
                            if (l1 >= l2) {
                                d_policy = -A * ratio;
                            } else if (ratio >= 1.0 - args.clip_epsilon and ratio <= 1.0 + args.clip_epsilon) {
                                d_policy = -A * ratio;
                            } else {
                                d_policy = 0;
                            }
                            const ref_lp = seq.ref_logps[r];
                            const kl = ref_lp - lp;
                            const exp_kl = @exp(kl);
                            const klterm = exp_kl - kl - 1.0;
                            const d_dlp = d_policy + args.kl_coef * (1.0 - exp_kl);
                            policy_token_sum += @as(f64, chosen) + @as(f64, args.kl_coef) * @as(f64, klterm);
                            kl_ref_token_sum += klterm;
                            if (@abs(ratio - 1.0) > args.clip_epsilon) clipfrac_num += 1;
                            const g = token_weight * d_dlp;
                            const mul = inv_sum * (-g);
                            for (row) |*x| x.* *= mul;
                            row[target] += g;
                        }
                        backwardModel(model, &cache, pool, seq.tokens[0..T], T, aux_scale);

                        criticForward(&critic, &cache, pool, seq.tokens[0..T], T);
                        @memset(cache.dp_buf[0..T], 0);
                        for (0..C) |r| {
                            const v = critic.values[P - 1 + r];
                            const ret = seq.token_ret[r];
                            const old_v = seq.old_values[r];
                            const a_err = v - ret;
                            const lo = old_v - args.cliprange_value;
                            const hi = old_v + args.cliprange_value;
                            const cv = @min(@max(v, lo), hi);
                            const b_err = cv - ret;
                            const a2 = a_err * a_err;
                            const b2 = b_err * b_err;
                            var dv: f32 = 0;
                            if (a2 >= b2) {
                                value_token_sum += 0.5 * @as(f64, a2);
                                dv = a_err;
                            } else {
                                value_token_sum += 0.5 * @as(f64, b2);
                                dv = if (v >= lo and v <= hi) b_err else 0;
                            }
                            cache.dp_buf[P - 1 + r] = args.vf_coef * token_weight * dv;
                        }
                        criticBackward(&critic, &cache, pool, seq.tokens[0..T], T, cache.dp_buf[0..T]);
                    }
                    if (mb_tokens > 0) {
                        policy_loss_sum += policy_token_sum / @as(f64, @floatFromInt(mb_tokens));
                        value_loss_sum += value_token_sum / @as(f64, @floatFromInt(mb_tokens));
                        kl_ref_sum += kl_ref_token_sum / @as(f64, @floatFromInt(mb_tokens));
                        clipfrac_sum += clipfrac_num / @as(f64, @floatFromInt(mb_tokens));
                        kl_sum += approx_kl;
                        aux_loss_sum += aux_seq_sum / @as(f64, @floatFromInt(mb_n));
                        log_count += 1;
                    }
                    grad_accum_step += 1;
                    if (grad_accum_step % args.accumulation_steps == 0) {
                        ppoOptimizerStep(model, &critic, args, total_updates);
                    }
                    pos += mb_n;
                }
            }
            if (grad_accum_step % args.accumulation_steps != 0) {
                ppoOptimizerStep(model, &critic, args, total_updates);
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const cnt = @max(@as(usize, 1), log_count);
                const reward_val = reward_sum / @as(f64, @floatFromInt(n_prompts));
                const avg_len_val = len_sum / @as(f64, @floatFromInt(n_prompts));
                const actor_lr = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
                const critic_lr = cosineSchedLr(critic.model.adam_step, total_updates, args.critic_learning_rate);
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), Reward: {d:.4}, KL_ref: {d:.4}, Approx KL: {d:.4}, ClipFrac: {d:.4}, Critic Loss: {d:.4}, Avg Response Len: {d:.2}, Actor LR: {d:.8}, Critic LR: {d:.8}\n", .{
                    epoch + 1, args.epochs, step, iters, reward_val, kl_ref_sum / @as(f64, @floatFromInt(cnt)), kl_sum / @as(f64, @floatFromInt(cnt)), clipfrac_sum / @as(f64, @floatFromInt(cnt)), value_loss_sum / @as(f64, @floatFromInt(cnt)), avg_len_val, actor_lr, critic_lr,
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                try writeModelFile(io, alloc, model_path, model);
                try writePpoResumeFile(io, alloc, resume_path, model, &critic, epoch, step);
                logPrint(io, "Saved {s} and {s}\n", .{ model_path, resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.5 Agentic RL：工具调用、多轮 rollout 与奖励（对照 trainer/train_agent.py）
// ============================================================================

const AgentMsg = struct {
    role: []const u8,
    content: []const u8,
    reasoning: ?[]const u8 = null,
};

const AgentSample = struct {
    messages: []AgentMsg,
    tools: ?std.json.Value,
    valid_names: []const []const u8,
    gt: []const []const u8,
};

const AgentToolCall = struct {
    name: []const u8,
    args: ?std.json.Value,
};

const AgentRLSeq = struct {
    prompt_ids: []const u32 = &.{},
    response_ids: []const u32 = &.{},
    response_mask: []const f32 = &.{},
    old_logps: []const f32 = &.{},
    turn_outputs: []const []const u8 = &.{},
    final_output: []const u8 = "",
    unfinished: bool = false,
    reward: f32 = 0,
    advantage: f32 = 0,
};

const AGENT_MAX_TURNS = 3;

fn agentAppendJsonString(out: *std.ArrayList(u8), alloc: Allocator, s: []const u8) !void {
    try writeJsonString(out, alloc, s);
}

fn agentAppendJsonFloat(out: *std.ArrayList(u8), alloc: Allocator, v: f64) !void {
    var tmp: [128]u8 = undefined;
    const s = try std.fmt.bufPrint(&tmp, "{d}", .{v});
    try out.appendSlice(alloc, s);
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try out.appendSlice(alloc, ".0");
    }
}

fn agentJsonResultString(result: []const u8) []const u8 {
    if (result.len <= 2048) return result;
    return result[0..2048];
}

// ---- 小型安全数学求值器（trainer_utils.safe_math_eval 的子集）----

const MathError = error{ MathParse, MathEval };
const MathVal = struct { v: f64, is_int: bool };

fn mathPowGuard(base: f64, exp: f64) MathError!f64 {
    if (@abs(exp) > 1e4) return error.MathEval;
    if (@abs(base) > 1.0) {
        const lg = @log(@abs(base)) / @log(@as(f64, 10.0));
        if (@abs(exp) * lg > 100.0) return error.MathEval;
    }
    return std.math.pow(f64, base, exp);
}

const MathParser = struct {
    s: []const u8,
    pos: usize = 0,

    fn skipWs(self: *MathParser) void {
        while (self.pos < self.s.len and switch (self.s[self.pos]) {
            ' ', '\t', '\r', '\n' => true,
            else => false,
        }) self.pos += 1;
    }

    fn starts(self: *MathParser, lit: []const u8) bool {
        if (self.pos + lit.len > self.s.len) return false;
        return std.mem.eql(u8, self.s[self.pos .. self.pos + lit.len], lit);
    }

    fn matchStr(self: *MathParser, lit: []const u8) bool {
        if (!self.starts(lit)) return false;
        self.pos += lit.len;
        return true;
    }

    fn parseNumber(self: *MathParser) MathError!MathVal {
        const start = self.pos;
        var has_digits = false;
        while (self.pos < self.s.len and self.s[self.pos] >= '0' and self.s[self.pos] <= '9') {
            self.pos += 1;
            has_digits = true;
        }
        var is_int = true;
        if (self.pos < self.s.len and self.s[self.pos] == '.') {
            is_int = false;
            self.pos += 1;
            while (self.pos < self.s.len and self.s[self.pos] >= '0' and self.s[self.pos] <= '9') {
                self.pos += 1;
                has_digits = true;
            }
        }
        if (!has_digits) return error.MathParse;
        if (self.pos < self.s.len and (self.s[self.pos] == 'e' or self.s[self.pos] == 'E')) {
            is_int = false;
            const save = self.pos;
            self.pos += 1;
            if (self.pos < self.s.len and (self.s[self.pos] == '+' or self.s[self.pos] == '-')) self.pos += 1;
            var exp_digits = false;
            while (self.pos < self.s.len and self.s[self.pos] >= '0' and self.s[self.pos] <= '9') {
                self.pos += 1;
                exp_digits = true;
            }
            if (!exp_digits) self.pos = save;
        }
        const v = std.fmt.parseFloat(f64, self.s[start..self.pos]) catch return error.MathParse;
        return .{ .v = v, .is_int = is_int };
    }

    fn parseIdent(self: *MathParser) MathError![]const u8 {
        const start = self.pos;
        if (self.pos < self.s.len and ((self.s[self.pos] >= 'a' and self.s[self.pos] <= 'z') or (self.s[self.pos] >= 'A' and self.s[self.pos] <= 'Z') or self.s[self.pos] == '_')) {
            self.pos += 1;
        } else return error.MathParse;
        while (self.pos < self.s.len and ((self.s[self.pos] >= 'a' and self.s[self.pos] <= 'z') or (self.s[self.pos] >= 'A' and self.s[self.pos] <= 'Z') or (self.s[self.pos] >= '0' and self.s[self.pos] <= '9') or self.s[self.pos] == '_')) self.pos += 1;
        return self.s[start..self.pos];
    }

    fn parsePrimary(self: *MathParser) MathError!MathVal {
        self.skipWs();
        if (self.pos >= self.s.len) return error.MathParse;
        if (self.matchStr("(")) {
            const v = try self.parseExpr();
            self.skipWs();
            if (!self.matchStr(")")) return error.MathParse;
            return v;
        }
        const ch = self.s[self.pos];
        if ((ch >= '0' and ch <= '9') or (ch == '.' and self.pos + 1 < self.s.len and self.s[self.pos + 1] >= '0' and self.s[self.pos + 1] <= '9')) {
            return self.parseNumber();
        }
        if ((ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or ch == '_') {
            var name = try self.parseIdent();
            self.skipWs();
            if (std.mem.eql(u8, name, "math") and self.matchStr(".")) {
                name = try self.parseIdent();
                self.skipWs();
            }
            if (self.matchStr("(")) {
                var args_arr: [8]MathVal = undefined;
                var nargs: usize = 0;
                self.skipWs();
                if (!self.matchStr(")")) {
                    while (true) {
                        if (nargs >= args_arr.len) return error.MathEval;
                        args_arr[nargs] = try self.parseExpr();
                        nargs += 1;
                        self.skipWs();
                        if (self.matchStr(",")) continue;
                        if (self.matchStr(")")) break;
                        return error.MathParse;
                    }
                }
                return evalMathFunc(name, args_arr[0..nargs]);
            }
            if (std.mem.eql(u8, name, "pi")) return .{ .v = std.math.pi, .is_int = false };
            if (std.mem.eql(u8, name, "e")) return .{ .v = std.math.e, .is_int = false };
            if (std.mem.eql(u8, name, "tau")) return .{ .v = std.math.pi * 2.0, .is_int = false };
            return error.MathParse;
        }
        return error.MathParse;
    }

    fn parseUnary(self: *MathParser) MathError!MathVal {
        self.skipWs();
        if (self.matchStr("+")) return self.parseUnary();
        if (self.matchStr("-")) {
            const v = try self.parseUnary();
            return .{ .v = -v.v, .is_int = v.is_int };
        }
        return self.parsePower();
    }

    fn parsePower(self: *MathParser) MathError!MathVal {
        var base = try self.parsePrimary();
        self.skipWs();
        if (self.matchStr("**")) {
            const exp = try self.parseUnary();
            const res = try mathPowGuard(base.v, exp.v);
            base = .{ .v = res, .is_int = base.is_int and exp.is_int and exp.v >= 0 };
        }
        return base;
    }

    fn parseTerm(self: *MathParser) MathError!MathVal {
        var v = try self.parseUnary();
        while (true) {
            self.skipWs();
            if (self.pos >= self.s.len) break;
            if (self.starts("**")) break;
            if (self.matchStr("//")) {
                const rhs = try self.parseUnary();
                if (rhs.v == 0) return error.MathEval;
                v = .{ .v = @floor(v.v / rhs.v), .is_int = v.is_int and rhs.is_int };
            } else if (self.matchStr("*")) {
                const rhs = try self.parseUnary();
                v = .{ .v = v.v * rhs.v, .is_int = v.is_int and rhs.is_int };
            } else if (self.matchStr("/")) {
                const rhs = try self.parseUnary();
                if (rhs.v == 0) return error.MathEval;
                v = .{ .v = v.v / rhs.v, .is_int = false };
            } else if (self.matchStr("%")) {
                const rhs = try self.parseUnary();
                if (rhs.v == 0) return error.MathEval;
                v = .{ .v = v.v - @floor(v.v / rhs.v) * rhs.v, .is_int = v.is_int and rhs.is_int };
            } else break;
        }
        return v;
    }

    fn parseExpr(self: *MathParser) MathError!MathVal {
        var v = try self.parseTerm();
        while (true) {
            self.skipWs();
            if (self.matchStr("+")) {
                const rhs = try self.parseTerm();
                v = .{ .v = v.v + rhs.v, .is_int = v.is_int and rhs.is_int };
            } else if (self.matchStr("-")) {
                const rhs = try self.parseTerm();
                v = .{ .v = v.v - rhs.v, .is_int = v.is_int and rhs.is_int };
            } else break;
        }
        return v;
    }
};

fn evalMathFunc(name: []const u8, args: []const MathVal) MathError!MathVal {
    const need = struct {
        fn check(a: []const MathVal, n: usize) MathError!void {
            if (a.len != n) return error.MathEval;
        }
    };
    if (std.mem.eql(u8, name, "pow")) {
        try need.check(args, 2);
        return .{ .v = try mathPowGuard(args[0].v, args[1].v), .is_int = args[0].is_int and args[1].is_int and args[1].v >= 0 };
    }
    if (std.mem.eql(u8, name, "atan2")) {
        try need.check(args, 2);
        return .{ .v = std.math.atan2(args[0].v, args[1].v), .is_int = false };
    }
    if (std.mem.eql(u8, name, "hypot")) {
        try need.check(args, 2);
        return .{ .v = std.math.hypot(args[0].v, args[1].v), .is_int = false };
    }
    if (std.mem.eql(u8, name, "fmod")) {
        try need.check(args, 2);
        const a = args[0].v;
        const b = args[1].v;
        if (b == 0) return error.MathEval;
        return .{ .v = a - @trunc(a / b) * b, .is_int = args[0].is_int and args[1].is_int };
    }
    if (std.mem.eql(u8, name, "gcd")) {
        try need.check(args, 2);
        var a: i64 = @intFromFloat(@trunc(args[0].v));
        var b: i64 = @intFromFloat(@trunc(args[1].v));
        a = if (a < 0) -a else a;
        b = if (b < 0) -b else b;
        while (b != 0) {
            const t = @mod(a, b);
            a = b;
            b = t;
        }
        return .{ .v = @floatFromInt(a), .is_int = true };
    }
    try need.check(args, 1);
    const x = args[0].v;
    if (std.mem.eql(u8, name, "sqrt")) return .{ .v = @sqrt(x), .is_int = false };
    if (std.mem.eql(u8, name, "exp")) return .{ .v = @exp(x), .is_int = false };
    if (std.mem.eql(u8, name, "log")) return .{ .v = @log(x), .is_int = false };
    if (std.mem.eql(u8, name, "log2")) return .{ .v = std.math.log2(x), .is_int = false };
    if (std.mem.eql(u8, name, "log10")) return .{ .v = std.math.log10(x), .is_int = false };
    if (std.mem.eql(u8, name, "sin")) return .{ .v = @sin(x), .is_int = false };
    if (std.mem.eql(u8, name, "cos")) return .{ .v = @cos(x), .is_int = false };
    if (std.mem.eql(u8, name, "tan")) return .{ .v = @tan(x), .is_int = false };
    if (std.mem.eql(u8, name, "asin")) return .{ .v = std.math.asin(x), .is_int = false };
    if (std.mem.eql(u8, name, "acos")) return .{ .v = std.math.acos(x), .is_int = false };
    if (std.mem.eql(u8, name, "atan")) return .{ .v = std.math.atan(x), .is_int = false };
    if (std.mem.eql(u8, name, "sinh")) return .{ .v = std.math.sinh(x), .is_int = false };
    if (std.mem.eql(u8, name, "cosh")) return .{ .v = std.math.cosh(x), .is_int = false };
    if (std.mem.eql(u8, name, "tanh")) return .{ .v = std.math.tanh(x), .is_int = false };
    if (std.mem.eql(u8, name, "floor")) return .{ .v = @floor(x), .is_int = true };
    if (std.mem.eql(u8, name, "ceil")) return .{ .v = @ceil(x), .is_int = true };
    if (std.mem.eql(u8, name, "trunc")) return .{ .v = @trunc(x), .is_int = true };
    if (std.mem.eql(u8, name, "fabs")) return .{ .v = @abs(x), .is_int = args[0].is_int };
    if (std.mem.eql(u8, name, "degrees")) return .{ .v = x * 180.0 / std.math.pi, .is_int = false };
    if (std.mem.eql(u8, name, "radians")) return .{ .v = x * std.math.pi / 180.0, .is_int = false };
    return error.MathEval;
}

fn agentNormalizeMathExpr(alloc: Allocator, expr: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    var i: usize = 0;
    while (i < expr.len) {
        const c = decodeCpAt(expr, i);
        switch (c.cp) {
            '^' => try out.appendSlice(alloc, "**"),
            '×' => try out.append(alloc, '*'),
            '÷' => try out.append(alloc, '/'),
            '−' => try out.append(alloc, '-'),
            '²' => try out.appendSlice(alloc, "**2"),
            '³' => try out.appendSlice(alloc, "**3"),
            '（' => try out.append(alloc, '('),
            '）' => try out.append(alloc, ')'),
            else => {
                if (c.cp < 128) {
                    try out.append(alloc, @intCast(c.cp));
                } else {
                    try out.appendSlice(alloc, expr[i .. i + c.len]);
                }
            },
        }
        i += c.len;
        if (out.items.len > 2048) return error.MathEval;
    }
    if (out.items.len == 0) return error.MathEval;
    return out.toOwnedSlice(alloc);
}

fn agentEvalMathString(alloc: Allocator, expr: []const u8) ![]const u8 {
    const norm = try agentNormalizeMathExpr(alloc, expr);
    var p = MathParser{ .s = norm };
    const val = try p.parseExpr();
    p.skipWs();
    if (p.pos != norm.len) return error.MathParse;
    var out = std.ArrayList(u8).empty;
    if (val.is_int and @abs(val.v) < 9.0e18) {
        const iv: i64 = @intFromFloat(val.v);
        var tmp: [32]u8 = undefined;
        try out.appendSlice(alloc, try std.fmt.bufPrint(&tmp, "{d}", .{iv}));
    } else {
        var tmp: [128]u8 = undefined;
        const s = try std.fmt.bufPrint(&tmp, "{d}", .{val.v});
        try out.appendSlice(alloc, s);
        if (std.mem.indexOfAny(u8, s, ".eE") == null) try out.appendSlice(alloc, ".0");
    }
    return out.toOwnedSlice(alloc);
}

// ---- 工具 JSON / 参数辅助函数 ----

fn agentArgGet(args: ?std.json.Value, key: []const u8) ?std.json.Value {
    const a = args orelse return null;
    if (a != .object) return null;
    return a.object.get(key);
}

fn agentArgTruthy(args: ?std.json.Value, key: []const u8) bool {
    const v = agentArgGet(args, key) orelse return false;
    return jsonTruthy(v);
}

fn agentArgString(args: ?std.json.Value, key: []const u8) ?[]const u8 {
    const v = agentArgGet(args, key) orelse return null;
    if (v == .string) return v.string;
    return null;
}

fn agentArgF64(args: ?std.json.Value, key: []const u8) ?f64 {
    const v = agentArgGet(args, key) orelse return null;
    return switch (v) {
        .float => v.float,
        .integer => @floatFromInt(v.integer),
        .string => std.fmt.parseFloat(f64, v.string) catch null,
        else => null,
    };
}

fn agentIsKnownTool(name: []const u8) bool {
    const names = [_][]const u8{ "calculate_math", "unit_converter", "get_current_weather", "get_current_time", "get_exchange_rate", "translate_text" };
    for (names) |n| if (std.mem.eql(u8, name, n)) return true;
    return false;
}

fn agentNameInList(name: []const u8, list: []const []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, name, x)) return true;
    return false;
}

fn agentCheckArgs(name: []const u8, args: ?std.json.Value) bool {
    if (std.mem.eql(u8, name, "calculate_math")) return agentArgTruthy(args, "expression");
    if (std.mem.eql(u8, name, "unit_converter")) {
        const v = agentArgGet(args, "value") orelse return false;
        if (v == .null) return false;
        return agentArgTruthy(args, "from_unit") and agentArgTruthy(args, "to_unit");
    }
    if (std.mem.eql(u8, name, "get_current_weather")) return agentArgTruthy(args, "location");
    if (std.mem.eql(u8, name, "get_current_time")) return true;
    if (std.mem.eql(u8, name, "get_exchange_rate")) return agentArgTruthy(args, "from_currency") and agentArgTruthy(args, "to_currency");
    if (std.mem.eql(u8, name, "translate_text")) return agentArgTruthy(args, "text") and agentArgTruthy(args, "target_language");
    return false;
}

fn agentWriteError(alloc: Allocator, msg: []const u8) ![]const u8 {
    var out = std.ArrayList(u8).empty;
    try out.appendSlice(alloc, "{\"error\": ");
    try writeJsonString(&out, alloc, msg);
    try out.append(alloc, '}');
    return out.toOwnedSlice(alloc);
}

fn agentWriteErrorFmt(alloc: Allocator, comptime fmt: []const u8, args: anytype) ![]const u8 {
    const msg = try std.fmt.allocPrint(alloc, fmt, args);
    return agentWriteError(alloc, msg);
}

fn agentExecuteTool(alloc: Allocator, name: []const u8, args: ?std.json.Value, valid_names: []const []const u8) ![]const u8 {
    if (!agentIsKnownTool(name)) return agentWriteErrorFmt(alloc, "未知工具: {s}", .{name});
    if (!agentNameInList(name, valid_names)) return agentWriteErrorFmt(alloc, "当前样本未提供工具: {s}", .{name});
    if (!agentCheckArgs(name, args)) return agentWriteErrorFmt(alloc, "工具参数无效: {s}", .{name});

    var out = std.ArrayList(u8).empty;
    if (std.mem.eql(u8, name, "calculate_math")) {
        const expr = agentArgString(args, "expression") orelse "0";
        const result = agentEvalMathString(alloc, expr) catch {
            return agentWriteError(alloc, "工具执行失败: 数学表达式求值失败");
        };
        try out.appendSlice(alloc, "{\"result\": ");
        try agentAppendJsonString(&out, alloc, result);
        try out.append(alloc, '}');
    } else if (std.mem.eql(u8, name, "unit_converter")) {
        const value = agentArgF64(args, "value") orelse 0;
        const from = agentArgString(args, "from_unit") orelse "";
        const to = agentArgString(args, "to_unit") orelse "";
        const table = [_]struct { a: []const u8, b: []const u8, f: f64 }{
            .{ .a = "km", .b = "miles", .f = 0.621371 },
            .{ .a = "miles", .b = "km", .f = 1.60934 },
            .{ .a = "kg", .b = "pounds", .f = 2.20462 },
            .{ .a = "pounds", .b = "kg", .f = 0.453592 },
            .{ .a = "meters", .b = "feet", .f = 3.28084 },
            .{ .a = "feet", .b = "meters", .f = 0.3048 },
            .{ .a = "celsius", .b = "fahrenheit", .f = 1.8 },
            .{ .a = "fahrenheit", .b = "celsius", .f = 0.5556 },
        };
        var factor: f64 = 1.0;
        for (table) |row| {
            if (std.ascii.eqlIgnoreCase(from, row.a) and std.ascii.eqlIgnoreCase(to, row.b)) {
                factor = row.f;
                break;
            }
        }
        const rounded = @round(value * factor * 10000.0) / 10000.0;
        try out.appendSlice(alloc, "{\"result\": ");
        try agentAppendJsonFloat(&out, alloc, rounded);
        try out.append(alloc, '}');
    } else if (std.mem.eql(u8, name, "get_current_weather")) {
        const loc = agentArgString(args, "location") orelse "";
        const weather = [_]struct { city: []const u8, temp: []const u8, cond: []const u8 }{
            .{ .city = "北京", .temp = "28°C", .cond = "晴" },
            .{ .city = "上海", .temp = "15°C", .cond = "多云" },
            .{ .city = "广州", .temp = "32°C", .cond = "闷热" },
            .{ .city = "深圳", .temp = "30°C", .cond = "晴" },
            .{ .city = "杭州", .temp = "22°C", .cond = "阴" },
            .{ .city = "成都", .temp = "18°C", .cond = "小雨" },
            .{ .city = "武汉", .temp = "25°C", .cond = "多云" },
            .{ .city = "南京", .temp = "20°C", .cond = "晴" },
            .{ .city = "西安", .temp = "16°C", .cond = "大风" },
            .{ .city = "重庆", .temp = "26°C", .cond = "阴" },
            .{ .city = "Tokyo", .temp = "12°C", .cond = "晴" },
            .{ .city = "New York", .temp = "8°C", .cond = "多云" },
            .{ .city = "London", .temp = "5°C", .cond = "小雨" },
            .{ .city = "Paris", .temp = "10°C", .cond = "阴" },
            .{ .city = "Sydney", .temp = "25°C", .cond = "晴朗" },
        };
        var temp: []const u8 = "22°C";
        var cond: []const u8 = "晴";
        for (weather) |w| {
            if (std.mem.eql(u8, loc, w.city)) {
                temp = w.temp;
                cond = w.cond;
                break;
            }
        }
        try out.appendSlice(alloc, "{\"city\": ");
        try agentAppendJsonString(&out, alloc, loc);
        try out.appendSlice(alloc, ", \"temperature\": ");
        try agentAppendJsonString(&out, alloc, temp);
        try out.appendSlice(alloc, ", \"humidity\": \"65%\", \"condition\": ");
        try agentAppendJsonString(&out, alloc, cond);
        try out.append(alloc, '}');
    } else if (std.mem.eql(u8, name, "get_current_time")) {
        const tz = agentArgString(args, "timezone") orelse "Asia/Shanghai";
        const table = [_]struct { tz: []const u8, dt: []const u8 }{
            .{ .tz = "Asia/Shanghai", .dt = "2025-03-07 14:30:00" },
            .{ .tz = "America/New_York", .dt = "2025-03-07 01:30:00" },
            .{ .tz = "Europe/London", .dt = "2025-03-07 06:30:00" },
            .{ .tz = "Asia/Tokyo", .dt = "2025-03-07 15:30:00" },
            .{ .tz = "Europe/Paris", .dt = "2025-03-07 07:30:00" },
            .{ .tz = "Australia/Sydney", .dt = "2025-03-07 17:30:00" },
        };
        var dt: []const u8 = "2025-03-07 14:30:00";
        for (table) |row| {
            if (std.mem.eql(u8, tz, row.tz)) {
                dt = row.dt;
                break;
            }
        }
        try out.appendSlice(alloc, "{\"datetime\": ");
        try agentAppendJsonString(&out, alloc, dt);
        try out.appendSlice(alloc, ", \"timezone\": ");
        try agentAppendJsonString(&out, alloc, tz);
        try out.append(alloc, '}');
    } else if (std.mem.eql(u8, name, "get_exchange_rate")) {
        const from = agentArgString(args, "from_currency") orelse "";
        const to = agentArgString(args, "to_currency") orelse "";
        const table = [_]struct { a: []const u8, b: []const u8, rate: f64 }{
            .{ .a = "USD", .b = "CNY", .rate = 7.21 },
            .{ .a = "EUR", .b = "CNY", .rate = 7.85 },
            .{ .a = "GBP", .b = "CNY", .rate = 9.12 },
            .{ .a = "JPY", .b = "CNY", .rate = 0.048 },
            .{ .a = "USD", .b = "EUR", .rate = 0.92 },
            .{ .a = "USD", .b = "GBP", .rate = 0.79 },
            .{ .a = "CNY", .b = "JPY", .rate = 20.83 },
            .{ .a = "AUD", .b = "CNY", .rate = 4.72 },
        };
        var rate: f64 = 1.0;
        for (table) |row| {
            if (std.mem.eql(u8, from, row.a) and std.mem.eql(u8, to, row.b)) {
                rate = row.rate;
                break;
            }
        }
        try out.appendSlice(alloc, "{\"from\": ");
        try agentAppendJsonString(&out, alloc, from);
        try out.appendSlice(alloc, ", \"to\": ");
        try agentAppendJsonString(&out, alloc, to);
        try out.appendSlice(alloc, ", \"rate\": ");
        try agentAppendJsonFloat(&out, alloc, rate);
        try out.append(alloc, '}');
    } else if (std.mem.eql(u8, name, "translate_text")) {
        const text = agentArgString(args, "text") orelse "";
        const target = agentArgString(args, "target_language") orelse "";
        const table = [_]struct { src: []const u8, lang: []const u8, dst: []const u8 }{
            .{ .src = "你好世界", .lang = "english", .dst = "Hello World" },
            .{ .src = "Good morning", .lang = "chinese", .dst = "早上好" },
            .{ .src = "今天天气真好", .lang = "english", .dst = "The weather is nice today" },
            .{ .src = "I love programming", .lang = "chinese", .dst = "我喜欢编程" },
            .{ .src = "机器学习很有趣", .lang = "english", .dst = "Machine learning is interesting" },
            .{ .src = "Happy birthday", .lang = "chinese", .dst = "生日快乐" },
        };
        var translated: []const u8 = text;
        for (table) |row| {
            if (std.mem.eql(u8, text, row.src) and std.mem.eql(u8, target, row.lang)) {
                translated = row.dst;
                break;
            }
        }
        try out.appendSlice(alloc, "{\"translated_text\": ");
        try agentAppendJsonString(&out, alloc, translated);
        try out.append(alloc, '}');
    }
    return agentJsonResultString(try out.toOwnedSlice(alloc));
}

fn agentParseToolCalls(alloc: Allocator, text: []const u8) ![]AgentToolCall {
    var out = std.ArrayList(AgentToolCall).empty;
    const open_tag = "<tool_call>";
    const close_tag = "</tool_call>";
    var pos: usize = 0;
    while (std.mem.indexOf(u8, text[pos..], open_tag)) |rel| {
        const start = pos + rel + open_tag.len;
        const end_rel = std.mem.indexOf(u8, text[start..], close_tag) orelse break;
        const end = start + end_rel;
        const inner = std.mem.trim(u8, text[start..end], " \t\r\n");
        pos = end + close_tag.len;
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, alloc, inner, .{}) catch continue;
        if (parsed != .object) continue;
        const obj = parsed.object;
        var name: []const u8 = "";
        if (obj.get("name")) |nv| {
            switch (nv) {
                .string => name = nv.string,
                .integer => name = try std.fmt.allocPrint(alloc, "{d}", .{nv.integer}),
                else => {},
            }
        }
        var args_val: ?std.json.Value = null;
        if (obj.get("arguments")) |av| {
            switch (av) {
                .string => |s| {
                    const arg_parsed: ?std.json.Value = std.json.parseFromSliceLeaky(std.json.Value, alloc, std.mem.trim(u8, s, " \t\r\n"), .{}) catch null;
                    if (arg_parsed) |pv| {
                        if (pv == .object) args_val = pv;
                    }
                },
                .object => args_val = av,
                else => {},
            }
        }
        try out.append(alloc, .{ .name = name, .args = args_val });
    }
    return out.toOwnedSlice(alloc);
}

fn agentParseSample(ga: Allocator, line: []const u8) !AgentSample {
    const root = try std.json.parseFromSliceLeaky(std.json.Value, ga, line, .{});
    if (root != .object) return error.InvalidData;
    const convs_v = root.object.get("conversations") orelse return error.InvalidData;
    if (convs_v != .array or convs_v.array.items.len == 0) return error.InvalidData;
    const items = convs_v.array.items;
    const n = items.len - 1;
    var msgs = try ga.alloc(AgentMsg, n);
    var tools: ?std.json.Value = null;
    for (0..n) |i| {
        if (items[i] != .object) {
            msgs[i] = .{ .role = "", .content = "" };
            continue;
        }
        const obj = items[i].object;
        const role = if (obj.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
        const content = if (obj.get("content")) |cv| (if (cv == .string) cv.string else "") else "";
        var reasoning: ?[]const u8 = null;
        if (obj.get("reasoning_content")) |rv| {
            if (rv == .string) reasoning = rv.string;
        }
        if (std.mem.eql(u8, role, "system")) {
            if (obj.get("tools")) |tv| {
                if (jsonTruthy(tv)) {
                    if (tv == .string) {
                        const parsed_tools: ?std.json.Value = std.json.parseFromSliceLeaky(std.json.Value, ga, tv.string, .{}) catch null;
                        if (parsed_tools) |pv| tools = pv;
                    } else {
                        tools = tv;
                    }
                }
            }
        }
        msgs[i] = .{ .role = role, .content = content, .reasoning = reasoning };
    }
    var valid_names = std.ArrayList([]const u8).empty;
    if (tools) |tv| {
        if (tv == .array) {
            for (tv.array.items) |tool| {
                if (tool != .object) continue;
                const fn_v = tool.object.get("function") orelse continue;
                if (fn_v != .object) continue;
                if (fn_v.object.get("name")) |nv| {
                    if (nv == .string) try valid_names.append(ga, nv.string);
                }
            }
        }
    }
    var gt = std.ArrayList([]const u8).empty;
    if (root.object.get("gt")) |gv| {
        if (gv == .array) {
            for (gv.array.items) |g| {
                switch (g) {
                    .string => |s| try gt.append(ga, s),
                    .integer => |iv| try gt.append(ga, try std.fmt.allocPrint(ga, "{d}", .{iv})),
                    .float => |fv| {
                        var tmp: [64]u8 = undefined;
                        try gt.append(ga, try ga.dupe(u8, try std.fmt.bufPrint(&tmp, "{d}", .{fv})));
                    },
                    else => {},
                }
            }
        }
    }
    return .{
        .messages = msgs,
        .tools = tools,
        .valid_names = try valid_names.toOwnedSlice(ga),
        .gt = try gt.toOwnedSlice(ga),
    };
}

fn buildAgentPrompt(
    alloc: Allocator,
    messages: []const AgentMsg,
    tools: ?std.json.Value,
    add_generation_prompt: bool,
    open_thinking: bool,
    prompt: *std.ArrayList(u8),
) !void {
    prompt.clearRetainingCapacity();
    if (messages.len == 0) return error.InvalidData;
    if (tools != null) {
        try prompt.appendSlice(alloc, "<|im_start|>system\n");
        if (std.mem.eql(u8, messages[0].role, "system")) {
            try prompt.appendSlice(alloc, messages[0].content);
            try prompt.appendSlice(alloc, "\n\n");
        }
        try prompt.appendSlice(alloc, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        switch (tools.?) {
            .array => |arr| {
                for (arr.items) |tool| {
                    try prompt.append(alloc, '\n');
                    try writeJsonPy(prompt, alloc, tool);
                }
            },
            else => {
                try prompt.append(alloc, '\n');
                try writeJsonPy(prompt, alloc, tools.?);
            },
        }
        try prompt.appendSlice(alloc, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    } else if (std.mem.eql(u8, messages[0].role, "system")) {
        try prompt.appendSlice(alloc, "<|im_start|>system\n");
        try prompt.appendSlice(alloc, messages[0].content);
        try prompt.appendSlice(alloc, "<|im_end|>\n");
    }

    for (messages, 0..) |m, i| {
        if (std.mem.eql(u8, m.role, "user") or (std.mem.eql(u8, m.role, "system") and i != 0)) {
            try prompt.appendSlice(alloc, "<|im_start|>");
            try prompt.appendSlice(alloc, m.role);
            try prompt.append(alloc, '\n');
            try prompt.appendSlice(alloc, m.content);
            try prompt.appendSlice(alloc, "<|im_end|>\n");
        } else if (std.mem.eql(u8, m.role, "assistant")) {
            var reasoning: []const u8 = "";
            var content_eff: []const u8 = m.content;
            if (m.reasoning) |r| {
                reasoning = r;
            } else if (std.mem.indexOf(u8, content_eff, "</think>")) |idx| {
                var before = std.mem.trimEnd(u8, content_eff[0..idx], "\n");
                if (std.mem.lastIndexOf(u8, before, "<think>")) |ti| {
                    before = before[ti + "<think>".len ..];
                }
                reasoning = std.mem.trimStart(u8, before, "\n");
                if (std.mem.lastIndexOf(u8, content_eff, "</think>")) |last_close| {
                    content_eff = std.mem.trimStart(u8, content_eff[last_close + "</think>".len ..], "\n");
                }
            }
            try prompt.appendSlice(alloc, "<|im_start|>assistant\n<think>\n");
            try prompt.appendSlice(alloc, std.mem.trim(u8, reasoning, "\n"));
            try prompt.appendSlice(alloc, "\n</think>\n\n");
            try prompt.appendSlice(alloc, std.mem.trimStart(u8, content_eff, "\n"));
            try prompt.appendSlice(alloc, "<|im_end|>\n");
        } else if (std.mem.eql(u8, m.role, "tool")) {
            const prev_is_tool = i > 0 and std.mem.eql(u8, messages[i - 1].role, "tool");
            const next_is_tool = i + 1 < messages.len and std.mem.eql(u8, messages[i + 1].role, "tool");
            if (!prev_is_tool) try prompt.appendSlice(alloc, "<|im_start|>user");
            try prompt.appendSlice(alloc, "\n<tool_response>\n");
            try prompt.appendSlice(alloc, m.content);
            try prompt.appendSlice(alloc, "\n</tool_response>");
            if (!next_is_tool) try prompt.appendSlice(alloc, "<|im_end|>\n");
        }
    }
    if (add_generation_prompt) {
        try prompt.appendSlice(alloc, "<|im_start|>assistant\n");
        if (open_thinking) {
            try prompt.appendSlice(alloc, "<think>\n");
        } else {
            try prompt.appendSlice(alloc, "<think>\n\n</think>\n\n");
        }
    }
}

fn agentStripThink(turn: []const u8) []const u8 {
    if (std.mem.indexOf(u8, turn, "</think>")) |idx| {
        return stripUtf8(turn[idx + "</think>".len ..]);
    }
    return stripUtf8(turn);
}

fn agentCountSub(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOf(u8, haystack[pos..], needle)) |rel| {
        count += 1;
        pos += rel + needle.len;
    }
    return count;
}

fn agentIsAsciiAlnum(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

fn agentExtractNumbers(alloc: Allocator, text: []const u8) ![]f64 {
    var tmp = std.ArrayList(u8).empty;
    try tmp.ensureTotalCapacity(alloc, text.len);
    for (text) |c| {
        if (c != ',') tmp.appendAssumeCapacity(c);
    }
    const t = tmp.items;
    var nums = std.ArrayList(f64).empty;
    var i: usize = 0;
    while (i < t.len) {
        const prev_ok = i == 0 or !(agentIsAsciiAlnum(t[i - 1]) or t[i - 1] == '_' or t[i - 1] == '.');
        if (prev_ok) {
            var j = i;
            if (j < t.len and (t[j] == '-' or t[j] == '+')) j += 1;
            const digit_start = j;
            while (j < t.len and t[j] >= '0' and t[j] <= '9') j += 1;
            if (j > digit_start) {
                var end = j;
                if (end + 1 < t.len and t[end] == '.' and t[end + 1] >= '0' and t[end + 1] <= '9') {
                    end += 1;
                    while (end < t.len and t[end] >= '0' and t[end] <= '9') end += 1;
                }
                var ok = true;
                if (end < t.len) {
                    const c = t[end];
                    if (agentIsAsciiAlnum(c) or c == '_') ok = false;
                    if (c == '.' and end + 1 < t.len and t[end + 1] >= '0' and t[end + 1] <= '9') ok = false;
                }
                if (ok) {
                    const n = std.fmt.parseFloat(f64, t[i..end]) catch 0.0;
                    try nums.append(alloc, n);
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }
    return nums.toOwnedSlice(alloc);
}

fn agentNumericFullMatch(s: []const u8) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    if (s[i] == '+' or s[i] == '-') i += 1;
    var digits_before: usize = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') {
        i += 1;
        digits_before += 1;
    }
    var digits_after: usize = 0;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') {
            i += 1;
            digits_after += 1;
        }
    }
    if (digits_before == 0 and digits_after == 0) return false;
    return i == s.len;
}

fn agentContainsIgnoreCaseAscii(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        var ok = true;
        for (0..needle.len) |j| {
            const a = std.ascii.toLower(haystack[i + j]);
            const b = std.ascii.toLower(needle[j]);
            if (a != b) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

fn agentValidateGt(alloc: Allocator, text: []const u8, gt: []const []const u8) !usize {
    const nums = try agentExtractNumbers(alloc, text);
    var matched: usize = 0;
    var matched_vals = std.ArrayList([]const u8).empty;
    for (gt) |g| {
        const s = stripUtf8(g);
        if (s.len == 0) continue;
        var clean = std.ArrayList(u8).empty;
        for (s) |c| if (c != ',') try clean.append(alloc, c);
        var hit = false;
        if (agentNumericFullMatch(clean.items)) {
            const gv = std.fmt.parseFloat(f64, clean.items) catch 0.0;
            for (nums) |n| {
                if (@abs(gv - n) < 1e-6) {
                    hit = true;
                    break;
                }
            }
        } else {
            hit = agentContainsIgnoreCaseAscii(text, s);
        }
        if (hit) {
            var dup = false;
            for (matched_vals.items) |mv| {
                if (std.mem.eql(u8, mv, s)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                try matched_vals.append(alloc, s);
                matched += 1;
            }
        }
    }
    return matched;
}

fn agentComputeReward(
    ctx: *RLContext,
    tools: ?std.json.Value,
    valid_names: []const []const u8,
    gt: []const []const u8,
    turn_outputs: []const []const u8,
    response: []const u8,
    unfinished: bool,
    temp: Allocator,
) !f32 {
    _ = tools;
    var reward: f32 = 0;
    var turn_answers = try temp.alloc([]const u8, turn_outputs.len);
    for (turn_outputs, 0..) |turn, i| {
        turn_answers[i] = agentStripThink(turn);
    }
    const answer = if (turn_answers.len > 0) turn_answers[turn_answers.len - 1] else stripUtf8(response);

    var all_calls = std.ArrayList(AgentToolCall).empty;
    for (turn_answers) |ta| {
        const calls = try agentParseToolCalls(temp, ta);
        try all_calls.appendSlice(temp, calls);
    }

    var unmatched: usize = 0;
    for (turn_answers) |ta| {
        const opens = agentCountSub(ta, "<tool_call>");
        const closes = agentCountSub(ta, "</tool_call>");
        unmatched += if (opens > closes) opens - closes else closes - opens;
    }
    reward -= 0.5 * @as(f32, @floatFromInt(unmatched));

    if (all_calls.items.len == 0) {
        const stripped = stripUtf8(response);
        const len: f32 = @floatFromInt(utf8Len(stripped));
        reward += if (len >= 5 and len <= 800) 0.5 else -0.5;
        var ans: []const u8 = answer;
        if (std.mem.indexOf(u8, response, "</think>")) |idx| {
            const think = stripUtf8(response[0..idx]);
            const tl: f32 = @floatFromInt(utf8Len(think));
            reward += if (tl >= 20 and tl <= 300) 1.0 else -0.5;
            const cnt = agentCountSub(response, "</think>");
            reward += if (cnt == 1) 0.25 else -0.25;
            ans = stripUtf8(response[idx + "</think>".len ..]);
        }
        reward -= computeRepPenalty(ctx, ans);
        reward = @max(@min(reward, 3.0), -3.0);
    } else {
        var valid_call_count: usize = 0;
        for (all_calls.items) |call| {
            if (agentNameInList(call.name, valid_names) and agentCheckArgs(call.name, call.args)) valid_call_count += 1;
        }
        const valid_gap = if (valid_call_count > gt.len) valid_call_count - gt.len else gt.len - valid_call_count;
        const extra_calls = if (all_calls.items.len > valid_call_count) all_calls.items.len - valid_call_count else 0;
        const tool_gap = valid_gap + extra_calls;
        reward += if (tool_gap == 0) 0.5 else -0.5 * @as(f32, @floatFromInt(tool_gap));

        var final_text: []const u8 = "";
        if (!unfinished) {
            if (std.mem.lastIndexOf(u8, answer, "</tool_call>")) |idx| {
                final_text = answer[idx + "</tool_call>".len ..];
            } else {
                final_text = answer;
            }
        }
        if (gt.len > 0) {
            const verified = try agentValidateGt(temp, final_text, gt);
            reward += 2.5 * @as(f32, @floatFromInt(verified)) / @as(f32, @floatFromInt(gt.len));
        }
        if (unfinished) reward -= 0.5;
        reward -= computeRepPenalty(ctx, if (final_text.len > 0) final_text else answer);
        reward = @max(@min(reward, 3.0), -3.0);
    }
    return reward;
}

fn generateAgentTokens(
    ctx: *RLContext,
    model: *Model,
    scratch: []u32,
    input_len: usize,
    max_new: usize,
    rng: std.Random,
    ga: Allocator,
    out_mask: *std.ArrayList(f32),
    out_logps: *std.ArrayList(f32),
) !void {
    const V = ctx.cfg.vocab;
    const limit = @min(max_new, if (scratch.len > input_len) scratch.len - input_len else 0);
    var c: usize = 0;
    while (c < limit) : (c += 1) {
        const T = input_len + c;
        forwardModel(model, ctx.cache, ctx.pool, scratch[0..T], T);
        const row = ctx.cache.logits[(T - 1) * V ..][0..V];
        var raw_lp: f32 = 0;
        const tok_id = sampleToken(row, ctx.sorter, ctx.args.temperature, ctx.args.top_k, ctx.args.top_p, rng, &raw_lp);
        scratch[T] = tok_id;
        try out_mask.append(ga, if (tok_id == ctx.tok.eos_id) 0.0 else 1.0);
        try out_logps.append(ga, raw_lp);
        if (tok_id == ctx.tok.eos_id) break;
    }
}

fn rolloutAgentSingle(
    ctx: *RLContext,
    model: *Model,
    sample: *const AgentSample,
    rng: std.Random,
    open_thinking: bool,
    ga: Allocator,
    scratch: []u32,
    seq: *AgentRLSeq,
) !void {
    const tok = ctx.tok;
    const cfg = ctx.cfg;
    var messages = std.ArrayList(AgentMsg).empty;
    try messages.ensureTotalCapacity(ga, sample.messages.len + 8);
    for (sample.messages) |m| try messages.append(ga, m);

    var response_ids = std.ArrayList(u32).empty;
    var response_mask = std.ArrayList(f32).empty;
    var old_logps = std.ArrayList(f32).empty;
    var turn_outputs = std.ArrayList([]const u8).empty;

    var prompt_ids: []const u32 = &.{};
    var have_prompt = false;
    var unfinished = false;

    var turn: usize = 0;
    while (turn < AGENT_MAX_TURNS) : (turn += 1) {
        if (!have_prompt) {
            ctx.prep.prompt_buf.clearRetainingCapacity();
            try buildAgentPrompt(ctx.alloc, messages.items, sample.tools, true, open_thinking, &ctx.prep.prompt_buf);
            ctx.prep.tok_buf.clearRetainingCapacity();
            const plimit = ctx.prep.prompt_buf.items.len + 64;
            try tok.encodeInto(ctx.prep.prompt_buf.items, &ctx.prep.tok_buf, plimit);
            const total_p = ctx.prep.tok_buf.items.len;
            const max_p = if (cfg.max_seq > 1) cfg.max_seq - 1 else 1;
            const start_p = if (total_p > max_p) total_p - max_p else 0;
            prompt_ids = try ga.dupe(u32, ctx.prep.tok_buf.items[start_p..total_p]);
            have_prompt = true;
            if (prompt_ids.len == 0) break;
        }
        const input_len = prompt_ids.len + response_ids.items.len;
        if (input_len + 1 > scratch.len) break;
        @memcpy(scratch[0..prompt_ids.len], prompt_ids);
        if (response_ids.items.len > 0) @memcpy(scratch[prompt_ids.len .. prompt_ids.len + response_ids.items.len], response_ids.items);
        const max_new = @min(ctx.args.max_gen_len, scratch.len - input_len);
        if (max_new == 0) break;

        var new_ids = std.ArrayList(u32).empty;
        var new_mask = std.ArrayList(f32).empty;
        var new_logps = std.ArrayList(f32).empty;
        try new_ids.ensureTotalCapacity(ga, max_new);
        try generateAgentTokens(ctx, model, scratch, input_len, max_new, rng, ga, &new_mask, &new_logps);
        // 从 scratch 中回收生成的 token id。
        var c: usize = 0;
        while (c < new_mask.items.len) : (c += 1) {
            try new_ids.append(ga, scratch[input_len + c]);
        }
        if (new_ids.items.len == 0) break;
        try response_ids.appendSlice(ga, new_ids.items);
        try response_mask.appendSlice(ga, new_mask.items);
        try old_logps.appendSlice(ga, new_logps.items);

        ctx.decode_buf.clearRetainingCapacity();
        try tok.decodeInto(new_ids.items, &ctx.decode_buf, true);
        const new_text = try ga.dupe(u8, ctx.decode_buf.items);
        try turn_outputs.append(ga, new_text);

        const calls = try agentParseToolCalls(ga, new_text);
        if (calls.len == 0) break;

        unfinished = turn == AGENT_MAX_TURNS - 1;
        try messages.append(ga, .{ .role = "assistant", .content = new_text, .reasoning = null });
        const asst_idx = messages.items.len - 1;
        for (calls) |call| {
            const result = try agentExecuteTool(ga, call.name, call.args, sample.valid_names);
            try messages.append(ga, .{ .role = "tool", .content = result });
        }
        const marker = try std.fmt.allocPrint(ga, "<|agent_observation_{d}_{d}|>", .{ turn, response_ids.items.len });
        messages.items[asst_idx].content = try std.fmt.allocPrint(ga, "{s}{s}", .{ new_text, marker });
        ctx.prep.prompt_buf.clearRetainingCapacity();
        try buildAgentPrompt(ctx.alloc, messages.items, sample.tools, !unfinished, open_thinking, &ctx.prep.prompt_buf);
        messages.items[asst_idx].content = new_text;
        const mpos = std.mem.indexOf(u8, ctx.prep.prompt_buf.items, marker) orelse return error.AgentMarkerMissing;
        const obs_text = ctx.prep.prompt_buf.items[mpos + marker.len ..];
        ctx.prep.tok_buf.clearRetainingCapacity();
        const obs_limit = if (scratch.len > response_ids.items.len) scratch.len - response_ids.items.len else 0;
        if (obs_limit > 0) try tok.encodeInto(obs_text, &ctx.prep.tok_buf, obs_limit);
        var obs_ids = ctx.prep.tok_buf.items;
        if (obs_ids.len > 0 and new_ids.items[new_ids.items.len - 1] == tok.eos_id and obs_ids[0] == tok.eos_id) {
            obs_ids = obs_ids[1..];
        }
        for (obs_ids) |tid| {
            try response_ids.append(ga, tid);
            try response_mask.append(ga, 0.0);
            try old_logps.append(ga, 0.0);
        }
    }

    const final_output: []const u8 = if (turn_outputs.items.len > 0) turn_outputs.items[turn_outputs.items.len - 1] else "";
    seq.* = .{
        .prompt_ids = prompt_ids,
        .response_ids = try response_ids.toOwnedSlice(ga),
        .response_mask = try response_mask.toOwnedSlice(ga),
        .old_logps = try old_logps.toOwnedSlice(ga),
        .turn_outputs = try turn_outputs.toOwnedSlice(ga),
        .final_output = final_output,
        .unfinished = unfinished,
    };
}

fn agentSeqStartLen(seq: *const AgentRLSeq, max_total_len: usize) struct { start: usize, len: usize } {
    const total = seq.prompt_ids.len + seq.response_ids.len;
    const start = if (total > max_total_len) total - max_total_len else 0;
    return .{ .start = start, .len = total - start };
}

fn agentSeqTokenAt(seq: *const AgentRLSeq, orig_idx: usize) u32 {
    const P = seq.prompt_ids.len;
    if (orig_idx < P) return seq.prompt_ids[orig_idx];
    return seq.response_ids[orig_idx - P];
}

fn agentSeqMaskAt(seq: *const AgentRLSeq, orig_target_idx: usize) f32 {
    const P = seq.prompt_ids.len;
    if (orig_target_idx < P) return 0.0;
    const r = orig_target_idx - P;
    if (r >= seq.response_mask.len) return 0.0;
    return seq.response_mask[r];
}

fn agentSeqOldLogpAt(seq: *const AgentRLSeq, orig_target_idx: usize) f32 {
    const P = seq.prompt_ids.len;
    if (orig_target_idx < P) return 0.0;
    const r = orig_target_idx - P;
    if (r >= seq.old_logps.len) return 0.0;
    return seq.old_logps[r];
}

fn agentSeqFill(seq: *const AgentRLSeq, start: usize, len: usize, out: []u32) void {
    for (0..len) |i| {
        out[i] = agentSeqTokenAt(seq, start + i);
    }
}

fn agentSeqCutoff(seq: *const AgentRLSeq, start: usize, len: usize, eos_id: u32) isize {
    if (len < 2) return -1;
    const P = seq.prompt_ids.len;
    _ = P;
    for (0..len - 1) |p| {
        const orig_target = start + p + 1;
        if (agentSeqTokenAt(seq, orig_target) == eos_id and agentSeqMaskAt(seq, orig_target) > 0.5) {
            return @intCast(p);
        }
    }
    return -1;
}

/// Agent RL：多轮 tool use rollout（调用模拟工具、拼回 observation）后
/// 按组内奖励做 GRPO/CISPO 更新。
fn runAgent(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    _ = init;
    const cfg = model.cfg;
    const V = cfg.vocab;
    const base_path = try ckptBasePath(alloc, args.save_dir, args.save_weight, cfg);
    const model_path = try std.fmt.allocPrint(alloc, "{s}.bin", .{base_path});
    const resume_path = try std.fmt.allocPrint(alloc, "{s}_resume.bin", .{base_path});

    var ref_model = try Model.cloneForRef(alloc, model);
    var start_epoch: usize = 0;
    var resume_step: usize = 0;
    if (args.from_resume) {
        if (pathExists(io, resume_path)) {
            try loadResumeFile(io, resume_path, model, &start_epoch, &resume_step);
            logPrint(io, "Resumed from {s} (epoch {d}, step {d}, optimizer_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, model.adam_step });
        } else logPrint(io, "No resume checkpoint at {s}, starting fresh\n", .{resume_path});
    }
    try Io.Dir.cwd().createDirPath(io, args.save_dir);
    const pool = try Pool.init(io, alloc, args.threads);
    defer pool.deinit();
    var dataset = try Dataset.load(io, alloc, args.data_path, args.max_samples);
    defer dataset.mm.destroy(io);
    if (dataset.lines.len == 0) die(io, "dataset is empty: {s}", .{args.data_path});
    var cache = try Cache.init(alloc, cfg);
    var prep = try SamplePrep.init(alloc, tok, args, args.seed);
    const sorter = try alloc.alloc(TokenScore, V);
    var ctx = RLContext{
        .alloc = alloc,
        .io = io,
        .tok = tok,
        .args = args,
        .cfg = cfg,
        .pool = pool,
        .cache = &cache,
        .prep = &prep,
        .sorter = sorter,
    };
    const scratch_tokens = try alloc.alloc(u32, cfg.max_seq);
    const ref_logp_buf = try alloc.alloc(f32, cfg.max_seq);
    const indices = try alloc.alloc(u32, dataset.lines.len);
    for (indices, 0..) |*v, i| v.* = @intCast(i);
    const iters = (dataset.lines.len + args.batch_size - 1) / args.batch_size;
    const updates_per_epoch = (iters + args.accumulation_steps - 1) / args.accumulation_steps;
    const total_updates = @max(@as(usize, 1), updates_per_epoch * args.epochs);
    logPrint(io, "Training mode=agent, epochs={d}, iters/epoch={d}, batch_size={d}, num_generations={d}, max_gen_len={d}, max_total_len={d}, loss_type={s}\n", .{
        args.epochs, iters, args.batch_size, args.num_generations, args.max_gen_len, args.max_total_len, args.loss_type,
    });

    var gen_arena = std.heap.ArenaAllocator.init(alloc);
    defer gen_arena.deinit();
    var reward_arena = std.heap.ArenaAllocator.init(alloc);
    defer reward_arena.deinit();

    var epoch: usize = start_epoch;
    var first_epoch_skip: usize = resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            _ = gen_arena.reset(.retain_capacity);
            const ga = gen_arena.allocator();
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_prompts = sample_end - sample_start;
            const G = args.num_generations;
            const n_seq = n_prompts * G;
            const samples = try ga.alloc(AgentSample, n_prompts);
            for (0..n_prompts) |pi| {
                samples[pi] = try agentParseSample(ga, dataset.line(indices[sample_start + pi]));
            }
            const seqs = try ga.alloc(AgentRLSeq, n_seq);
            var gen_rng = std.Random.DefaultPrng.init(args.seed + 2000 + @as(u64, epoch) * 100000 + step);
            const gr = gen_rng.random();
            var grp_std_sum: f64 = 0;
            for (0..n_prompts) |pi| {
                const open_thinking = gr.float(f32) < args.thinking_ratio;
                for (0..G) |gi| {
                    const seq = &seqs[pi * G + gi];
                    seq.* = .{};
                    try rolloutAgentSingle(&ctx, model, &samples[pi], gr, open_thinking, ga, scratch_tokens, seq);
                    _ = reward_arena.reset(.retain_capacity);
                    seq.reward = try agentComputeReward(
                        &ctx,
                        samples[pi].tools,
                        samples[pi].valid_names,
                        samples[pi].gt,
                        seq.turn_outputs,
                        seq.final_output,
                        seq.unfinished,
                        reward_arena.allocator(),
                    );
                }
                var rsum: f64 = 0;
                for (0..G) |gi| rsum += seqs[pi * G + gi].reward;
                const mean = rsum / @as(f64, @floatFromInt(G));
                var sq: f64 = 0;
                for (0..G) |gi| {
                    const d = @as(f64, seqs[pi * G + gi].reward) - mean;
                    sq += d * d;
                }
                const grp_std = @sqrt(sq / @as(f64, @floatFromInt(G)));
                grp_std_sum += @as(f64, @floatCast(grp_std));
                for (0..G) |gi| {
                    const s = &seqs[pi * G + gi];
                    s.advantage = @floatCast((@as(f64, s.reward) - mean) / (grp_std + 1e-4));
                }
            }

            const eos_id = tok.eos_id;
            const seq_counts = try ga.alloc(usize, n_seq);
            const seq_cutoffs = try ga.alloc(isize, n_seq);
            var valid_seq_count: usize = 0;
            for (0..n_seq) |i| {
                const seq = &seqs[i];
                const sl = agentSeqStartLen(seq, args.max_total_len);
                const cutoff = agentSeqCutoff(seq, sl.start, sl.len, eos_id);
                seq_cutoffs[i] = cutoff;
                var count: usize = 0;
                if (sl.len >= 2) {
                    for (0..sl.len - 1) |p| {
                        if (cutoff >= 0 and @as(isize, @intCast(p)) > cutoff) continue;
                        const orig_target = sl.start + p + 1;
                        if (agentSeqMaskAt(seq, orig_target) > 0.5) count += 1;
                    }
                }
                seq_counts[i] = count;
                if (count > 0) valid_seq_count += 1;
            }

            const beta = args.beta;
            const eps = args.epsilon;
            const eps_high = args.epsilon_high;
            const is_cispo = std.mem.eql(u8, args.loss_type, "cispo");
            const aux_scale: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(n_seq)));
            var policy_loss_sum: f64 = 0;
            var aux_sum: f64 = 0;
            var reward_sum: f64 = 0;
            var adv_sum: f64 = 0;
            var adv_sq: f64 = 0;
            var kl_raw_sum: f64 = 0;
            var token_total: usize = 0;
            var len_sum: f64 = 0;

            for (0..n_seq) |si2| {
                const seq = &seqs[si2];
                reward_sum += seq.reward;
                adv_sum += seq.advantage;
                adv_sq += @as(f64, seq.advantage) * @as(f64, seq.advantage);
                len_sum += @floatFromInt(seq_counts[si2]);
                if (seq_counts[si2] == 0) continue;
                const sl = agentSeqStartLen(seq, args.max_total_len);
                const L = sl.len;
                if (L < 2) continue;
                agentSeqFill(seq, sl.start, L, scratch_tokens[0..L]);
                const cutoff = seq_cutoffs[si2];

                forwardModel(&ref_model, &cache, pool, scratch_tokens[0..L], L);
                for (0..L - 1) |p| {
                    if (cutoff >= 0 and @as(isize, @intCast(p)) > cutoff) continue;
                    const orig_target = sl.start + p + 1;
                    if (agentSeqMaskAt(seq, orig_target) <= 0.5) continue;
                    const row = cache.logits[p * V ..][0..V];
                    ref_logp_buf[p] = computeSeqRawLogp(row, scratch_tokens[p + 1]);
                }

                forwardModel(model, &cache, pool, scratch_tokens[0..L], L);
                const aux_val = cache.aux_loss;
                aux_sum += aux_val;
                @memset(cache.logits[(L - 1) * V ..][0..V], 0);
                const seq_token_weight: f32 = 1.0 / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(valid_seq_count)) * @as(f32, @floatFromInt(seq_counts[si2])));
                var seq_loss_sum: f64 = 0;
                for (0..L - 1) |p| {
                    const row = cache.logits[p * V ..][0..V];
                    const orig_target = sl.start + p + 1;
                    const mask = if (cutoff >= 0 and @as(isize, @intCast(p)) > cutoff) 0.0 else agentSeqMaskAt(seq, orig_target);
                    if (mask <= 0) {
                        @memset(row, 0);
                        continue;
                    }
                    const target = scratch_tokens[p + 1];
                    var maxv: f32 = -std.math.inf(f32);
                    for (row) |x| {
                        if (x > maxv) maxv = x;
                    }
                    const raw_target = row[target];
                    var sum_exp: f64 = 0;
                    for (row) |*x| {
                        const e = @exp(x.* - maxv);
                        x.* = e;
                        sum_exp += e;
                    }
                    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
                    const lp: f32 = raw_target - maxv - @as(f32, @floatCast(@log(sum_exp)));
                    const ref_lp = ref_logp_buf[p];
                    const old_lp = agentSeqOldLogpAt(seq, orig_target);
                    const kl = ref_lp - lp;
                    const exp_kl = @exp(kl);
                    const klterm = exp_kl - kl - 1.0;
                    const ratio = @exp(lp - old_lp);
                    const A = seq.advantage;
                    var per_loss: f32 = 0;
                    var d_dlp: f32 = 0;
                    if (is_cispo) {
                        const cr = @min(ratio, eps_high);
                        per_loss = -(cr * A * lp - beta * klterm);
                        d_dlp = -(cr * A) + beta * (1.0 - exp_kl);
                    } else {
                        const clipped = @min(@max(ratio, 1.0 - eps), 1.0 + eps);
                        const l1 = ratio * A;
                        const l2 = clipped * A;
                        const chosen = @min(l1, l2);
                        per_loss = -(chosen - beta * klterm);
                        var dr: f32 = 0;
                        if (l1 <= l2) {
                            dr = A;
                        } else if (ratio >= 1.0 - eps and ratio <= 1.0 + eps) {
                            dr = A;
                        } else {
                            dr = 0;
                        }
                        d_dlp = -(dr * ratio) + beta * (1.0 - exp_kl);
                    }
                    seq_loss_sum += per_loss;
                    kl_raw_sum += kl;
                    token_total += 1;
                    const g = seq_token_weight * d_dlp;
                    const mul = inv_sum * (-g);
                    for (row) |*x| x.* *= mul;
                    row[target] += g;
                }
                policy_loss_sum += seq_loss_sum / @as(f64, @floatFromInt(seq_counts[si2]));
                backwardModel(model, &cache, pool, scratch_tokens[0..L], L, aux_scale);
            }

            const policy_loss_val = if (valid_seq_count > 0) policy_loss_sum / @as(f64, @floatFromInt(valid_seq_count)) else 0.0;
            const aux_avg = if (n_seq > 0) aux_sum / @as(f64, @floatFromInt(n_seq)) else 0.0;
            const current_loss = policy_loss_val + aux_avg;

            if (step % args.accumulation_steps == 0 or step == iters) {
                const lr_used = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
                if (args.grad_clip > 0) _ = clipGradNorm(model.grads, args.grad_clip);
                adamwStep(model, lr_used, 0.01);
                @memset(model.grads, 0);
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const logged_lr = cosineSchedLr(model.adam_step, total_updates, args.learning_rate);
                const avg_reward = if (n_seq > 0) reward_sum / @as(f64, @floatFromInt(n_seq)) else 0.0;
                const avg_adv = if (n_seq > 0) adv_sum / @as(f64, @floatFromInt(n_seq)) else 0.0;
                const adv_std: f64 = if (n_seq > 1) blk: {
                    const var_num = (adv_sq - @as(f64, @floatFromInt(n_seq)) * avg_adv * avg_adv) / @as(f64, @floatFromInt(n_seq - 1));
                    break :blk @sqrt(@max(@as(f64, 0), var_num));
                } else 0;
                const avg_kl = if (token_total > 0) kl_raw_sum / @as(f64, @floatFromInt(token_total)) else 0.0;
                const avg_len = if (n_seq > 0) len_sum / @as(f64, @floatFromInt(n_seq)) else 0.0;
                const avg_grp_std = if (n_prompts > 0) grp_std_sum / @as(f64, @floatFromInt(n_prompts)) else 0.0;
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), Reward:{d:.4}, KL:{d:.4}, GrpStd:{d:.4}, AdvStd:{d:.4}, Loss:{d:.4}, AvgLen:{d:.2}, AdvMean:{d:.4}, LR:{d:.8}\n", .{
                    epoch + 1, args.epochs, step, iters, avg_reward, avg_kl, avg_grp_std, adv_std, current_loss, avg_len, avg_adv, logged_lr,
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                try writeModelFile(io, alloc, model_path, model);
                try writeResumeFile(io, alloc, resume_path, model, epoch, step);
                logPrint(io, "Saved {s} and {s}\n", .{ model_path, resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.6 知识蒸馏：学生 CE + 教师 logits KL
// ============================================================================

const DistillStepLoss = struct {
    ce_sum: f64,
    kl_sum: f64,
    aux_loss: f64,
};

fn ceAndDistillLossAndGrad(
    student_logits: []f32,
    teacher_logits: []const f32,
    labels: []const i32,
    T: usize,
    V_s: usize,
    V_t: usize,
    p_buf: []f32,
    ce_scale: f32,
    distill_scale: f32,
    temp: f32,
) struct { ce_sum: f64, kl_sum: f64 } {
    var ce_sum: f64 = 0;
    var kl_sum: f64 = 0;
    const inv_temp: f64 = 1.0 / @as(f64, @floatCast(temp));
    const temp_f: f64 = @floatCast(temp);
    const use_distill = distill_scale != 0 and V_t >= V_s and p_buf.len >= V_s;
    for (0..T) |p| {
        const target: i32 = if (p + 1 < T) labels[p + 1] else -1;
        const row = student_logits[p * V_s ..][0..V_s];
        if (target < 0 or @as(usize, @intCast(target)) >= V_s) {
            @memset(row, 0);
            continue;
        }
        const tgt: usize = @intCast(target);
        var max_s: f32 = -std.math.inf(f32);
        for (row) |x| {
            if (x > max_s) max_s = x;
        }
        var sum_ce: f64 = 0;
        for (row) |x| sum_ce += @exp(@as(f64, x - max_s));
        ce_sum += -(@as(f64, row[tgt]) - @as(f64, max_s)) + @log(sum_ce);

        if (use_distill) {
            const trow = teacher_logits[p * V_t ..][0..V_t];
            var max_t: f32 = -std.math.inf(f32);
            for (0..V_s) |v| {
                if (trow[v] > max_t) max_t = trow[v];
            }
            var sum_t: f64 = 0;
            for (0..V_s) |v| {
                sum_t += @exp((@as(f64, trow[v]) - @as(f64, max_t)) * inv_temp);
            }
            const max_st: f64 = @as(f64, max_s) * inv_temp;
            var sum_st: f64 = 0;
            for (row) |x| sum_st += @exp(@as(f64, x) * inv_temp - max_st);
            const log_zt = @log(sum_t);
            const log_zs = @log(sum_st);
            var kl_tok: f64 = 0;
            for (0..V_s) |v| {
                const logp = (@as(f64, trow[v]) - @as(f64, max_t)) * inv_temp - log_zt;
                const pv = @exp(logp);
                const logq = @as(f64, row[v]) * inv_temp - max_st - log_zs;
                p_buf[v] = @floatCast(pv);
                kl_tok += pv * (logp - logq);
            }
            kl_sum += kl_tok;
            const inv_sum_ce: f64 = 1.0 / sum_ce;
            const ce_s_f: f64 = @floatCast(ce_scale);
            const ds_f: f64 = @floatCast(distill_scale);
            for (0..V_s) |v| {
                const raw: f64 = @as(f64, row[v]);
                const ce_soft = @exp(raw - @as(f64, max_s)) * inv_sum_ce;
                const ce_g = (ce_soft - (if (v == tgt) @as(f64, 1.0) else 0.0)) * ce_s_f;
                const q_v = @exp(raw * inv_temp - max_st - log_zs);
                const pv: f64 = p_buf[v];
                const dg = temp_f * (q_v - pv) * ds_f;
                row[v] = @floatCast(ce_g + dg);
            }
        } else {
            const inv_sum_ce: f64 = 1.0 / sum_ce;
            const ce_s_f: f64 = @floatCast(ce_scale);
            for (0..V_s) |v| {
                const ce_soft = @exp(@as(f64, row[v] - max_s)) * inv_sum_ce;
                const ce_g = (ce_soft - (if (v == tgt) @as(f64, 1.0) else 0.0)) * ce_s_f;
                row[v] = @floatCast(ce_g);
            }
        }
    }
    return .{ .ce_sum = ce_sum, .kl_sum = kl_sum };
}

fn forwardBackwardDistill(
    student: *Model,
    teacher: *Model,
    scache: *Cache,
    tcache: *Cache,
    pool: *Pool,
    tokens: []const u32,
    labels: []const i32,
    T: usize,
    V_s: usize,
    V_t: usize,
    p_buf: []f32,
    ce_scale: f32,
    distill_scale: f32,
    aux_scale: f32,
    temp: f32,
) DistillStepLoss {
    forwardModel(teacher, tcache, pool, tokens, T);
    forwardBackbone(student, scache, pool, tokens, T);
    forwardLMHead(student, scache, pool, T);
    const aux = scache.aux_loss;
    const res = ceAndDistillLossAndGrad(
        scache.logits,
        tcache.logits,
        labels,
        T,
        V_s,
        V_t,
        p_buf,
        ce_scale,
        distill_scale,
        temp,
    );
    backwardModel(student, scache, pool, tokens, T, aux_scale);
    return .{ .ce_sum = res.ce_sum, .kl_sum = res.kl_sum, .aux_loss = aux };
}

/// 知识蒸馏：教师前向得到 logits，学生同时学习真实标签 CE 和教师分布 KL。
fn runDistill(init: std.process.Init, alloc: Allocator, io: Io, tok: *const Tokenizer, args: Args) !void {
    _ = init;
    const student_hidden = if (args.student_hidden_size != 0) args.student_hidden_size else args.hidden_size;
    const student_layers = if (args.student_num_layers != 0) args.student_num_layers else args.num_hidden_layers;
    const teacher_hidden = if (args.teacher_hidden_size != 0) args.teacher_hidden_size else student_hidden;
    const teacher_layers = if (args.teacher_num_layers != 0) args.teacher_num_layers else student_layers;
    if (student_hidden % args.num_attention_heads != 0) die(io, "student_hidden_size must be divisible by num_attention_heads", .{});
    if (teacher_hidden % args.num_attention_heads != 0) die(io, "teacher_hidden_size must be divisible by num_attention_heads", .{});
    if (args.num_attention_heads % args.num_key_value_heads != 0) die(io, "num_attention_heads must be divisible by num_key_value_heads", .{});
    if ((args.student_use_moe or args.teacher_use_moe) and args.num_experts_per_tok != 1) die(io, "MoE currently supports num_experts_per_tok=1", .{});

    const student_cfg = Config.initWith(args, tok, student_hidden, student_layers, args.student_use_moe);
    const teacher_cfg = Config.initWith(args, tok, teacher_hidden, teacher_layers, args.teacher_use_moe);
    const V_s = student_cfg.vocab;
    const V_t = teacher_cfg.vocab;
    if (V_t < V_s) die(io, "teacher vocab ({d}) must be >= student vocab ({d})", .{ V_t, V_s });

    var student = try Model.init(alloc, student_cfg, args.seed);
    logPrint(io, "Student Params: {d:.3}M (hidden={d}, layers={d}, moe={})\n", .{
        @as(f64, @floatFromInt(student.params.len)) / 1e6, student_hidden, student_layers, args.student_use_moe,
    });
    const sw = if (!std.mem.eql(u8, args.from_student_weight, "none")) args.from_student_weight else args.from_weight;
    if (!std.mem.eql(u8, sw, "none")) {
        logPrint(io, "Loading student weights from {s}\n", .{sw});
        try loadModelFile(io, sw, &student);
    }
    var teacher = try Model.initInference(alloc, teacher_cfg, args.seed + 11);
    logPrint(io, "Teacher Params: {d:.3}M (hidden={d}, layers={d}, moe={})\n", .{
        @as(f64, @floatFromInt(teacher.params.len)) / 1e6, teacher_hidden, teacher_layers, args.teacher_use_moe,
    });
    if (!std.mem.eql(u8, args.from_teacher_weight, "none")) {
        logPrint(io, "Loading teacher weights from {s}\n", .{args.from_teacher_weight});
        try loadModelFile(io, args.from_teacher_weight, &teacher);
    }

    const base_path = try ckptBasePath(alloc, args.save_dir, args.save_weight, student_cfg);
    const model_path = try std.fmt.allocPrint(alloc, "{s}.bin", .{base_path});
    const resume_path = try std.fmt.allocPrint(alloc, "{s}_resume.bin", .{base_path});
    var start_epoch: usize = 0;
    var resume_step: usize = 0;
    if (args.from_resume) {
        if (pathExists(io, resume_path)) {
            try loadResumeFile(io, resume_path, &student, &start_epoch, &resume_step);
            logPrint(io, "Resumed student from {s} (epoch {d}, step {d}, optimizer_step {d})\n", .{ resume_path, start_epoch + 1, resume_step, student.adam_step });
        } else logPrint(io, "No resume checkpoint at {s}, starting fresh\n", .{resume_path});
    }
    try Io.Dir.cwd().createDirPath(io, args.save_dir);
    const pool = try Pool.init(io, alloc, args.threads);
    defer pool.deinit();
    var dataset = try Dataset.load(io, alloc, args.data_path, args.max_samples);
    defer dataset.mm.destroy(io);
    if (dataset.lines.len == 0) die(io, "dataset is empty: {s}", .{args.data_path});
    var scache = try Cache.init(alloc, student_cfg);
    var tcache = try Cache.initForwardOnly(alloc, teacher_cfg);
    var prep = try SamplePrep.init(alloc, @constCast(tok), args, args.seed);
    var batch = try Batch.init(alloc, args.batch_size, student_cfg.max_seq);
    const p_buf = try alloc.alloc(f32, V_s);
    const indices = try alloc.alloc(u32, dataset.lines.len);
    for (indices, 0..) |*v, i| v.* = @intCast(i);
    const iters = (dataset.lines.len + args.batch_size - 1) / args.batch_size;
    const total_steps = args.epochs * iters;
    const temp = args.temperature;
    logPrint(io, "Training mode=distill, epochs={d}, iters/epoch={d}, total_steps={d}, batch_size={d}, alpha={d}, temperature={d}, max_seq_len={d}\n", .{
        args.epochs, iters, total_steps, args.batch_size, args.alpha, temp, args.max_seq_len,
    });

    var epoch: usize = start_epoch;
    var first_epoch_skip: usize = resume_step;
    while (epoch < args.epochs) : (epoch += 1) {
        const skip = if (epoch == start_epoch) first_epoch_skip else 0;
        if (skip >= iters) continue;
        var shuf_prng = std.Random.DefaultPrng.init(args.seed + @as(u64, epoch));
        const shr = shuf_prng.random();
        var si: usize = indices.len;
        while (si > 1) {
            si -= 1;
            const j = shr.uintLessThan(usize, si + 1);
            const tmp = indices[si];
            indices[si] = indices[j];
            indices[j] = tmp;
        }
        const epoch_start_ms = nowMillis(io);
        var batch_idx: usize = skip;
        while (batch_idx < iters) : (batch_idx += 1) {
            const step = batch_idx + 1;
            const sample_start = batch_idx * args.batch_size;
            const sample_end = @min(sample_start + args.batch_size, indices.len);
            const n_in_batch = sample_end - sample_start;
            batch.len = n_in_batch;
            batch.valid_total = 0;
            for (0..n_in_batch) |bi| {
                try prepareLine(&prep, .sft, dataset.line(indices[sample_start + bi]), batch.samples[bi].tokens, batch.samples[bi].labels);
                var valid: usize = 0;
                for (batch.samples[bi].labels[1..]) |lab| {
                    if (lab >= 0) valid += 1;
                }
                batch.valid_total += valid;
            }
            const lr = getLr(epoch * iters + step, total_steps, args.learning_rate, args.warmup_ratio);
            var ce_sum: f64 = 0;
            var kl_sum: f64 = 0;
            var aux_sum: f64 = 0;
            if (batch.valid_total > 0) {
                const ce_scale: f32 = args.alpha / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(batch.valid_total)));
                const distill_scale: f32 = (1.0 - args.alpha) / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(batch.valid_total)));
                const aux_scale: f32 = args.alpha / (@as(f32, @floatFromInt(args.accumulation_steps)) * @as(f32, @floatFromInt(n_in_batch)));
                for (0..n_in_batch) |bi| {
                    const res = forwardBackwardDistill(
                        &student,
                        &teacher,
                        &scache,
                        &tcache,
                        pool,
                        batch.samples[bi].tokens,
                        batch.samples[bi].labels,
                        student_cfg.max_seq,
                        V_s,
                        V_t,
                        p_buf,
                        ce_scale,
                        distill_scale,
                        aux_scale,
                        temp,
                    );
                    ce_sum += res.ce_sum;
                    kl_sum += res.kl_sum;
                    aux_sum += res.aux_loss;
                }
            }
            const ce_mean: f64 = if (batch.valid_total > 0) ce_sum / @as(f64, @floatFromInt(batch.valid_total)) else 0.0;
            const distill_mean: f64 = if (batch.valid_total > 0)
                @as(f64, @floatCast(temp * temp)) * kl_sum / @as(f64, @floatFromInt(batch.valid_total))
            else
                0.0;
            const aux_avg = aux_sum / @as(f64, @floatFromInt(n_in_batch));
            const current_loss = @as(f64, @floatCast(args.alpha)) * (ce_mean + aux_avg) + @as(f64, @floatCast(1.0 - args.alpha)) * distill_mean;

            if (step % args.accumulation_steps == 0 or step == iters) {
                _ = clipGradNorm(student.grads, args.grad_clip);
                adamwStep(&student, lr, 0.01);
                @memset(student.grads, 0);
            }
            if ((args.log_interval > 0 and step % args.log_interval == 0) or step == iters) {
                const spend_ms = nowMillis(io) - epoch_start_ms;
                const done = step - skip;
                const eta_min: i64 = if (done > 0) @divTrunc(spend_ms * @as(i64, @intCast(iters - step)), @as(i64, @intCast(done)) * 60000) else 0;
                logPrint(io, "Epoch:[{d}/{d}]({d}/{d}), loss: {d:.4}, ce: {d:.4}, aux_loss: {d:.4}, distill: {d:.4}, learning_rate: {d:.8}, epoch_time: {d:.3}min\n", .{
                    epoch + 1, args.epochs, step, iters, current_loss, ce_mean, aux_avg, distill_mean, lr, @as(f64, @floatFromInt(eta_min)),
                });
            }
            if ((args.save_interval > 0 and step % args.save_interval == 0) or step == iters) {
                try writeModelFile(io, alloc, model_path, &student);
                try writeResumeFile(io, alloc, resume_path, &student, epoch, step);
                logPrint(io, "Saved {s} and {s}\n", .{ model_path, resume_path });
            }
        }
        first_epoch_skip = 0;
    }
    logPrint(io, "Training finished.\n", .{});
}

// ============================================================================
// 13.7 Tokenizer 训练模式（ByteLevel BPE，对照 trainer/train_tokenizer.py）
// ============================================================================

const tokenizer_base_specials = [_][]const u8{
    "<|endoftext|>",        "<|im_start|>",      "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
    "<|box_end|>",          "<|quad_start|>",    "<|quad_end|>",
    "<|vision_start|>",     "<|vision_end|>",    "<|vision_pad|>",
    "<|image_pad|>",        "<|video_pad|>",     "<|audio_start|>",
    "<|audio_end|>",        "<|audio_pad|>",     "<tts_pad>",
    "<tts_text_bos>",       "<tts_text_eod>",    "<tts_text_bos_single>",
};
const tokenizer_additional_specials = [_][]const u8{
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>",
};

fn byteLevelAlphabetOrder() [256]u8 {
    var out: [256]u8 = undefined;
    var n: usize = 0;
    for (0..256) |b| {
        const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        if (printable) {
            out[n] = @intCast(b);
            n += 1;
        }
    }
    for (0..256) |b| {
        const printable = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        if (!printable) {
            out[n] = @intCast(b);
            n += 1;
        }
    }
    return out;
}

fn encodeByteLevelKey(alloc: Allocator, b2u: [256]u21, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    for (raw) |b| {
        var enc: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(b2u[b], &enc) catch return error.InvalidByteLevel;
        try out.appendSlice(alloc, enc[0..n]);
    }
    return out.toOwnedSlice(alloc);
}

const BpeWord = struct {
    symbols: std.ArrayList(u32) = .empty,
    freq: u64 = 0,
};

const PairInfo = struct {
    count: u64 = 0,
    pieces: std.ArrayList(u32) = .empty,
};

const PairHeapItem = struct { count: u64, key: u64 };

fn pairHeapBetter(a: PairHeapItem, b: PairHeapItem) bool {
    if (a.count != b.count) return a.count > b.count;
    return a.key < b.key;
}

fn pairHeapPush(alloc: Allocator, heap: *std.ArrayList(PairHeapItem), item: PairHeapItem) !void {
    try heap.append(alloc, item);
    var i = heap.items.len - 1;
    while (i > 0) {
        const parent = (i - 1) / 2;
        if (!pairHeapBetter(heap.items[i], heap.items[parent])) break;
        const tmp = heap.items[i];
        heap.items[i] = heap.items[parent];
        heap.items[parent] = tmp;
        i = parent;
    }
}

fn pairHeapPop(heap: *std.ArrayList(PairHeapItem)) ?PairHeapItem {
    if (heap.items.len == 0) return null;
    const top = heap.items[0];
    const last = heap.items[heap.items.len - 1];
    heap.items.len -= 1;
    if (heap.items.len > 0) {
        heap.items[0] = last;
        var i: usize = 0;
        while (true) {
            const l = i * 2 + 1;
            const r = i * 2 + 2;
            if (l >= heap.items.len) break;
            var best = l;
            if (r < heap.items.len and pairHeapBetter(heap.items[r], heap.items[l])) best = r;
            if (!pairHeapBetter(heap.items[best], heap.items[i])) break;
            const tmp = heap.items[i];
            heap.items[i] = heap.items[best];
            heap.items[best] = tmp;
            i = best;
        }
    }
    return top;
}

inline fn pairKeyOf(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | @as(u64, b);
}

const BpeTrainer = struct {
    alloc: Allocator,
    byte_ids: [256]u32,
    words: std.ArrayList(BpeWord) = .empty,
    word_map: std.StringHashMap(u32),
    pair_map: std.AutoHashMap(u64, PairInfo),
    heap: std.ArrayList(PairHeapItem) = .empty,
    raw_tokens: std.ArrayList([]u8) = .empty,
    token_id_by_raw: std.StringHashMap(u32),
    merges: std.ArrayList(struct { left: u32, right: u32 }) = .empty,
    visited: []u32 = &.{},
    next_id: u32,

    fn addWord(self: *BpeTrainer, piece: []const u8) !void {
        if (piece.len == 0) return;
        if (self.word_map.get(piece)) |idx| {
            self.words.items[idx].freq += 1;
            return;
        }
        const key = try self.alloc.dupe(u8, piece);
        var syms = std.ArrayList(u32).empty;
        try syms.ensureTotalCapacity(self.alloc, piece.len);
        for (piece) |b| syms.appendAssumeCapacity(self.byte_ids[b]);
        const idx: u32 = @intCast(self.words.items.len);
        try self.words.append(self.alloc, .{ .symbols = syms, .freq = 1 });
        try self.word_map.put(key, idx);
    }

    fn countPairs(self: *BpeTrainer) !void {
        for (self.words.items, 0..) |*w, wi| {
            const syms = w.symbols.items;
            if (syms.len < 2) continue;
            for (0..syms.len - 1) |j| {
                const key = pairKeyOf(syms[j], syms[j + 1]);
                const gop = try self.pair_map.getOrPut(key);
                if (!gop.found_existing) gop.value_ptr.* = .{};
                gop.value_ptr.count += w.freq;
                try gop.value_ptr.pieces.append(self.alloc, @intCast(wi));
            }
        }
        var it = self.pair_map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.count > 0) {
                try pairHeapPush(self.alloc, &self.heap, .{ .count = e.value_ptr.count, .key = e.key_ptr.* });
            }
        }
    }

    fn train(self: *BpeTrainer, target_vocab: u32) !void {
        self.visited = try self.alloc.alloc(u32, self.words.items.len);
        @memset(self.visited, 0);
        var gen: u32 = 0;
        while (self.next_id < target_vocab) {
            var best: ?PairHeapItem = null;
            while (pairHeapPop(&self.heap)) |top| {
                if (self.pair_map.getPtr(top.key)) |info| {
                    if (info.count == top.count and top.count > 0) {
                        best = top;
                        break;
                    }
                }
            }
            const chosen = best orelse break;
            const left: u32 = @intCast(chosen.key >> 32);
            const right: u32 = @intCast(chosen.key & 0xffff_ffff);
            const left_raw = self.raw_tokens.items[left];
            const right_raw = self.raw_tokens.items[right];
            const new_raw = try self.alloc.alloc(u8, left_raw.len + right_raw.len);
            @memcpy(new_raw[0..left_raw.len], left_raw);
            @memcpy(new_raw[left_raw.len..], right_raw);

            var new_id: u32 = undefined;
            if (self.token_id_by_raw.get(new_raw)) |existing| {
                new_id = existing;
            } else {
                new_id = self.next_id;
                self.next_id += 1;
                try self.raw_tokens.append(self.alloc, new_raw);
                try self.token_id_by_raw.put(new_raw, new_id);
            }
            try self.merges.append(self.alloc, .{ .left = left, .right = right });

            const info = self.pair_map.getPtr(chosen.key).?;
            const pieces = try self.alloc.dupe(u32, info.pieces.items);
            gen +%= 1;
            if (gen == 0) gen = 1;
            for (pieces) |pi| {
                if (self.visited[pi] == gen) continue;
                self.visited[pi] = gen;
                const word = &self.words.items[pi];
                const syms = word.symbols.items;
                if (syms.len < 2) continue;
                var has = false;
                for (0..syms.len - 1) |j| {
                    if (syms[j] == left and syms[j + 1] == right) {
                        has = true;
                        break;
                    }
                }
                if (!has) continue;

                for (0..syms.len - 1) |j| {
                    const k = pairKeyOf(syms[j], syms[j + 1]);
                    if (self.pair_map.getPtr(k)) |inf| {
                        if (inf.count >= word.freq) inf.count -= word.freq else inf.count = 0;
                        if (inf.count > 0) try pairHeapPush(self.alloc, &self.heap, .{ .count = inf.count, .key = k });
                    }
                }

                var w: usize = 0;
                var i: usize = 0;
                while (i < syms.len) {
                    if (i + 1 < syms.len and syms[i] == left and syms[i + 1] == right) {
                        syms[w] = new_id;
                        w += 1;
                        i += 2;
                    } else {
                        syms[w] = syms[i];
                        w += 1;
                        i += 1;
                    }
                }
                word.symbols.shrinkRetainingCapacity(w);

                const nsyms = word.symbols.items;
                for (0..nsyms.len -| 1) |j| {
                    const k = pairKeyOf(nsyms[j], nsyms[j + 1]);
                    const gop = try self.pair_map.getOrPut(k);
                    if (!gop.found_existing) gop.value_ptr.* = .{};
                    gop.value_ptr.count += word.freq;
                    try gop.value_ptr.pieces.append(self.alloc, pi);
                    try pairHeapPush(self.alloc, &self.heap, .{ .count = gop.value_ptr.count, .key = k });
                }
            }
            if (self.pair_map.getPtr(chosen.key)) |inf| {
                inf.count = 0;
                inf.pieces.clearRetainingCapacity();
            }
        }
    }
};

fn pretokenizeTrainBytes(trainer: *BpeTrainer, bytes: []const u8) !void {
    var i: usize = 0;
    while (i < bytes.len) {
        if (bytes[i] == '\'') {
            const contractions = [_][]const u8{ "'s", "'t", "'re", "'ve", "'m", "'ll", "'d" };
            var matched = false;
            for (contractions) |pat| {
                if (i + pat.len <= bytes.len and std.mem.eql(u8, bytes[i .. i + pat.len], pat)) {
                    try trainer.addWord(bytes[i .. i + pat.len]);
                    i += pat.len;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        const c = decodeCpAt(bytes, i);
        if (bytes[i] == ' ' and i + 1 < bytes.len) {
            const nc = decodeCpAt(bytes, i + 1);
            const ncl = classifyCp(nc.cp);
            if (ncl != .space) {
                var k = i + 1;
                while (k < bytes.len) {
                    const cc = decodeCpAt(bytes, k);
                    if (classifyCp(cc.cp) != ncl) break;
                    k += cc.len;
                }
                try trainer.addWord(bytes[i..k]);
                i = k;
                continue;
            }
        }
        const cl = classifyCp(c.cp);
        switch (cl) {
            .letter, .number, .other => {
                var k = i + c.len;
                while (k < bytes.len) {
                    const cc = decodeCpAt(bytes, k);
                    if (classifyCp(cc.cp) != cl) break;
                    k += cc.len;
                }
                try trainer.addWord(bytes[i..k]);
                i = k;
            },
            .space => {
                var k = i;
                var count: usize = 0;
                var last_start = i;
                while (k < bytes.len) {
                    const cc = decodeCpAt(bytes, k);
                    if (classifyCp(cc.cp) != .space) break;
                    last_start = k;
                    count += 1;
                    k += cc.len;
                }
                if (k == bytes.len or count == 1) {
                    try trainer.addWord(bytes[i..k]);
                    i = k;
                } else {
                    try trainer.addWord(bytes[i..last_start]);
                    i = last_start;
                }
            },
        }
    }
}

fn appendJsonUInt(out: *std.ArrayList(u8), alloc: Allocator, v: usize) !void {
    var tmp: [32]u8 = undefined;
    try out.appendSlice(alloc, try std.fmt.bufPrint(&tmp, "{d}", .{v}));
}

/// 从 JSONL 语料训练 ByteLevel BPE tokenizer，并导出
/// tokenizer.json / tokenizer_config.json。
fn runTokenizerTrain(alloc: Allocator, io: Io, args: Args) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const ta = arena.allocator();

    const special_count = args.tokenizer_special_tokens;
    const base_n = tokenizer_base_specials.len;
    const add_n = tokenizer_additional_specials.len;
    const buffer_n = special_count - base_n - add_n;
    var all_special = std.ArrayList([]const u8).empty;
    try all_special.ensureTotalCapacity(ta, special_count);
    for (tokenizer_base_specials) |s| try all_special.append(ta, s);
    for (tokenizer_additional_specials) |s| try all_special.append(ta, s);
    for (0..buffer_n) |i| {
        const s = try std.fmt.allocPrint(ta, "<|buffer{d}|>", .{i + 1});
        try all_special.append(ta, s);
    }
    if (all_special.items.len != special_count) return error.InvalidSpecialTokens;

    const b2u = Tokenizer.gpt2ByteMap();
    var trainer = BpeTrainer{
        .alloc = ta,
        .byte_ids = undefined,
        .word_map = std.StringHashMap(u32).init(ta),
        .pair_map = std.AutoHashMap(u64, PairInfo).init(ta),
        .token_id_by_raw = std.StringHashMap(u32).init(ta),
        .next_id = @intCast(special_count + 256),
    };
    try trainer.raw_tokens.ensureTotalCapacity(ta, args.tokenizer_vocab_size);
    for (all_special.items, 0..) |s, i| {
        const raw = try ta.dupe(u8, s);
        try trainer.raw_tokens.append(ta, raw);
        try trainer.token_id_by_raw.put(raw, @intCast(i));
    }
    const alphabet = byteLevelAlphabetOrder();
    for (alphabet, 0..) |b, idx| {
        const raw = try ta.alloc(u8, 1);
        raw[0] = b;
        const id: u32 = @intCast(special_count + idx);
        trainer.byte_ids[b] = id;
        try trainer.raw_tokens.append(ta, raw);
        try trainer.token_id_by_raw.put(raw, id);
    }

    var dataset = try Dataset.load(io, ta, args.data_path, args.max_samples);
    defer dataset.mm.destroy(io);
    if (dataset.lines.len == 0) return error.EmptyDataset;

    var tmp_arena = std.heap.ArenaAllocator.init(alloc);
    defer tmp_arena.deinit();
    const temp = tmp_arena.allocator();
    var joined = std.ArrayList(u8).empty;
    defer joined.deinit(ta);

    var used: usize = 0;
    for (0..dataset.lines.len) |li| {
        _ = tmp_arena.reset(.retain_capacity);
        const line = dataset.line(li);
        const root = std.json.parseFromSliceLeaky(std.json.Value, temp, line, .{}) catch continue;
        if (root != .object) continue;
        var text: []const u8 = "";
        if (root.object.get("text")) |tv| {
            if (tv == .string) text = tv.string;
        }
        joined.clearRetainingCapacity();
        if (text.len == 0) {
            if (root.object.get("conversations")) |cv| {
                if (cv == .array) {
                    for (cv.array.items) |item| {
                        if (item != .object) continue;
                        const content_v = item.object.get("content") orelse continue;
                        if (content_v != .string) continue;
                        if (content_v.string.len == 0) continue;
                        if (joined.items.len > 0) try joined.append(ta, '\n');
                        try joined.appendSlice(ta, content_v.string);
                    }
                }
            }
            text = joined.items;
        }
        if (std.mem.trim(u8, text, " \t\r\n").len == 0 and stripUtf8(text).len == 0) continue;
        used += 1;
        try pretokenizeTrainBytes(&trainer, text);
    }
    if (used == 0) return error.NoUsableText;
    logPrint(io, "Tokenizer training: samples={d}, unique_pieces={d}, special={d}, vocab_size={d}\n", .{
        used, trainer.words.items.len, special_count, args.tokenizer_vocab_size,
    });
    try trainer.countPairs();
    try trainer.train(@intCast(args.tokenizer_vocab_size));
    logPrint(io, "Tokenizer training finished: vocab={d}, merges={d}\n", .{ trainer.raw_tokens.items.len, trainer.merges.items.len });

    var keys = try ta.alloc([]const u8, trainer.raw_tokens.items.len);
    for (trainer.raw_tokens.items, 0..) |raw, id| {
        if (id < special_count) {
            keys[id] = raw;
        } else {
            keys[id] = try encodeByteLevelKey(ta, b2u, raw);
        }
    }

    try Io.Dir.cwd().createDirPath(io, args.tokenizer_out);
    const tok_json_path = try std.fmt.allocPrint(ta, "{s}/tokenizer.json", .{args.tokenizer_out});
    var out = std.ArrayList(u8).empty;
    try out.appendSlice(ta, "{\n  \"version\": \"1.0\",\n  \"truncation\": null,\n  \"padding\": null,\n  \"added_tokens\": [\n");
    for (all_special.items, 0..) |s, i| {
        if (i > 0) try out.appendSlice(ta, ",\n");
        try out.appendSlice(ta, "    {\"id\": ");
        try appendJsonUInt(&out, ta, i);
        try out.appendSlice(ta, ", \"content\": ");
        try writeJsonString(&out, ta, s);
        try out.appendSlice(ta, ", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": ");
        try out.appendSlice(ta, if (i < base_n) "true}" else "false}");
    }
    try out.appendSlice(ta, "\n  ],\n  \"normalizer\": null,\n  \"pre_tokenizer\": {\"type\": \"ByteLevel\", \"add_prefix_space\": false, \"trim_offsets\": true, \"use_regex\": true},\n  \"post_processor\": null,\n  \"decoder\": {\"type\": \"ByteLevel\", \"add_prefix_space\": true, \"trim_offsets\": true, \"use_regex\": true},\n  \"model\": {\n    \"type\": \"BPE\",\n    \"dropout\": null,\n    \"unk_token\": null,\n    \"continuing_subword_prefix\": null,\n    \"end_of_word_suffix\": null,\n    \"fuse_unk\": false,\n    \"byte_fallback\": false,\n    \"ignore_merges\": false,\n    \"vocab\": {\n");
    for (keys, 0..) |key, id| {
        if (id > 0) try out.appendSlice(ta, ",\n");
        try out.appendSlice(ta, "      ");
        try writeJsonString(&out, ta, key);
        try out.appendSlice(ta, ": ");
        try appendJsonUInt(&out, ta, id);
    }
    try out.appendSlice(ta, "\n    },\n    \"merges\": [\n");
    for (trainer.merges.items, 0..) |m, i| {
        if (i > 0) try out.appendSlice(ta, ",\n");
        try out.appendSlice(ta, "      [");
        try writeJsonString(&out, ta, keys[m.left]);
        try out.appendSlice(ta, ", ");
        try writeJsonString(&out, ta, keys[m.right]);
        try out.appendSlice(ta, "]");
    }
    try out.appendSlice(ta, "\n    ]\n  }\n}\n");
    {
        const f = try Io.Dir.cwd().createFile(io, tok_json_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, out.items);
    }
    logPrint(io, "Saved tokenizer: {s}\n", .{tok_json_path});

    var chat_template: []const u8 = "";
    const base_dir = std.fs.path.dirname(args.tokenizer_path) orelse ".";
    const cfg_src_path = try std.fmt.allocPrint(ta, "{s}/tokenizer_config.json", .{base_dir});
    if (Io.Dir.cwd().readFileAlloc(io, cfg_src_path, alloc, .limited(16 * 1024 * 1024))) |cfg_data| {
        defer alloc.free(cfg_data);
        if (std.json.parseFromSlice(std.json.Value, alloc, cfg_data, .{})) |parsed| {
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("chat_template")) |ct| {
                    if (ct == .string) chat_template = try ta.dupe(u8, ct.string);
                }
            }
        } else |_| {}
    } else |_| {}

    const cfg_out_path = try std.fmt.allocPrint(ta, "{s}/tokenizer_config.json", .{args.tokenizer_out});
    var cfg = std.ArrayList(u8).empty;
    try cfg.appendSlice(ta, "{\n  \"add_bos_token\": false,\n  \"add_eos_token\": false,\n  \"add_prefix_space\": false,\n  \"added_tokens_decoder\": {\n");
    for (all_special.items, 0..) |s, i| {
        if (i > 0) try cfg.appendSlice(ta, ",\n");
        try cfg.appendSlice(ta, "    \"");
        try appendJsonUInt(&cfg, ta, i);
        try cfg.appendSlice(ta, "\": {\"content\": ");
        try writeJsonString(&cfg, ta, s);
        try cfg.appendSlice(ta, ", \"lstrip\": false, \"normalized\": false, \"rstrip\": false, \"single_word\": false, \"special\": ");
        try cfg.appendSlice(ta, if (i < base_n) "true}" else "false}");
    }
    try cfg.appendSlice(ta, "\n  },\n  \"additional_special_tokens\": [");
    var first_add = true;
    for (tokenizer_base_specials, 0..) |s, i| {
        if (i == 0) continue;
        if (!first_add) try cfg.appendSlice(ta, ", ");
        first_add = false;
        try writeJsonString(&cfg, ta, s);
    }
    try cfg.appendSlice(ta, "],\n  \"bos_token\": \"<|im_start|>\",\n  \"clean_up_tokenization_spaces\": false,\n  \"eos_token\": \"<|im_end|>\",\n  \"legacy\": true,\n  \"model_max_length\": 131072,\n  \"pad_token\": \"<|endoftext|>\",\n  \"sp_model_kwargs\": {},\n  \"spaces_between_special_tokens\": false,\n  \"unk_token\": \"<|endoftext|>\",\n  \"image_token\": \"<|image_pad|>\",\n  \"audio_token\": \"<|audio_pad|>\",\n  \"video_token\": \"<|video_pad|>\",\n  \"vision_bos_token\": \"<|vision_start|>\",\n  \"vision_eos_token\": \"<|vision_end|>\",\n  \"audio_bos_token\": \"<|audio_start|>\",\n  \"audio_eos_token\": \"<|audio_end|>\",\n  \"chat_template\": ");
    try writeJsonString(&cfg, ta, chat_template);
    try cfg.appendSlice(ta, ",\n  \"tokenizer_class\": \"PreTrainedTokenizerFast\"\n}\n");
    {
        const f = try Io.Dir.cwd().createFile(io, cfg_out_path, .{});
        defer f.close(io);
        try f.writeStreamingAll(io, cfg.items);
    }
    logPrint(io, "Saved tokenizer config: {s}\n", .{cfg_out_path});
}

// ============================================================================
// 14. 统一入口：runRL / runTrain / main
// ============================================================================

fn runRL(init: std.process.Init, alloc: Allocator, io: Io, tok: *Tokenizer, model: *Model, args: Args) !void {
    if (args.mode == .grpo) {
        try runGRPO(init, alloc, io, tok, model, args);
    } else if (args.mode == .ppo) {
        try runPPO(init, alloc, io, tok, model, args);
    } else if (args.mode == .agent) {
        try runAgent(init, alloc, io, tok, model, args);
    } else {
        return error.UnsupportedRLMode;
    }
}

fn runTrain(init: std.process.Init) !void {
    const io = init.io;
    var persistent_arena = std.heap.ArenaAllocator.init(init.gpa);
    defer persistent_arena.deinit();
    const alloc = persistent_arena.allocator();

    var argv = std.ArrayList([]const u8).empty;
    var arg_it = init.minimal.args.iterate();
    _ = arg_it.next(); // 程序名
    while (arg_it.next()) |a| try argv.append(alloc, try alloc.dupe(u8, a));
    const args = try parseArgs(alloc, argv.items, io);

    if (args.mode == .tokenizer) {
        try runTokenizerTrain(alloc, io, args);
        return;
    }

    logPrint(io, "Loading tokenizer from {s} ...\n", .{args.tokenizer_path});
    var tok = try Tokenizer.load(alloc, io, args.tokenizer_path);
    if (args.mode == .distill) {
        try runDistill(init, alloc, io, &tok, args);
        return;
    }

    const cfg = Config.init(args, &tok);
    logPrint(io, "Config: hidden={d}, layers={d}, heads={d}/{d}, head_dim={d}, intermediate={d}, moe={}, vocab={d}, max_seq={d}\n", .{
        cfg.hidden, cfg.layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.intermediate, cfg.use_moe, cfg.vocab, cfg.max_seq,
    });

    var model = if (args.mode == .lora)
        try Model.initParamsOnly(alloc, cfg, args.seed)
    else
        try Model.init(alloc, cfg, args.seed);
    logPrint(io, "Model Params: {d:.3}M\n", .{@as(f64, @floatFromInt(model.params.len)) / 1e6});

    if (!std.mem.eql(u8, args.from_weight, "none")) {
        logPrint(io, "Loading weights from {s}\n", .{args.from_weight});
        try loadModelFile(io, args.from_weight, &model);
    }

    if (args.mode == .lora) {
        try model.initLora(cfg.lora_rank, cfg.lora_scale, args.seed + 1);
        if (!std.mem.eql(u8, args.from_lora, "none")) {
            logPrint(io, "Loading LoRA weights from {s}\n", .{args.from_lora});
            try loadLoraFile(io, args.from_lora, &model);
        }
        const lora = model.lora.?;
        logPrint(io, "LoRA: rank={d}, scaling={d}, params={d:.3}M\n", .{ lora.rank, lora.scale, @as(f64, @floatFromInt(lora.params.len)) / 1e6 });
    }

    if (args.mode == .grpo or args.mode == .ppo or args.mode == .agent) {
        try runRL(init, alloc, io, &tok, &model, args);
        return;
    }
    if (args.mode == .dpo) {
        try runDPO(init, alloc, io, &tok, &model, args);
        return;
    }
    try runSupervised(init, alloc, io, &tok, &model, args);
}

pub fn main(init: std.process.Init) void {
    runTrain(init) catch |err| {
        var buf: [512]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "training failed: {s}\n", .{@errorName(err)}) catch "training failed\n";
        writeStderr(init.io, msg);
        std.process.exit(1);
    };
}

// ============================================================================
// 15. Unicode 范围表，由 Unicode 通用类别 L 和 N 生成
// ============================================================================

const letter_ranges = [_]Range{
    .{ .lo = 0x41, .hi = 0x5A },       .{ .lo = 0x61, .hi = 0x7A },       .{ .lo = 0xAA, .hi = 0xAA },       .{ .lo = 0xB5, .hi = 0xB5 },
    .{ .lo = 0xBA, .hi = 0xBA },       .{ .lo = 0xC0, .hi = 0xD6 },       .{ .lo = 0xD8, .hi = 0xF6 },       .{ .lo = 0xF8, .hi = 0x2C1 },
    .{ .lo = 0x2C6, .hi = 0x2D1 },     .{ .lo = 0x2E0, .hi = 0x2E4 },     .{ .lo = 0x2EC, .hi = 0x2EC },     .{ .lo = 0x2EE, .hi = 0x2EE },
    .{ .lo = 0x370, .hi = 0x374 },     .{ .lo = 0x376, .hi = 0x377 },     .{ .lo = 0x37A, .hi = 0x37D },     .{ .lo = 0x37F, .hi = 0x37F },
    .{ .lo = 0x386, .hi = 0x386 },     .{ .lo = 0x388, .hi = 0x38A },     .{ .lo = 0x38C, .hi = 0x38C },     .{ .lo = 0x38E, .hi = 0x3A1 },
    .{ .lo = 0x3A3, .hi = 0x3F5 },     .{ .lo = 0x3F7, .hi = 0x481 },     .{ .lo = 0x48A, .hi = 0x52F },     .{ .lo = 0x531, .hi = 0x556 },
    .{ .lo = 0x559, .hi = 0x559 },     .{ .lo = 0x560, .hi = 0x588 },     .{ .lo = 0x5D0, .hi = 0x5EA },     .{ .lo = 0x5EF, .hi = 0x5F2 },
    .{ .lo = 0x620, .hi = 0x64A },     .{ .lo = 0x66E, .hi = 0x66F },     .{ .lo = 0x671, .hi = 0x6D3 },     .{ .lo = 0x6D5, .hi = 0x6D5 },
    .{ .lo = 0x6E5, .hi = 0x6E6 },     .{ .lo = 0x6EE, .hi = 0x6EF },     .{ .lo = 0x6FA, .hi = 0x6FC },     .{ .lo = 0x6FF, .hi = 0x6FF },
    .{ .lo = 0x710, .hi = 0x710 },     .{ .lo = 0x712, .hi = 0x72F },     .{ .lo = 0x74D, .hi = 0x7A5 },     .{ .lo = 0x7B1, .hi = 0x7B1 },
    .{ .lo = 0x7CA, .hi = 0x7EA },     .{ .lo = 0x7F4, .hi = 0x7F5 },     .{ .lo = 0x7FA, .hi = 0x7FA },     .{ .lo = 0x800, .hi = 0x815 },
    .{ .lo = 0x81A, .hi = 0x81A },     .{ .lo = 0x824, .hi = 0x824 },     .{ .lo = 0x828, .hi = 0x828 },     .{ .lo = 0x840, .hi = 0x858 },
    .{ .lo = 0x860, .hi = 0x86A },     .{ .lo = 0x870, .hi = 0x887 },     .{ .lo = 0x889, .hi = 0x88E },     .{ .lo = 0x8A0, .hi = 0x8C9 },
    .{ .lo = 0x904, .hi = 0x939 },     .{ .lo = 0x93D, .hi = 0x93D },     .{ .lo = 0x950, .hi = 0x950 },     .{ .lo = 0x958, .hi = 0x961 },
    .{ .lo = 0x971, .hi = 0x980 },     .{ .lo = 0x985, .hi = 0x98C },     .{ .lo = 0x98F, .hi = 0x990 },     .{ .lo = 0x993, .hi = 0x9A8 },
    .{ .lo = 0x9AA, .hi = 0x9B0 },     .{ .lo = 0x9B2, .hi = 0x9B2 },     .{ .lo = 0x9B6, .hi = 0x9B9 },     .{ .lo = 0x9BD, .hi = 0x9BD },
    .{ .lo = 0x9CE, .hi = 0x9CE },     .{ .lo = 0x9DC, .hi = 0x9DD },     .{ .lo = 0x9DF, .hi = 0x9E1 },     .{ .lo = 0x9F0, .hi = 0x9F1 },
    .{ .lo = 0x9FC, .hi = 0x9FC },     .{ .lo = 0xA05, .hi = 0xA0A },     .{ .lo = 0xA0F, .hi = 0xA10 },     .{ .lo = 0xA13, .hi = 0xA28 },
    .{ .lo = 0xA2A, .hi = 0xA30 },     .{ .lo = 0xA32, .hi = 0xA33 },     .{ .lo = 0xA35, .hi = 0xA36 },     .{ .lo = 0xA38, .hi = 0xA39 },
    .{ .lo = 0xA59, .hi = 0xA5C },     .{ .lo = 0xA5E, .hi = 0xA5E },     .{ .lo = 0xA72, .hi = 0xA74 },     .{ .lo = 0xA85, .hi = 0xA8D },
    .{ .lo = 0xA8F, .hi = 0xA91 },     .{ .lo = 0xA93, .hi = 0xAA8 },     .{ .lo = 0xAAA, .hi = 0xAB0 },     .{ .lo = 0xAB2, .hi = 0xAB3 },
    .{ .lo = 0xAB5, .hi = 0xAB9 },     .{ .lo = 0xABD, .hi = 0xABD },     .{ .lo = 0xAD0, .hi = 0xAD0 },     .{ .lo = 0xAE0, .hi = 0xAE1 },
    .{ .lo = 0xAF9, .hi = 0xAF9 },     .{ .lo = 0xB05, .hi = 0xB0C },     .{ .lo = 0xB0F, .hi = 0xB10 },     .{ .lo = 0xB13, .hi = 0xB28 },
    .{ .lo = 0xB2A, .hi = 0xB30 },     .{ .lo = 0xB32, .hi = 0xB33 },     .{ .lo = 0xB35, .hi = 0xB39 },     .{ .lo = 0xB3D, .hi = 0xB3D },
    .{ .lo = 0xB5C, .hi = 0xB5D },     .{ .lo = 0xB5F, .hi = 0xB61 },     .{ .lo = 0xB71, .hi = 0xB71 },     .{ .lo = 0xB83, .hi = 0xB83 },
    .{ .lo = 0xB85, .hi = 0xB8A },     .{ .lo = 0xB8E, .hi = 0xB90 },     .{ .lo = 0xB92, .hi = 0xB95 },     .{ .lo = 0xB99, .hi = 0xB9A },
    .{ .lo = 0xB9C, .hi = 0xB9C },     .{ .lo = 0xB9E, .hi = 0xB9F },     .{ .lo = 0xBA3, .hi = 0xBA4 },     .{ .lo = 0xBA8, .hi = 0xBAA },
    .{ .lo = 0xBAE, .hi = 0xBB9 },     .{ .lo = 0xBD0, .hi = 0xBD0 },     .{ .lo = 0xC05, .hi = 0xC0C },     .{ .lo = 0xC0E, .hi = 0xC10 },
    .{ .lo = 0xC12, .hi = 0xC28 },     .{ .lo = 0xC2A, .hi = 0xC39 },     .{ .lo = 0xC3D, .hi = 0xC3D },     .{ .lo = 0xC58, .hi = 0xC5A },
    .{ .lo = 0xC5D, .hi = 0xC5D },     .{ .lo = 0xC60, .hi = 0xC61 },     .{ .lo = 0xC80, .hi = 0xC80 },     .{ .lo = 0xC85, .hi = 0xC8C },
    .{ .lo = 0xC8E, .hi = 0xC90 },     .{ .lo = 0xC92, .hi = 0xCA8 },     .{ .lo = 0xCAA, .hi = 0xCB3 },     .{ .lo = 0xCB5, .hi = 0xCB9 },
    .{ .lo = 0xCBD, .hi = 0xCBD },     .{ .lo = 0xCDD, .hi = 0xCDE },     .{ .lo = 0xCE0, .hi = 0xCE1 },     .{ .lo = 0xCF1, .hi = 0xCF2 },
    .{ .lo = 0xD04, .hi = 0xD0C },     .{ .lo = 0xD0E, .hi = 0xD10 },     .{ .lo = 0xD12, .hi = 0xD3A },     .{ .lo = 0xD3D, .hi = 0xD3D },
    .{ .lo = 0xD4E, .hi = 0xD4E },     .{ .lo = 0xD54, .hi = 0xD56 },     .{ .lo = 0xD5F, .hi = 0xD61 },     .{ .lo = 0xD7A, .hi = 0xD7F },
    .{ .lo = 0xD85, .hi = 0xD96 },     .{ .lo = 0xD9A, .hi = 0xDB1 },     .{ .lo = 0xDB3, .hi = 0xDBB },     .{ .lo = 0xDBD, .hi = 0xDBD },
    .{ .lo = 0xDC0, .hi = 0xDC6 },     .{ .lo = 0xE01, .hi = 0xE30 },     .{ .lo = 0xE32, .hi = 0xE33 },     .{ .lo = 0xE40, .hi = 0xE46 },
    .{ .lo = 0xE81, .hi = 0xE82 },     .{ .lo = 0xE84, .hi = 0xE84 },     .{ .lo = 0xE86, .hi = 0xE8A },     .{ .lo = 0xE8C, .hi = 0xEA3 },
    .{ .lo = 0xEA5, .hi = 0xEA5 },     .{ .lo = 0xEA7, .hi = 0xEB0 },     .{ .lo = 0xEB2, .hi = 0xEB3 },     .{ .lo = 0xEBD, .hi = 0xEBD },
    .{ .lo = 0xEC0, .hi = 0xEC4 },     .{ .lo = 0xEC6, .hi = 0xEC6 },     .{ .lo = 0xEDC, .hi = 0xEDF },     .{ .lo = 0xF00, .hi = 0xF00 },
    .{ .lo = 0xF40, .hi = 0xF47 },     .{ .lo = 0xF49, .hi = 0xF6C },     .{ .lo = 0xF88, .hi = 0xF8C },     .{ .lo = 0x1000, .hi = 0x102A },
    .{ .lo = 0x103F, .hi = 0x103F },   .{ .lo = 0x1050, .hi = 0x1055 },   .{ .lo = 0x105A, .hi = 0x105D },   .{ .lo = 0x1061, .hi = 0x1061 },
    .{ .lo = 0x1065, .hi = 0x1066 },   .{ .lo = 0x106E, .hi = 0x1070 },   .{ .lo = 0x1075, .hi = 0x1081 },   .{ .lo = 0x108E, .hi = 0x108E },
    .{ .lo = 0x10A0, .hi = 0x10C5 },   .{ .lo = 0x10C7, .hi = 0x10C7 },   .{ .lo = 0x10CD, .hi = 0x10CD },   .{ .lo = 0x10D0, .hi = 0x10FA },
    .{ .lo = 0x10FC, .hi = 0x1248 },   .{ .lo = 0x124A, .hi = 0x124D },   .{ .lo = 0x1250, .hi = 0x1256 },   .{ .lo = 0x1258, .hi = 0x1258 },
    .{ .lo = 0x125A, .hi = 0x125D },   .{ .lo = 0x1260, .hi = 0x1288 },   .{ .lo = 0x128A, .hi = 0x128D },   .{ .lo = 0x1290, .hi = 0x12B0 },
    .{ .lo = 0x12B2, .hi = 0x12B5 },   .{ .lo = 0x12B8, .hi = 0x12BE },   .{ .lo = 0x12C0, .hi = 0x12C0 },   .{ .lo = 0x12C2, .hi = 0x12C5 },
    .{ .lo = 0x12C8, .hi = 0x12D6 },   .{ .lo = 0x12D8, .hi = 0x1310 },   .{ .lo = 0x1312, .hi = 0x1315 },   .{ .lo = 0x1318, .hi = 0x135A },
    .{ .lo = 0x1380, .hi = 0x138F },   .{ .lo = 0x13A0, .hi = 0x13F5 },   .{ .lo = 0x13F8, .hi = 0x13FD },   .{ .lo = 0x1401, .hi = 0x166C },
    .{ .lo = 0x166F, .hi = 0x167F },   .{ .lo = 0x1681, .hi = 0x169A },   .{ .lo = 0x16A0, .hi = 0x16EA },   .{ .lo = 0x16F1, .hi = 0x16F8 },
    .{ .lo = 0x1700, .hi = 0x1711 },   .{ .lo = 0x171F, .hi = 0x1731 },   .{ .lo = 0x1740, .hi = 0x1751 },   .{ .lo = 0x1760, .hi = 0x176C },
    .{ .lo = 0x176E, .hi = 0x1770 },   .{ .lo = 0x1780, .hi = 0x17B3 },   .{ .lo = 0x17D7, .hi = 0x17D7 },   .{ .lo = 0x17DC, .hi = 0x17DC },
    .{ .lo = 0x1820, .hi = 0x1878 },   .{ .lo = 0x1880, .hi = 0x1884 },   .{ .lo = 0x1887, .hi = 0x18A8 },   .{ .lo = 0x18AA, .hi = 0x18AA },
    .{ .lo = 0x18B0, .hi = 0x18F5 },   .{ .lo = 0x1900, .hi = 0x191E },   .{ .lo = 0x1950, .hi = 0x196D },   .{ .lo = 0x1970, .hi = 0x1974 },
    .{ .lo = 0x1980, .hi = 0x19AB },   .{ .lo = 0x19B0, .hi = 0x19C9 },   .{ .lo = 0x1A00, .hi = 0x1A16 },   .{ .lo = 0x1A20, .hi = 0x1A54 },
    .{ .lo = 0x1AA7, .hi = 0x1AA7 },   .{ .lo = 0x1B05, .hi = 0x1B33 },   .{ .lo = 0x1B45, .hi = 0x1B4C },   .{ .lo = 0x1B83, .hi = 0x1BA0 },
    .{ .lo = 0x1BAE, .hi = 0x1BAF },   .{ .lo = 0x1BBA, .hi = 0x1BE5 },   .{ .lo = 0x1C00, .hi = 0x1C23 },   .{ .lo = 0x1C4D, .hi = 0x1C4F },
    .{ .lo = 0x1C5A, .hi = 0x1C7D },   .{ .lo = 0x1C80, .hi = 0x1C88 },   .{ .lo = 0x1C90, .hi = 0x1CBA },   .{ .lo = 0x1CBD, .hi = 0x1CBF },
    .{ .lo = 0x1CE9, .hi = 0x1CEC },   .{ .lo = 0x1CEE, .hi = 0x1CF3 },   .{ .lo = 0x1CF5, .hi = 0x1CF6 },   .{ .lo = 0x1CFA, .hi = 0x1CFA },
    .{ .lo = 0x1D00, .hi = 0x1DBF },   .{ .lo = 0x1E00, .hi = 0x1F15 },   .{ .lo = 0x1F18, .hi = 0x1F1D },   .{ .lo = 0x1F20, .hi = 0x1F45 },
    .{ .lo = 0x1F48, .hi = 0x1F4D },   .{ .lo = 0x1F50, .hi = 0x1F57 },   .{ .lo = 0x1F59, .hi = 0x1F59 },   .{ .lo = 0x1F5B, .hi = 0x1F5B },
    .{ .lo = 0x1F5D, .hi = 0x1F5D },   .{ .lo = 0x1F5F, .hi = 0x1F7D },   .{ .lo = 0x1F80, .hi = 0x1FB4 },   .{ .lo = 0x1FB6, .hi = 0x1FBC },
    .{ .lo = 0x1FBE, .hi = 0x1FBE },   .{ .lo = 0x1FC2, .hi = 0x1FC4 },   .{ .lo = 0x1FC6, .hi = 0x1FCC },   .{ .lo = 0x1FD0, .hi = 0x1FD3 },
    .{ .lo = 0x1FD6, .hi = 0x1FDB },   .{ .lo = 0x1FE0, .hi = 0x1FEC },   .{ .lo = 0x1FF2, .hi = 0x1FF4 },   .{ .lo = 0x1FF6, .hi = 0x1FFC },
    .{ .lo = 0x2071, .hi = 0x2071 },   .{ .lo = 0x207F, .hi = 0x207F },   .{ .lo = 0x2090, .hi = 0x209C },   .{ .lo = 0x2102, .hi = 0x2102 },
    .{ .lo = 0x2107, .hi = 0x2107 },   .{ .lo = 0x210A, .hi = 0x2113 },   .{ .lo = 0x2115, .hi = 0x2115 },   .{ .lo = 0x2119, .hi = 0x211D },
    .{ .lo = 0x2124, .hi = 0x2124 },   .{ .lo = 0x2126, .hi = 0x2126 },   .{ .lo = 0x2128, .hi = 0x2128 },   .{ .lo = 0x212A, .hi = 0x212D },
    .{ .lo = 0x212F, .hi = 0x2139 },   .{ .lo = 0x213C, .hi = 0x213F },   .{ .lo = 0x2145, .hi = 0x2149 },   .{ .lo = 0x214E, .hi = 0x214E },
    .{ .lo = 0x2183, .hi = 0x2184 },   .{ .lo = 0x2C00, .hi = 0x2CE4 },   .{ .lo = 0x2CEB, .hi = 0x2CEE },   .{ .lo = 0x2CF2, .hi = 0x2CF3 },
    .{ .lo = 0x2D00, .hi = 0x2D25 },   .{ .lo = 0x2D27, .hi = 0x2D27 },   .{ .lo = 0x2D2D, .hi = 0x2D2D },   .{ .lo = 0x2D30, .hi = 0x2D67 },
    .{ .lo = 0x2D6F, .hi = 0x2D6F },   .{ .lo = 0x2D80, .hi = 0x2D96 },   .{ .lo = 0x2DA0, .hi = 0x2DA6 },   .{ .lo = 0x2DA8, .hi = 0x2DAE },
    .{ .lo = 0x2DB0, .hi = 0x2DB6 },   .{ .lo = 0x2DB8, .hi = 0x2DBE },   .{ .lo = 0x2DC0, .hi = 0x2DC6 },   .{ .lo = 0x2DC8, .hi = 0x2DCE },
    .{ .lo = 0x2DD0, .hi = 0x2DD6 },   .{ .lo = 0x2DD8, .hi = 0x2DDE },   .{ .lo = 0x2E2F, .hi = 0x2E2F },   .{ .lo = 0x3005, .hi = 0x3006 },
    .{ .lo = 0x3031, .hi = 0x3035 },   .{ .lo = 0x303B, .hi = 0x303C },   .{ .lo = 0x3041, .hi = 0x3096 },   .{ .lo = 0x309D, .hi = 0x309F },
    .{ .lo = 0x30A1, .hi = 0x30FA },   .{ .lo = 0x30FC, .hi = 0x30FF },   .{ .lo = 0x3105, .hi = 0x312F },   .{ .lo = 0x3131, .hi = 0x318E },
    .{ .lo = 0x31A0, .hi = 0x31BF },   .{ .lo = 0x31F0, .hi = 0x31FF },   .{ .lo = 0x3400, .hi = 0x4DBF },   .{ .lo = 0x4E00, .hi = 0xA48C },
    .{ .lo = 0xA4D0, .hi = 0xA4FD },   .{ .lo = 0xA500, .hi = 0xA60C },   .{ .lo = 0xA610, .hi = 0xA61F },   .{ .lo = 0xA62A, .hi = 0xA62B },
    .{ .lo = 0xA640, .hi = 0xA66E },   .{ .lo = 0xA67F, .hi = 0xA69D },   .{ .lo = 0xA6A0, .hi = 0xA6E5 },   .{ .lo = 0xA717, .hi = 0xA71F },
    .{ .lo = 0xA722, .hi = 0xA788 },   .{ .lo = 0xA78B, .hi = 0xA7CA },   .{ .lo = 0xA7D0, .hi = 0xA7D1 },   .{ .lo = 0xA7D3, .hi = 0xA7D3 },
    .{ .lo = 0xA7D5, .hi = 0xA7D9 },   .{ .lo = 0xA7F2, .hi = 0xA801 },   .{ .lo = 0xA803, .hi = 0xA805 },   .{ .lo = 0xA807, .hi = 0xA80A },
    .{ .lo = 0xA80C, .hi = 0xA822 },   .{ .lo = 0xA840, .hi = 0xA873 },   .{ .lo = 0xA882, .hi = 0xA8B3 },   .{ .lo = 0xA8F2, .hi = 0xA8F7 },
    .{ .lo = 0xA8FB, .hi = 0xA8FB },   .{ .lo = 0xA8FD, .hi = 0xA8FE },   .{ .lo = 0xA90A, .hi = 0xA925 },   .{ .lo = 0xA930, .hi = 0xA946 },
    .{ .lo = 0xA960, .hi = 0xA97C },   .{ .lo = 0xA984, .hi = 0xA9B2 },   .{ .lo = 0xA9CF, .hi = 0xA9CF },   .{ .lo = 0xA9E0, .hi = 0xA9E4 },
    .{ .lo = 0xA9E6, .hi = 0xA9EF },   .{ .lo = 0xA9FA, .hi = 0xA9FE },   .{ .lo = 0xAA00, .hi = 0xAA28 },   .{ .lo = 0xAA40, .hi = 0xAA42 },
    .{ .lo = 0xAA44, .hi = 0xAA4B },   .{ .lo = 0xAA60, .hi = 0xAA76 },   .{ .lo = 0xAA7A, .hi = 0xAA7A },   .{ .lo = 0xAA7E, .hi = 0xAAAF },
    .{ .lo = 0xAAB1, .hi = 0xAAB1 },   .{ .lo = 0xAAB5, .hi = 0xAAB6 },   .{ .lo = 0xAAB9, .hi = 0xAABD },   .{ .lo = 0xAAC0, .hi = 0xAAC0 },
    .{ .lo = 0xAAC2, .hi = 0xAAC2 },   .{ .lo = 0xAADB, .hi = 0xAADD },   .{ .lo = 0xAAE0, .hi = 0xAAEA },   .{ .lo = 0xAAF2, .hi = 0xAAF4 },
    .{ .lo = 0xAB01, .hi = 0xAB06 },   .{ .lo = 0xAB09, .hi = 0xAB0E },   .{ .lo = 0xAB11, .hi = 0xAB16 },   .{ .lo = 0xAB20, .hi = 0xAB26 },
    .{ .lo = 0xAB28, .hi = 0xAB2E },   .{ .lo = 0xAB30, .hi = 0xAB5A },   .{ .lo = 0xAB5C, .hi = 0xAB69 },   .{ .lo = 0xAB70, .hi = 0xABE2 },
    .{ .lo = 0xAC00, .hi = 0xD7A3 },   .{ .lo = 0xD7B0, .hi = 0xD7C6 },   .{ .lo = 0xD7CB, .hi = 0xD7FB },   .{ .lo = 0xF900, .hi = 0xFA6D },
    .{ .lo = 0xFA70, .hi = 0xFAD9 },   .{ .lo = 0xFB00, .hi = 0xFB06 },   .{ .lo = 0xFB13, .hi = 0xFB17 },   .{ .lo = 0xFB1D, .hi = 0xFB1D },
    .{ .lo = 0xFB1F, .hi = 0xFB28 },   .{ .lo = 0xFB2A, .hi = 0xFB36 },   .{ .lo = 0xFB38, .hi = 0xFB3C },   .{ .lo = 0xFB3E, .hi = 0xFB3E },
    .{ .lo = 0xFB40, .hi = 0xFB41 },   .{ .lo = 0xFB43, .hi = 0xFB44 },   .{ .lo = 0xFB46, .hi = 0xFBB1 },   .{ .lo = 0xFBD3, .hi = 0xFD3D },
    .{ .lo = 0xFD50, .hi = 0xFD8F },   .{ .lo = 0xFD92, .hi = 0xFDC7 },   .{ .lo = 0xFDF0, .hi = 0xFDFB },   .{ .lo = 0xFE70, .hi = 0xFE74 },
    .{ .lo = 0xFE76, .hi = 0xFEFC },   .{ .lo = 0xFF21, .hi = 0xFF3A },   .{ .lo = 0xFF41, .hi = 0xFF5A },   .{ .lo = 0xFF66, .hi = 0xFFBE },
    .{ .lo = 0xFFC2, .hi = 0xFFC7 },   .{ .lo = 0xFFCA, .hi = 0xFFCF },   .{ .lo = 0xFFD2, .hi = 0xFFD7 },   .{ .lo = 0xFFDA, .hi = 0xFFDC },
    .{ .lo = 0x10000, .hi = 0x1000B }, .{ .lo = 0x1000D, .hi = 0x10026 }, .{ .lo = 0x10028, .hi = 0x1003A }, .{ .lo = 0x1003C, .hi = 0x1003D },
    .{ .lo = 0x1003F, .hi = 0x1004D }, .{ .lo = 0x10050, .hi = 0x1005D }, .{ .lo = 0x10080, .hi = 0x100FA }, .{ .lo = 0x10280, .hi = 0x1029C },
    .{ .lo = 0x102A0, .hi = 0x102D0 }, .{ .lo = 0x10300, .hi = 0x1031F }, .{ .lo = 0x1032D, .hi = 0x10340 }, .{ .lo = 0x10342, .hi = 0x10349 },
    .{ .lo = 0x10350, .hi = 0x10375 }, .{ .lo = 0x10380, .hi = 0x1039D }, .{ .lo = 0x103A0, .hi = 0x103C3 }, .{ .lo = 0x103C8, .hi = 0x103CF },
    .{ .lo = 0x10400, .hi = 0x1049D }, .{ .lo = 0x104B0, .hi = 0x104D3 }, .{ .lo = 0x104D8, .hi = 0x104FB }, .{ .lo = 0x10500, .hi = 0x10527 },
    .{ .lo = 0x10530, .hi = 0x10563 }, .{ .lo = 0x10570, .hi = 0x1057A }, .{ .lo = 0x1057C, .hi = 0x1058A }, .{ .lo = 0x1058C, .hi = 0x10592 },
    .{ .lo = 0x10594, .hi = 0x10595 }, .{ .lo = 0x10597, .hi = 0x105A1 }, .{ .lo = 0x105A3, .hi = 0x105B1 }, .{ .lo = 0x105B3, .hi = 0x105B9 },
    .{ .lo = 0x105BB, .hi = 0x105BC }, .{ .lo = 0x10600, .hi = 0x10736 }, .{ .lo = 0x10740, .hi = 0x10755 }, .{ .lo = 0x10760, .hi = 0x10767 },
    .{ .lo = 0x10780, .hi = 0x10785 }, .{ .lo = 0x10787, .hi = 0x107B0 }, .{ .lo = 0x107B2, .hi = 0x107BA }, .{ .lo = 0x10800, .hi = 0x10805 },
    .{ .lo = 0x10808, .hi = 0x10808 }, .{ .lo = 0x1080A, .hi = 0x10835 }, .{ .lo = 0x10837, .hi = 0x10838 }, .{ .lo = 0x1083C, .hi = 0x1083C },
    .{ .lo = 0x1083F, .hi = 0x10855 }, .{ .lo = 0x10860, .hi = 0x10876 }, .{ .lo = 0x10880, .hi = 0x1089E }, .{ .lo = 0x108E0, .hi = 0x108F2 },
    .{ .lo = 0x108F4, .hi = 0x108F5 }, .{ .lo = 0x10900, .hi = 0x10915 }, .{ .lo = 0x10920, .hi = 0x10939 }, .{ .lo = 0x10980, .hi = 0x109B7 },
    .{ .lo = 0x109BE, .hi = 0x109BF }, .{ .lo = 0x10A00, .hi = 0x10A00 }, .{ .lo = 0x10A10, .hi = 0x10A13 }, .{ .lo = 0x10A15, .hi = 0x10A17 },
    .{ .lo = 0x10A19, .hi = 0x10A35 }, .{ .lo = 0x10A60, .hi = 0x10A7C }, .{ .lo = 0x10A80, .hi = 0x10A9C }, .{ .lo = 0x10AC0, .hi = 0x10AC7 },
    .{ .lo = 0x10AC9, .hi = 0x10AE4 }, .{ .lo = 0x10B00, .hi = 0x10B35 }, .{ .lo = 0x10B40, .hi = 0x10B55 }, .{ .lo = 0x10B60, .hi = 0x10B72 },
    .{ .lo = 0x10B80, .hi = 0x10B91 }, .{ .lo = 0x10C00, .hi = 0x10C48 }, .{ .lo = 0x10C80, .hi = 0x10CB2 }, .{ .lo = 0x10CC0, .hi = 0x10CF2 },
    .{ .lo = 0x10D00, .hi = 0x10D23 }, .{ .lo = 0x10E80, .hi = 0x10EA9 }, .{ .lo = 0x10EB0, .hi = 0x10EB1 }, .{ .lo = 0x10F00, .hi = 0x10F1C },
    .{ .lo = 0x10F27, .hi = 0x10F27 }, .{ .lo = 0x10F30, .hi = 0x10F45 }, .{ .lo = 0x10F70, .hi = 0x10F81 }, .{ .lo = 0x10FB0, .hi = 0x10FC4 },
    .{ .lo = 0x10FE0, .hi = 0x10FF6 }, .{ .lo = 0x11003, .hi = 0x11037 }, .{ .lo = 0x11071, .hi = 0x11072 }, .{ .lo = 0x11075, .hi = 0x11075 },
    .{ .lo = 0x11083, .hi = 0x110AF }, .{ .lo = 0x110D0, .hi = 0x110E8 }, .{ .lo = 0x11103, .hi = 0x11126 }, .{ .lo = 0x11144, .hi = 0x11144 },
    .{ .lo = 0x11147, .hi = 0x11147 }, .{ .lo = 0x11150, .hi = 0x11172 }, .{ .lo = 0x11176, .hi = 0x11176 }, .{ .lo = 0x11183, .hi = 0x111B2 },
    .{ .lo = 0x111C1, .hi = 0x111C4 }, .{ .lo = 0x111DA, .hi = 0x111DA }, .{ .lo = 0x111DC, .hi = 0x111DC }, .{ .lo = 0x11200, .hi = 0x11211 },
    .{ .lo = 0x11213, .hi = 0x1122B }, .{ .lo = 0x1123F, .hi = 0x11240 }, .{ .lo = 0x11280, .hi = 0x11286 }, .{ .lo = 0x11288, .hi = 0x11288 },
    .{ .lo = 0x1128A, .hi = 0x1128D }, .{ .lo = 0x1128F, .hi = 0x1129D }, .{ .lo = 0x1129F, .hi = 0x112A8 }, .{ .lo = 0x112B0, .hi = 0x112DE },
    .{ .lo = 0x11305, .hi = 0x1130C }, .{ .lo = 0x1130F, .hi = 0x11310 }, .{ .lo = 0x11313, .hi = 0x11328 }, .{ .lo = 0x1132A, .hi = 0x11330 },
    .{ .lo = 0x11332, .hi = 0x11333 }, .{ .lo = 0x11335, .hi = 0x11339 }, .{ .lo = 0x1133D, .hi = 0x1133D }, .{ .lo = 0x11350, .hi = 0x11350 },
    .{ .lo = 0x1135D, .hi = 0x11361 }, .{ .lo = 0x11400, .hi = 0x11434 }, .{ .lo = 0x11447, .hi = 0x1144A }, .{ .lo = 0x1145F, .hi = 0x11461 },
    .{ .lo = 0x11480, .hi = 0x114AF }, .{ .lo = 0x114C4, .hi = 0x114C5 }, .{ .lo = 0x114C7, .hi = 0x114C7 }, .{ .lo = 0x11580, .hi = 0x115AE },
    .{ .lo = 0x115D8, .hi = 0x115DB }, .{ .lo = 0x11600, .hi = 0x1162F }, .{ .lo = 0x11644, .hi = 0x11644 }, .{ .lo = 0x11680, .hi = 0x116AA },
    .{ .lo = 0x116B8, .hi = 0x116B8 }, .{ .lo = 0x11700, .hi = 0x1171A }, .{ .lo = 0x11740, .hi = 0x11746 }, .{ .lo = 0x11800, .hi = 0x1182B },
    .{ .lo = 0x118A0, .hi = 0x118DF }, .{ .lo = 0x118FF, .hi = 0x11906 }, .{ .lo = 0x11909, .hi = 0x11909 }, .{ .lo = 0x1190C, .hi = 0x11913 },
    .{ .lo = 0x11915, .hi = 0x11916 }, .{ .lo = 0x11918, .hi = 0x1192F }, .{ .lo = 0x1193F, .hi = 0x1193F }, .{ .lo = 0x11941, .hi = 0x11941 },
    .{ .lo = 0x119A0, .hi = 0x119A7 }, .{ .lo = 0x119AA, .hi = 0x119D0 }, .{ .lo = 0x119E1, .hi = 0x119E1 }, .{ .lo = 0x119E3, .hi = 0x119E3 },
    .{ .lo = 0x11A00, .hi = 0x11A00 }, .{ .lo = 0x11A0B, .hi = 0x11A32 }, .{ .lo = 0x11A3A, .hi = 0x11A3A }, .{ .lo = 0x11A50, .hi = 0x11A50 },
    .{ .lo = 0x11A5C, .hi = 0x11A89 }, .{ .lo = 0x11A9D, .hi = 0x11A9D }, .{ .lo = 0x11AB0, .hi = 0x11AF8 }, .{ .lo = 0x11C00, .hi = 0x11C08 },
    .{ .lo = 0x11C0A, .hi = 0x11C2E }, .{ .lo = 0x11C40, .hi = 0x11C40 }, .{ .lo = 0x11C72, .hi = 0x11C8F }, .{ .lo = 0x11D00, .hi = 0x11D06 },
    .{ .lo = 0x11D08, .hi = 0x11D09 }, .{ .lo = 0x11D0B, .hi = 0x11D30 }, .{ .lo = 0x11D46, .hi = 0x11D46 }, .{ .lo = 0x11D60, .hi = 0x11D65 },
    .{ .lo = 0x11D67, .hi = 0x11D68 }, .{ .lo = 0x11D6A, .hi = 0x11D89 }, .{ .lo = 0x11D98, .hi = 0x11D98 }, .{ .lo = 0x11EE0, .hi = 0x11EF2 },
    .{ .lo = 0x11F02, .hi = 0x11F02 }, .{ .lo = 0x11F04, .hi = 0x11F10 }, .{ .lo = 0x11F12, .hi = 0x11F33 }, .{ .lo = 0x11FB0, .hi = 0x11FB0 },
    .{ .lo = 0x12000, .hi = 0x12399 }, .{ .lo = 0x12480, .hi = 0x12543 }, .{ .lo = 0x12F90, .hi = 0x12FF0 }, .{ .lo = 0x13000, .hi = 0x1342F },
    .{ .lo = 0x13441, .hi = 0x13446 }, .{ .lo = 0x14400, .hi = 0x14646 }, .{ .lo = 0x16800, .hi = 0x16A38 }, .{ .lo = 0x16A40, .hi = 0x16A5E },
    .{ .lo = 0x16A70, .hi = 0x16ABE }, .{ .lo = 0x16AD0, .hi = 0x16AED }, .{ .lo = 0x16B00, .hi = 0x16B2F }, .{ .lo = 0x16B40, .hi = 0x16B43 },
    .{ .lo = 0x16B63, .hi = 0x16B77 }, .{ .lo = 0x16B7D, .hi = 0x16B8F }, .{ .lo = 0x16E40, .hi = 0x16E7F }, .{ .lo = 0x16F00, .hi = 0x16F4A },
    .{ .lo = 0x16F50, .hi = 0x16F50 }, .{ .lo = 0x16F93, .hi = 0x16F9F }, .{ .lo = 0x16FE0, .hi = 0x16FE1 }, .{ .lo = 0x16FE3, .hi = 0x16FE3 },
    .{ .lo = 0x17000, .hi = 0x187F7 }, .{ .lo = 0x18800, .hi = 0x18CD5 }, .{ .lo = 0x18D00, .hi = 0x18D08 }, .{ .lo = 0x1AFF0, .hi = 0x1AFF3 },
    .{ .lo = 0x1AFF5, .hi = 0x1AFFB }, .{ .lo = 0x1AFFD, .hi = 0x1AFFE }, .{ .lo = 0x1B000, .hi = 0x1B122 }, .{ .lo = 0x1B132, .hi = 0x1B132 },
    .{ .lo = 0x1B150, .hi = 0x1B152 }, .{ .lo = 0x1B155, .hi = 0x1B155 }, .{ .lo = 0x1B164, .hi = 0x1B167 }, .{ .lo = 0x1B170, .hi = 0x1B2FB },
    .{ .lo = 0x1BC00, .hi = 0x1BC6A }, .{ .lo = 0x1BC70, .hi = 0x1BC7C }, .{ .lo = 0x1BC80, .hi = 0x1BC88 }, .{ .lo = 0x1BC90, .hi = 0x1BC99 },
    .{ .lo = 0x1D400, .hi = 0x1D454 }, .{ .lo = 0x1D456, .hi = 0x1D49C }, .{ .lo = 0x1D49E, .hi = 0x1D49F }, .{ .lo = 0x1D4A2, .hi = 0x1D4A2 },
    .{ .lo = 0x1D4A5, .hi = 0x1D4A6 }, .{ .lo = 0x1D4A9, .hi = 0x1D4AC }, .{ .lo = 0x1D4AE, .hi = 0x1D4B9 }, .{ .lo = 0x1D4BB, .hi = 0x1D4BB },
    .{ .lo = 0x1D4BD, .hi = 0x1D4C3 }, .{ .lo = 0x1D4C5, .hi = 0x1D505 }, .{ .lo = 0x1D507, .hi = 0x1D50A }, .{ .lo = 0x1D50D, .hi = 0x1D514 },
    .{ .lo = 0x1D516, .hi = 0x1D51C }, .{ .lo = 0x1D51E, .hi = 0x1D539 }, .{ .lo = 0x1D53B, .hi = 0x1D53E }, .{ .lo = 0x1D540, .hi = 0x1D544 },
    .{ .lo = 0x1D546, .hi = 0x1D546 }, .{ .lo = 0x1D54A, .hi = 0x1D550 }, .{ .lo = 0x1D552, .hi = 0x1D6A5 }, .{ .lo = 0x1D6A8, .hi = 0x1D6C0 },
    .{ .lo = 0x1D6C2, .hi = 0x1D6DA }, .{ .lo = 0x1D6DC, .hi = 0x1D6FA }, .{ .lo = 0x1D6FC, .hi = 0x1D714 }, .{ .lo = 0x1D716, .hi = 0x1D734 },
    .{ .lo = 0x1D736, .hi = 0x1D74E }, .{ .lo = 0x1D750, .hi = 0x1D76E }, .{ .lo = 0x1D770, .hi = 0x1D788 }, .{ .lo = 0x1D78A, .hi = 0x1D7A8 },
    .{ .lo = 0x1D7AA, .hi = 0x1D7C2 }, .{ .lo = 0x1D7C4, .hi = 0x1D7CB }, .{ .lo = 0x1DF00, .hi = 0x1DF1E }, .{ .lo = 0x1DF25, .hi = 0x1DF2A },
    .{ .lo = 0x1E030, .hi = 0x1E06D }, .{ .lo = 0x1E100, .hi = 0x1E12C }, .{ .lo = 0x1E137, .hi = 0x1E13D }, .{ .lo = 0x1E14E, .hi = 0x1E14E },
    .{ .lo = 0x1E290, .hi = 0x1E2AD }, .{ .lo = 0x1E2C0, .hi = 0x1E2EB }, .{ .lo = 0x1E4D0, .hi = 0x1E4EB }, .{ .lo = 0x1E7E0, .hi = 0x1E7E6 },
    .{ .lo = 0x1E7E8, .hi = 0x1E7EB }, .{ .lo = 0x1E7ED, .hi = 0x1E7EE }, .{ .lo = 0x1E7F0, .hi = 0x1E7FE }, .{ .lo = 0x1E800, .hi = 0x1E8C4 },
    .{ .lo = 0x1E900, .hi = 0x1E943 }, .{ .lo = 0x1E94B, .hi = 0x1E94B }, .{ .lo = 0x1EE00, .hi = 0x1EE03 }, .{ .lo = 0x1EE05, .hi = 0x1EE1F },
    .{ .lo = 0x1EE21, .hi = 0x1EE22 }, .{ .lo = 0x1EE24, .hi = 0x1EE24 }, .{ .lo = 0x1EE27, .hi = 0x1EE27 }, .{ .lo = 0x1EE29, .hi = 0x1EE32 },
    .{ .lo = 0x1EE34, .hi = 0x1EE37 }, .{ .lo = 0x1EE39, .hi = 0x1EE39 }, .{ .lo = 0x1EE3B, .hi = 0x1EE3B }, .{ .lo = 0x1EE42, .hi = 0x1EE42 },
    .{ .lo = 0x1EE47, .hi = 0x1EE47 }, .{ .lo = 0x1EE49, .hi = 0x1EE49 }, .{ .lo = 0x1EE4B, .hi = 0x1EE4B }, .{ .lo = 0x1EE4D, .hi = 0x1EE4F },
    .{ .lo = 0x1EE51, .hi = 0x1EE52 }, .{ .lo = 0x1EE54, .hi = 0x1EE54 }, .{ .lo = 0x1EE57, .hi = 0x1EE57 }, .{ .lo = 0x1EE59, .hi = 0x1EE59 },
    .{ .lo = 0x1EE5B, .hi = 0x1EE5B }, .{ .lo = 0x1EE5D, .hi = 0x1EE5D }, .{ .lo = 0x1EE5F, .hi = 0x1EE5F }, .{ .lo = 0x1EE61, .hi = 0x1EE62 },
    .{ .lo = 0x1EE64, .hi = 0x1EE64 }, .{ .lo = 0x1EE67, .hi = 0x1EE6A }, .{ .lo = 0x1EE6C, .hi = 0x1EE72 }, .{ .lo = 0x1EE74, .hi = 0x1EE77 },
    .{ .lo = 0x1EE79, .hi = 0x1EE7C }, .{ .lo = 0x1EE7E, .hi = 0x1EE7E }, .{ .lo = 0x1EE80, .hi = 0x1EE89 }, .{ .lo = 0x1EE8B, .hi = 0x1EE9B },
    .{ .lo = 0x1EEA1, .hi = 0x1EEA3 }, .{ .lo = 0x1EEA5, .hi = 0x1EEA9 }, .{ .lo = 0x1EEAB, .hi = 0x1EEBB }, .{ .lo = 0x20000, .hi = 0x2A6DF },
    .{ .lo = 0x2A700, .hi = 0x2B739 }, .{ .lo = 0x2B740, .hi = 0x2B81D }, .{ .lo = 0x2B820, .hi = 0x2CEA1 }, .{ .lo = 0x2CEB0, .hi = 0x2EBE0 },
    .{ .lo = 0x2EBF0, .hi = 0x2EE5D }, .{ .lo = 0x2F800, .hi = 0x2FA1D }, .{ .lo = 0x30000, .hi = 0x3134A }, .{ .lo = 0x31350, .hi = 0x323AF },
};
const number_ranges = [_]Range{
    .{ .lo = 0x30, .hi = 0x39 },       .{ .lo = 0xB2, .hi = 0xB3 },       .{ .lo = 0xB9, .hi = 0xB9 },       .{ .lo = 0xBC, .hi = 0xBE },
    .{ .lo = 0x660, .hi = 0x669 },     .{ .lo = 0x6F0, .hi = 0x6F9 },     .{ .lo = 0x7C0, .hi = 0x7C9 },     .{ .lo = 0x966, .hi = 0x96F },
    .{ .lo = 0x9E6, .hi = 0x9EF },     .{ .lo = 0x9F4, .hi = 0x9F9 },     .{ .lo = 0xA66, .hi = 0xA6F },     .{ .lo = 0xAE6, .hi = 0xAEF },
    .{ .lo = 0xB66, .hi = 0xB6F },     .{ .lo = 0xB72, .hi = 0xB77 },     .{ .lo = 0xBE6, .hi = 0xBF2 },     .{ .lo = 0xC66, .hi = 0xC6F },
    .{ .lo = 0xC78, .hi = 0xC7E },     .{ .lo = 0xCE6, .hi = 0xCEF },     .{ .lo = 0xD58, .hi = 0xD5E },     .{ .lo = 0xD66, .hi = 0xD78 },
    .{ .lo = 0xDE6, .hi = 0xDEF },     .{ .lo = 0xE50, .hi = 0xE59 },     .{ .lo = 0xED0, .hi = 0xED9 },     .{ .lo = 0xF20, .hi = 0xF33 },
    .{ .lo = 0x1040, .hi = 0x1049 },   .{ .lo = 0x1090, .hi = 0x1099 },   .{ .lo = 0x1369, .hi = 0x137C },   .{ .lo = 0x16EE, .hi = 0x16F0 },
    .{ .lo = 0x17E0, .hi = 0x17E9 },   .{ .lo = 0x17F0, .hi = 0x17F9 },   .{ .lo = 0x1810, .hi = 0x1819 },   .{ .lo = 0x1946, .hi = 0x194F },
    .{ .lo = 0x19D0, .hi = 0x19DA },   .{ .lo = 0x1A80, .hi = 0x1A89 },   .{ .lo = 0x1A90, .hi = 0x1A99 },   .{ .lo = 0x1B50, .hi = 0x1B59 },
    .{ .lo = 0x1BB0, .hi = 0x1BB9 },   .{ .lo = 0x1C40, .hi = 0x1C49 },   .{ .lo = 0x1C50, .hi = 0x1C59 },   .{ .lo = 0x2070, .hi = 0x2070 },
    .{ .lo = 0x2074, .hi = 0x2079 },   .{ .lo = 0x2080, .hi = 0x2089 },   .{ .lo = 0x2150, .hi = 0x2182 },   .{ .lo = 0x2185, .hi = 0x2189 },
    .{ .lo = 0x2460, .hi = 0x249B },   .{ .lo = 0x24EA, .hi = 0x24FF },   .{ .lo = 0x2776, .hi = 0x2793 },   .{ .lo = 0x2CFD, .hi = 0x2CFD },
    .{ .lo = 0x3007, .hi = 0x3007 },   .{ .lo = 0x3021, .hi = 0x3029 },   .{ .lo = 0x3038, .hi = 0x303A },   .{ .lo = 0x3192, .hi = 0x3195 },
    .{ .lo = 0x3220, .hi = 0x3229 },   .{ .lo = 0x3248, .hi = 0x324F },   .{ .lo = 0x3251, .hi = 0x325F },   .{ .lo = 0x3280, .hi = 0x3289 },
    .{ .lo = 0x32B1, .hi = 0x32BF },   .{ .lo = 0xA620, .hi = 0xA629 },   .{ .lo = 0xA6E6, .hi = 0xA6EF },   .{ .lo = 0xA830, .hi = 0xA835 },
    .{ .lo = 0xA8D0, .hi = 0xA8D9 },   .{ .lo = 0xA900, .hi = 0xA909 },   .{ .lo = 0xA9D0, .hi = 0xA9D9 },   .{ .lo = 0xA9F0, .hi = 0xA9F9 },
    .{ .lo = 0xAA50, .hi = 0xAA59 },   .{ .lo = 0xABF0, .hi = 0xABF9 },   .{ .lo = 0xFF10, .hi = 0xFF19 },   .{ .lo = 0x10107, .hi = 0x10133 },
    .{ .lo = 0x10140, .hi = 0x10178 }, .{ .lo = 0x1018A, .hi = 0x1018B }, .{ .lo = 0x102E1, .hi = 0x102FB }, .{ .lo = 0x10320, .hi = 0x10323 },
    .{ .lo = 0x10341, .hi = 0x10341 }, .{ .lo = 0x1034A, .hi = 0x1034A }, .{ .lo = 0x103D1, .hi = 0x103D5 }, .{ .lo = 0x104A0, .hi = 0x104A9 },
    .{ .lo = 0x10858, .hi = 0x1085F }, .{ .lo = 0x10879, .hi = 0x1087F }, .{ .lo = 0x108A7, .hi = 0x108AF }, .{ .lo = 0x108FB, .hi = 0x108FF },
    .{ .lo = 0x10916, .hi = 0x1091B }, .{ .lo = 0x109BC, .hi = 0x109BD }, .{ .lo = 0x109C0, .hi = 0x109CF }, .{ .lo = 0x109D2, .hi = 0x109FF },
    .{ .lo = 0x10A40, .hi = 0x10A48 }, .{ .lo = 0x10A7D, .hi = 0x10A7E }, .{ .lo = 0x10A9D, .hi = 0x10A9F }, .{ .lo = 0x10AEB, .hi = 0x10AEF },
    .{ .lo = 0x10B58, .hi = 0x10B5F }, .{ .lo = 0x10B78, .hi = 0x10B7F }, .{ .lo = 0x10BA9, .hi = 0x10BAF }, .{ .lo = 0x10CFA, .hi = 0x10CFF },
    .{ .lo = 0x10D30, .hi = 0x10D39 }, .{ .lo = 0x10E60, .hi = 0x10E7E }, .{ .lo = 0x10F1D, .hi = 0x10F26 }, .{ .lo = 0x10F51, .hi = 0x10F54 },
    .{ .lo = 0x10FC5, .hi = 0x10FCB }, .{ .lo = 0x11052, .hi = 0x1106F }, .{ .lo = 0x110F0, .hi = 0x110F9 }, .{ .lo = 0x11136, .hi = 0x1113F },
    .{ .lo = 0x111D0, .hi = 0x111D9 }, .{ .lo = 0x111E1, .hi = 0x111F4 }, .{ .lo = 0x112F0, .hi = 0x112F9 }, .{ .lo = 0x11450, .hi = 0x11459 },
    .{ .lo = 0x114D0, .hi = 0x114D9 }, .{ .lo = 0x11650, .hi = 0x11659 }, .{ .lo = 0x116C0, .hi = 0x116C9 }, .{ .lo = 0x11730, .hi = 0x1173B },
    .{ .lo = 0x118E0, .hi = 0x118F2 }, .{ .lo = 0x11950, .hi = 0x11959 }, .{ .lo = 0x11C50, .hi = 0x11C6C }, .{ .lo = 0x11D50, .hi = 0x11D59 },
    .{ .lo = 0x11DA0, .hi = 0x11DA9 }, .{ .lo = 0x11F50, .hi = 0x11F59 }, .{ .lo = 0x11FC0, .hi = 0x11FD4 }, .{ .lo = 0x12400, .hi = 0x1246E },
    .{ .lo = 0x16A60, .hi = 0x16A69 }, .{ .lo = 0x16AC0, .hi = 0x16AC9 }, .{ .lo = 0x16B50, .hi = 0x16B59 }, .{ .lo = 0x16B5B, .hi = 0x16B61 },
    .{ .lo = 0x16E80, .hi = 0x16E96 }, .{ .lo = 0x1D2C0, .hi = 0x1D2D3 }, .{ .lo = 0x1D2E0, .hi = 0x1D2F3 }, .{ .lo = 0x1D360, .hi = 0x1D378 },
    .{ .lo = 0x1D7CE, .hi = 0x1D7FF }, .{ .lo = 0x1E140, .hi = 0x1E149 }, .{ .lo = 0x1E2F0, .hi = 0x1E2F9 }, .{ .lo = 0x1E4F0, .hi = 0x1E4F9 },
    .{ .lo = 0x1E8C7, .hi = 0x1E8CF }, .{ .lo = 0x1E950, .hi = 0x1E959 }, .{ .lo = 0x1EC71, .hi = 0x1ECAB }, .{ .lo = 0x1ECAD, .hi = 0x1ECAF },
    .{ .lo = 0x1ECB1, .hi = 0x1ECB4 }, .{ .lo = 0x1ED01, .hi = 0x1ED2D }, .{ .lo = 0x1ED2F, .hi = 0x1ED3D }, .{ .lo = 0x1F100, .hi = 0x1F10C },
    .{ .lo = 0x1FBF0, .hi = 0x1FBF9 },
};
