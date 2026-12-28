# minimind.zig

[minimind](https://github.com/jingyaogong/minimind)是特别好的适合学习的小模型，PyTorch也是特别好的深度学习框架，Python是特别简洁的适合深度学习的语言。但是为了简单，Python和PyTorch都做了不少封装，从代码中不易看到底层实现细节。比如底层内存是怎么分布的？grad是怎么存储的？Tensor.expand和Tensor.reshape会不会修改底层内存布局？

karpathy的[llama2.c](https://github.com/karpathy/llama2.c)对学习推理引擎特别友好，一个C文件，包含了所有推理相关的代码。我希望有个类似的学习训练框架的简单项目，直接从底层写起，不要PyTorch那么多封装，所有训练代码就在一个文件中，没有依赖，一眼就能看到训练是什么样子的。

## 单文件实现：`train.zig`

`train.zig` 使用 Zig 标准库从零实现 MiniMind 的完整训练链路（不需要 Python、PyTorch 或其他第三方库），参考 `../minimind/minimind` 的模型与训练脚本，支持：

| 模式 | 说明 |
| --- | --- |
| `pretrain` | 预训练（CE loss） |
| `sft` | 监督微调（MiniMind chat template + assistant mask） |
| `lora` | LoRA 微调（冻结基座，只训练 LoRA 的 A/B 矩阵） |
| `dpo` | Direct Preference Optimization（参考模型 + 策略模型） |
| `grpo`（别名 `rl`） | GRPO / CISPO（RLAIF 类 RL，按组归一化 advantage、KL 惩罚） |
| `ppo` | PPO（Actor + Critic + GAE + minibatch 更新） |
| `agent` | Agentic RL（多轮 tool call rollout、模拟工具执行、GT 验证与规则奖励、GRPO/CISPO 更新） |
| `distill` | 知识蒸馏（学生 CE + 教师 logits 的 KL 散度，支持不同隐藏层/层数/MoE 配置） |
| `tokenizer` | 从 JSONL 语料训练 ByteLevel BPE tokenizer，输出 `tokenizer.json` 和 `tokenizer_config.json` |

所有模式共用同一套模型与手写前向/反向实现：

- **Tokenizer**：读取 `tokenizer.json`，ByteLevel BPE（GPT-2 预切分正则、Unicode 字符分类、特殊 token），编码/解码与 HuggingFace tokenizer 对齐；`train_tokenizer` 模式可从语料训练新的 ByteLevel BPE 词表并生成 MiniMind 特殊 token 与 chat template 配置。
- **模型**：`RMSNorm`、`RoPE`、GQA、`SwiGLU` MLP、tied lm_head / embedding；支持 dense 与 MoE（`--use_moe 1`，top-1 router + experts + straight-through top1 权重 + router aux loss，与 `MOEFeedForward` 对齐）。
- **LoRA**：按参考 `model_lora.py` 的规则，对 `in_features == out_features` 的线性层（默认 MiniMind 为每层的 `q_proj`、`o_proj`，当 `num_key_value_heads == num_attention_heads` 时也包含 `k_proj`/`v_proj`）加低秩分支 `B(A(x)) * scaling`，A 正态初始化、B 零初始化；基座参数冻结。
- **前向 / 反向**：全部手写。权重使用 PyTorch 的 `[out_dim, in_dim]` 行主序 float32 布局；梯度、激活缓存和反向公式都显式展开，便于对照学习。LoRA 只计算并更新 LoRA 参数的梯度。
- **优化器**：AdamW（decoupled weight decay）、全局梯度裁剪、cosine 学习率（pretrain/sft/lora/dpo 带 warmup 的 `get_lr`；grpo/ppo 使用 `CosineAnnealingLR` 等价公式）。
- **数据**：mmap 读取 JSONL，按行索引、随机打乱；`--max_samples` 只取前 N 条，方便快速验证。
- **RL rollout**：在当前策略模型上做温度/top-k/top-p 采样生成，同时记录 old log-probs；奖励使用参考脚本中的 rule-based 项（回复长度、`</think>` 思考长度/数量、重复惩罚），不依赖外部 `internlm2-1_8b-reward` 模型；GRPO/PPO 共用。Agent 模式额外支持：解析 `<tool_call>`、执行参考脚本的模拟工具（数学、单位换算、天气、时间、汇率、翻译）、多轮 tool response 拼回上下文、GT 数字/字符串验证和 tool 对齐奖励。
- **蒸馏**：`--mode distill` 支持学生/教师独立配置（`--student_hidden_size` / `--teacher_hidden_size` / `--student_num_layers` / `--teacher_num_layers` / `--student_use_moe` / `--teacher_use_moe`），损失为 `alpha * CE + (1 - alpha) * T^2 * KL(teacher || student)`，教师模型只做前向，学生模型用已有手写反向与 AdamW 更新。
- **Tokenizer 训练**：`--mode tokenizer` 从 JSONL 的 `text` 或 `conversations` 字段提取文本，训练 ByteLevel BPE，按参考脚本的 21 个基础特殊 token + 6 个工具/思考 token + buffer token 生成词表和合并表，写出 `tokenizer.json` 与 `tokenizer_config.json`（chat_template 复用默认 `model/tokenizer_config.json` 中的模板）。BPE 频率并列时使用确定性 tie-break，生成结果可被 HF `tokenizers` / `AutoTokenizer` 和本程序加载；完整语料上训练 6400 词表较占内存，建议先用 `--max_samples` 验证流程。
- **并行**：手写线程池 + SIMD GEMM（AVX2/AVX-512 由编译器生成），`--threads` 控制线程数；多线程与单线程结果逐位一致。
- **Checkpoint**：默认 float32 二进制格式，支持模型权重、优化器状态、epoch/step 断点续训；MoE 权重文件名带 `_moe` 后缀；LoRA 保存 LoRA 专用文件（`MML1`/`MMLR`）；PPO 续训保存 actor + critic + 两者优化器（`MMPR`）。

当前未包含：SGLang 远端 rollout、DDP 多卡、混合精度 GPU 训练、外部 `internlm2-1_8b-reward` 奖励模型、PyTorch `.pth` 权重互操作、推理/服务/模型转换脚本；LoRA 只实现到默认模型的 attention 方阵投影（与参考 `apply_lora` 的方阵条件一致），未对非方阵 MLP / MoE expert 加 LoRA；MoE 只实现默认的 `num_experts_per_tok=1`。Agent RL 与蒸馏保留参考实现的核心算法和规则，reward model 打分、DistributedDataParallel 等工程能力未移植。

> 需要 Zig 0.17.0（已在 0.17.0 上验证）。CPU float32 计算，默认模型 63.9M 参数的 RL 生成/训练在 CPU 上会较慢，建议先用小模型 + 短 `--max_gen_len` 验证流程。

## 数据与 Tokenizer 位置

已把参考项目的训练数据和 tokenizer 复制到本项目：

- Tokenizer：`model/tokenizer.json`、`model/tokenizer_config.json`
- 数据集：`dataset/`
  - `pretrain_t2t_mini.jsonl`、`sft_t2t_mini.jsonl`（默认）
  - `pretrain_t2t.jsonl`、`sft_t2t.jsonl`（完整版）
  - `lora_identity.jsonl`、`lora_medical.jsonl`、`lora_exam.jsonl`
  - `dpo.jsonl`
  - `rlaif.jsonl`
  - `agent_rl.jsonl`、`agent_rl_math.jsonl`（Agentic RL，`--mode agent` 默认使用 `agent_rl.jsonl`）

## 编译

```bash
zig build-exe train.zig -O ReleaseFast -femit-bin=train
./train --help
```

## 快速验证（小模型）

```bash
# 预训练
./train --mode pretrain \
  --max_samples 32 --max_seq_len 32 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 4 --accumulation_steps 2 \
  --epochs 5 --learning_rate 0.002 --save_dir out_tiny

# SFT
./train --mode sft \
  --max_samples 16 --max_seq_len 128 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 2 --epochs 3 --learning_rate 0.0002 \
  --save_dir out_sft_tiny

# LoRA（基座权重可用 --from_weight 指定，也可随机初始化）
./train --mode lora --lora_name lora_test \
  --max_samples 16 --max_seq_len 128 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 2 --epochs 3 --learning_rate 0.0002 \
  --save_dir out_lora_tiny

# DPO
./train --mode dpo \
  --max_samples 8 --max_seq_len 128 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 2 --epochs 1 --learning_rate 0.0001 \
  --save_dir out_dpo_tiny

# GRPO（RLAIF）
./train --mode grpo \
  --max_samples 4 --max_seq_len 64 --max_gen_len 16 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 1 --num_generations 4 --epochs 1 --learning_rate 0.0001 \
  --save_dir out_grpo_tiny

# PPO
./train --mode ppo \
  --max_samples 4 --max_seq_len 64 --max_gen_len 16 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 1 --mini_batch_size 1 --ppo_update_iters 2 \
  --epochs 1 --learning_rate 0.0001 --critic_learning_rate 0.0002 \
  --save_dir out_ppo_tiny

# Agentic RL（多轮工具调用；tiny 模型通常只会触发无工具奖励分支，用于跑通流程）
./train --mode agent --data_path dataset/agent_rl_math.jsonl \
  --max_samples 2 --max_seq_len 64 --max_gen_len 16 --max_total_len 512 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --batch_size 1 --num_generations 2 --epochs 1 --learning_rate 0.0001 \
  --thinking_ratio 0.0 --save_dir out_agent_tiny

# 蒸馏（学生/教师同构可省略对应的 *_hidden_size / *_num_layers；示例用随机教师）
./train --mode distill \
  --max_samples 4 --max_seq_len 64 \
  --hidden_size 64 --num_hidden_layers 2 \
  --num_attention_heads 4 --num_key_value_heads 2 \
  --student_use_moe 0 --teacher_use_moe 0 \
  --batch_size 2 --epochs 1 --learning_rate 0.0002 \
  --alpha 0.5 --temperature 1.5 --save_dir out_distill_tiny

# 训练 tokenizer（快速演示用小词表；默认 6400 词表在完整语料上较慢）
./train --mode tokenizer --data_path dataset/sft_t2t_mini.jsonl \
  --max_samples 200 --tokenizer_vocab_size 400 \
  --tokenizer_out out_tokenizer_tiny
```

## 按 MiniMind 默认配置训练

默认参数与参考脚本一致（pretrain：`batch_size=32, accumulation_steps=8, lr=5e-4, max_seq_len=340, epochs=2`；sft：`batch_size=16, accumulation_steps=1, lr=1e-5, max_seq_len=768, epochs=2`）：

```bash
# 预训练（dense；加 --use_moe 1 训练 MoE）
./train --mode pretrain --save_dir out --save_weight pretrain

# 基于预训练权重做 SFT
./train --mode sft \
  --from_weight out/pretrain_768.bin \
  --save_dir out --save_weight full_sft

# MoE 预训练（默认 4 experts，moe_intermediate_size=intermediate_size）
./train --mode pretrain --use_moe 1 --save_dir out --save_weight pretrain_moe
# 产物：out/pretrain_moe_768_moe.bin

# LoRA 微调（默认数据 lora_medical.jsonl，默认秩 16）
./train --mode lora --from_weight out/full_sft_768.bin \
  --lora_name lora_medical --save_dir out

# DPO（默认数据 dpo.jsonl、beta=0.15、lr=4e-8）
./train --mode dpo --from_weight out/full_sft_768.bin \
  --save_dir out --save_weight dpo

# GRPO（默认数据 rlaif.jsonl、num_generations=6、loss_type=cispo）
./train --mode grpo --from_weight out/full_sft_768.bin \
  --save_dir out --save_weight grpo

# PPO（Actor + Critic；默认数据 rlaif.jsonl）
./train --mode ppo --from_weight out/full_sft_768.bin \
  --save_dir out --save_weight ppo_actor

# Agentic RL（默认数据 agent_rl.jsonl；可用 --data_path 指向 agent_rl_math.jsonl）
./train --mode agent --from_weight out/full_sft_768.bin \
  --save_dir out --save_weight agent

# 蒸馏（默认 student dense / teacher MoE，可分别指定教师/学生权重）
./train --mode distill \
  --from_student_weight out/full_sft_768.bin \
  --from_teacher_weight out/full_sft_768_moe.bin \
  --student_use_moe 0 --teacher_use_moe 1 \
  --save_dir out --save_weight full_dist

# 训练 tokenizer（参考 train_tokenizer.py 的 6400 词表 / 36 个特殊 token）
./train --mode tokenizer --data_path dataset/sft_t2t_mini.jsonl \
  --tokenizer_out model_learn_tokenizer
```

蒸馏和 Agent RL 也支持 `--from_resume 1`，使用与对应模式相同的 `<save_weight>_<hidden>[_moe]_resume.bin` 格式。Tokenizer 训练的输出目录包含 `tokenizer.json` 和 `tokenizer_config.json`，可直接用 `--tokenizer_path <dir>/tokenizer.json` 加载。

`--from_resume 1` 自动读取 `<save_dir>/<save_weight>_<hidden>[_moe]_resume.bin`（LoRA 为 `<lora_name>_<hidden>[_moe]_resume.bin`），恢复参数、优化器状态和 epoch/step 继续训练；PPO 会同时恢复 actor 与 critic。

常用参数：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--mode` | `pretrain` / `sft` / `lora` / `dpo` / `grpo`(=`rl`) / `ppo` / `agent` / `distill` / `tokenizer` | `pretrain` |
| `--tokenizer_path` | tokenizer 路径 | `model/tokenizer.json` |
| `--data_path` | 训练 JSONL | 按模式指向 `dataset/` 下对应文件 |
| `--hidden_size` / `--num_hidden_layers` | 模型规模 | `768` / `8` |
| `--num_attention_heads` / `--num_key_value_heads` | GQA 头数 | `8` / `4` |
| `--intermediate_size` | 稠密 MLP 中间维度 | `ceil(hidden*pi/64)*64 = 2432` |
| `--use_moe` / `--num_experts` / `--moe_intermediate_size` | MoE 开关 / 专家数 / 专家 MLP 维度 | `0` / `4` / `intermediate_size` |
| `--lora_rank` / `--lora_alpha` / `--lora_name` / `--from_lora` | LoRA 配置与加载 | `16` / `rank` / `lora_medical` / `none` |
| `--beta` | DPO beta / GRPO KL beta | `0.15` (dpo) / `0.1` (grpo) |
| `--max_seq_len` | 训练序列长度（RL 为 prompt 最大长度） | 按模式（pretrain 340 / sft 768 / dpo 1024 等） |
| `--max_gen_len` / `--num_generations` / `--temperature` / `--top_k` / `--top_p` | RL 生成参数；`--temperature` 在 `distill` 模式下作为 KD 温度 | `1024` / `6` / `0.8` / `50` / `0.85` |
| `--max_total_len` | Agent RL 训练序列最终长度上界（同时决定 Agent Cache 的最大长度） | `2500` |
| `--loss_type` / `--epsilon` / `--epsilon_high` | GRPO / CISPO 选项 | `cispo` / `0.2` / `5.0` |
| `--thinking_ratio` | RLAIF prompt 打开 `<think>` 的概率 | `0.9` |
| `--clip_epsilon` / `--vf_coef` / `--kl_coef` / `--gamma` / `--lam` / `--cliprange_value` | PPO 超参 | `0.2` / `0.5` / `0.02` / `1.0` / `0.95` / `0.2` |
| `--ppo_update_iters` / `--mini_batch_size` / `--early_stop_kl` | PPO 更新配置 | `2` / `2` / `0.25` |
| `--batch_size` / `--accumulation_steps` / `--learning_rate` / `--warmup_ratio` / `--grad_clip` | 训练配置 | 按模式 |
| `--max_samples` / `--threads` / `--seed` | 数据上限 / 线程数 / 随机种子 | `0` / CPU 核数 / `42` |
| `--from_weight` / `--from_resume` | 加载 `.bin` 权重 / 自动续训 | `none` / `0` |
| `--from_student_weight` / `--from_teacher_weight` | 蒸馏学生/教师权重路径 | `none` / `none` |
| `--student_hidden_size` / `--student_num_layers` / `--student_use_moe` | 学生配置（hidden/layers 为 0 时沿用 `--hidden_size` / `--num_hidden_layers`） | `0` / `0` / `0` |
| `--teacher_hidden_size` / `--teacher_num_layers` / `--teacher_use_moe` | 教师配置（hidden/layers 为 0 时沿用学生配置） | `0` / `0` / `1` |
| `--alpha` | 蒸馏损失权重 `alpha*CE + (1-alpha)*KL` | `0.5` |
| `--tokenizer_out` / `--tokenizer_vocab_size` / `--tokenizer_special_tokens` | Tokenizer 训练输出目录 / 词表大小 / 特殊 token 数 | `model_learn_tokenizer` / `6400` / `36` |
| `--sft_system_ratio` / `--sft_remove_think_ratio` | SFT/RL prompt 预处理随机比例 | `0.2` / `0.2` |

## 代码阅读顺序（`train.zig` 内部）

1. `Tokenizer`：ByteLevel BPE 加载、`pretokenizeRange`、`bpePiece`、`decodeInto`；`BpeTrainer` / `runTokenizerTrain` 负责从 JSONL 训练并导出 tokenizer。
2. `gemmNT` / `gemmNN` / `gemmTN`：前向、反向对输入、反向对权重三个矩阵乘内核（带 `scale` 支持 LoRA / 梯度缩放）。
3. `ModelView` / `Model` / `Lora` / `LoraView`：dense 与 MoE 参数布局、初始化、`cloneForRef` / `cloneForTrain` / `initParamsOnly` / `initInference`；`ModelView` 是参数/梯度视图，`LoraView` 是 LoRA 参数/梯度/Adam 视图。
4. `moeForward` / `moeBackward`：top-1 路由、expert 前反向、straight-through top1 权重梯度与 aux loss（注意参考实现中 top1 使用 `gate(x.detach())`，只向 router 权重传梯度，不向 router 输入传）。
5. `Cache`：统一保存前向激活（按层）与反向激活梯度（全局复用）；`forwardBackbone` / `forwardModel` / `backwardModel` 在其中读写；前向临时缓冲（`q_rope`、`k_rope`、`attn_p`、`ln1`、`ln2`、`act`）在反向时按需重算，避免按层保存。`ceAndDistillLossAndGrad` / `forwardBackwardDistill` 供蒸馏使用。
6. `Critic` + `criticForward` / `criticBackward`：PPO critic（复用 backbone + 二次 RMSNorm + value head）。
7. `adamwUpdate` / `adamwStep` / `adamwStepLora` / `adamwStepCritic`：优化器。
8. `writeModelFile` / `writeResumeFile` / `writeLoraFile` / `writeLoraResumeFile` / `writePpoResumeFile`：checkpoint（88 字节小端头部 + 扁平 float32 参数）。
9. `buildPrompt` / `prepareDpoPair` / `prepareRlaifPromptTokens` / `generateSequence` / `computeRuleReward`：数据预处理与 RL rollout/奖励。
10. `agentParseSample` / `buildAgentPrompt` / `agentParseToolCalls` / `agentExecuteTool` / `agentComputeReward` / `rolloutAgentSingle`：Agent RL 的多轮工具调用与奖励。
11. `runTrain` / `runGRPO` / `runPPO` / `runAgent` / `runDistill` / `runTokenizerTrain`：各模式训练循环、日志与保存。

## 验证说明

本实现已与 PyTorch 参考实现逐项对照验证：

- Tokenizer：真实预训练数据样本上与 HuggingFace `tokenizers` 输出逐 token 一致；`decode` 与 `skip_special_tokens=True` 一致。
- 前向 loss：dense pretrain、SFT、MoE pretrain（含 aux loss）与 PyTorch 参考模型一致。
- 反向梯度与单步更新：dense、MoE（straight-through + aux）、LoRA（冻结基座，`scaling=alpha/rank`）、DPO 与 PyTorch 参考单步 AdamW 后权重在 float32 数值误差内一致（绝大多数参数逐位一致，极少数接近 0 的梯度因 Adam eps 放大有 ~1e-4 量级差异）。
- 数据预处理：SFT chat template / assistant loss mask 与参考 `SFTDataset` 一致；DPO chosen/rejected prompt 与 mask 一致；RLAIF prompt 与参考一致。
- RL rule reward：长度/思考/重复惩罚结果与参考 `calculate_rewards` 的 rule 部分一致。
- 训练流程：真实数据小模型 pretrain/SFT/LoRA/DPO/GRPO/PPO 均能正常运行，pretrain/SFT loss 正常下降；断点续训（含 LoRA/PPO）可恢复并继续训练；多线程与单线程结果逐位一致。

说明：RL 的 reward model 部分（参考项目中的 `internlm2-1_8b-reward`）未包含在本仓库中，因此当前 GRPO/PPO/Agent RL 使用参考实现的 rule-based reward 项（Agent 模式额外包含工具调用、GT 验证和模拟工具执行）；如果需要接入外部 reward model 可以在此基础上扩展。完整 64M 模型的 RL 生成/训练在 CPU 上会非常慢，验证以 tiny 配置为主。

新增模式的验证范围：`tokenizer` 模式的小词表输出已能被 HuggingFace `tokenizers`/`AutoTokenizer` 正常加载与解码；`agent` 模式的 tiny 训练循环、工具解析/执行/GT 奖励已做本地单元测试与 smoke test；`distill` 模式已跑通同构/异构权重加载与 CE+KL 训练。Agent RL 的外部 reward model、SGLang rollout、DDP 以及蒸馏的 DDP/混合精度未移植；Agent 模式采用逐序列前向，性能与批量 GPU 实现存在差异。
