# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

GrandLine_LLM 是一个从零手写的 LLM 项目（约 0.25B 参数），实现了类 Qwen3 Dense 架构与 DeepSeek 风格 MoE 架构，以及完整训练管线：BBPE 分词器训练 → 预训练（单卡 / DDP / FSDP2）→ SFT 与 CoT 蒸馏 → GRPO 强化学习对齐 → 评测。文档、注释与日志均为中文。

## 常用命令

项目没有测试套件和 linter；验证靠启动训练并检查日志，以及用 `eval.py` 推理。

训练脚本设计为在 `train/` 目录下运行（默认参数是相对路径，如 `../tokenizer_15k`、`../model_weight`、`../benchmark/...`）。`scripts/run_pretrain_demo.sh` 内部已处理 `cd`，应在仓库根目录运行。

```bash
# 教学友好预训练启动脚本（默认单卡）
bash scripts/run_pretrain_demo.sh
NPROC_PER_NODE=2 bash scripts/run_pretrain_demo.sh
ARCHITECTURE_TYPE=moe bash scripts/run_pretrain_demo.sh
ATTN_GATE_TYPE=head ENABLE_GATE_MONITOR=1 bash scripts/run_pretrain_demo.sh

# 直接预训练（在 train/ 目录下）
torchrun --nproc_per_node=4 pretrain_ddp.py --data_path YOUR_PRETRAIN_DATA_PATH
python pretrain_ddp.py --data_path YOUR_PRETRAIN_DATA_PATH          # 单进程
torchrun --nproc_per_node=4 pretrain_fsdp.py --data_path ...       # FSDP2 版本
python pretrain_single.py --data_path ...                           # 单卡基线

# SFT / CoT 蒸馏（eval_bench 0 可关闭 mini_bench judge 调用）
python train_sft.py --from_weight ../model_weight/dense/pretrain_768.pth --data_path YOUR_SFT_DATA_PATH --judge_model deepseek-chat
python train_sft.py --from_weight ... --data_path YOUR_COT_DATA_PATH --eval_bench 0

# GRPO（需要在 .env 配置 DEEPSEEK_API_KEY 或传 --judge_api_key）
python train_grpo.py --sft_model_path ../model_weight/dense/thinking_distill_768.pth --data_path YOUR_GRPO_DATA_PATH --judge_model deepseek-chat

# 交互式推理（仓库根目录）
python eval.py --model_path model_weight/dense/grpo_768.pth

# 参数量估算器（仓库根目录）
python -m llm_profiler.main llm_profiler/llm_config.json
python -m llm_profiler.main llm_profiler/llm_config_moe.json
```

所有训练脚本都支持 `--architecture_type {dense,moe}`（默认 `dense`）切换模型，以及 `--attn_gate_type {none,token,head,channel}`、`--enable_gate_monitor 0|1`、`--from_resume 0|1`、`--use_swanlab 0|1`、`--use_compile 0|1`、`--eval_bench 0|1`。完整参数用 `python <script>.py --help` 查看。配置放在 `.env`（从 `.env.example` 复制）：`DEEPSEEK_API_KEY` 用于 judge/评测，`SWANLAB_API_KEY` 可选。

预训练数据预处理（`dataset/preprocess_data.py`）把 JSONL `{"text": ...}` 转成 int16 的扁平 `.bin` + `.meta` 文件，按固定 `seq_len` 切块（无 padding）。

## 环境配置与验收

### 环境准备
直接复用当前 Python 环境，不新建虚拟环境；后续命令使用同一个 `python` / `pip`。建议先固定两个环境变量（demo 脚本内部已设置）：

```bash
export OMP_NUM_THREADS=1                                    # 避免 libgomp: Invalid value for environment variable OMP_NUM_THREADS
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # 减少 CUDA 显存碎片
pip install -r requirements.txt
# 外网慢时：python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
# 部分集群环境需要先 source /etc/network_turbo 走代理
```

### 获取预训练数据
远端数据集为 ModelScope 上的 `Harris/SpongeBobPRO`。不要整仓下载，只需两个文件并规范化为脚本默认文件名 `data/pretrain_data/spongebob_pretrain_512.bin/.meta`（`scripts/run_pretrain_demo.sh` 的 `DATA_BIN` 默认值即此路径）：

```bash
mkdir -p data/pretrain_data
modelscope download --dataset Harris/SpongeBobPRO --local_dir data/pretrain_data \
  SpongeBobPRO_pretrain_512_final.bin SpongeBobPRO_pretrain_512_final.meta
cp -f data/pretrain_data/SpongeBobPRO_pretrain_512_final.bin  data/pretrain_data/spongebob_pretrain_512.bin
cp -f data/pretrain_data/SpongeBobPRO_pretrain_512_final.meta data/pretrain_data/spongebob_pretrain_512.meta
```

### 冒烟测试（smoke test）
`train/pretrain_ddp.py` 是预训练主入口（`scripts/run_pretrain_demo.sh` 只是教学脚本，不是排障主入口）。验收标准是**看到训练开始打印 step**，不需要跑完一个 epoch；`--batch_size` 是**每卡** batch（默认 128 在 87M 模型上可能 OOM，验收建议单卡 8、双卡每卡 4，全局 batch = 每卡 batch × 进程数）。以下命令在仓库根目录执行，关闭 swanlab / compile / benchmark 以最快验证环境：

```bash
# 单卡
python train/pretrain_ddp.py --device cuda:0 \
  --data_path data/pretrain_data/spongebob_pretrain_512.bin --save_dir pretrain_out/verify_single \
  --epochs 1 --batch_size 8 --head_size 64 --learning_rate 1e-3 --log_interval 1 \
  --from_weight none --from_resume 0 --use_swanlab 0 --use_compile 0 --eval_bench 0

# 双卡 DDP（需至少 2 张可见 GPU；全局 batch = 4 × 2 = 8）
torchrun --standalone --nnodes 1 --nproc_per_node 2 --master_port 29500 train/pretrain_ddp.py \
  --data_path data/pretrain_data/spongebob_pretrain_512.bin --save_dir pretrain_out/verify_ddp2 \
  --epochs 1 --batch_size 4 --head_size 64 --learning_rate 1e-3 --log_interval 1 \
  --from_weight none --from_resume 0 --use_swanlab 0 --use_compile 0 --eval_bench 0
```

成功标志：日志出现 `Starting training:` 并开始打印 `Epoch:[...]`；双卡时两个 rank 均正常启动且无分布式初始化错误。看到后即可手动停止。

`scripts/run_pretrain_demo.sh` 可通过环境变量覆盖超参，如 `ARCHITECTURE_TYPE=moe MOE_INTERMEDIATE_SIZE=256 N_ROUTED_EXPERTS=8 NUM_EXPERTS_PER_TOK=2 bash scripts/run_pretrain_demo.sh`、`HIDDEN_SIZE=768 NUM_ATTENTION_HEADS=12 HEAD_SIZE=64 bash scripts/run_pretrain_demo.sh`、`DEVICE=cpu` 等（完整列表见脚本顶部注释）。

### 常见问题
- `libgomp: Invalid value for environment variable OMP_NUM_THREADS` → `export OMP_NUM_THREADS=1` 后重试。
- `ModuleNotFoundError` → 依赖没装进当前 `python` 对应环境。
- `modelscope: command not found` → `modelscope` 未安装成功，重新安装依赖。
- `data file not found` → 数据未下载，或未复制成 `spongebob_pretrain_512.bin/.meta`。
- CUDA OOM → 减小每卡 `--batch_size`（验收从 8 开始）。
- 单卡能跑但双卡不行 → 单卡可验证基础环境，但不能证明 DDP 配置正确。

## 架构

### 模型（`model/`）
两套并行、各自独立的实现，设计相同但未统一：
- `model_grandline.py` + `config.py` → `GrandLineConfig`、`GrandLineModel`、`GrandLineForCausalLM`（Dense，87M 参数）
- `model_grandline_moe.py` + `config_moe.py` → `GrandLineMoEConfig`、`GrandLineMoEModel`、`GrandLineMoEForCausalLM`（MoE，257M 总参数 / 87M 激活参数：共享专家常驻 + top-k 路由专家）

两者都实现了 RMSNorm、RoPE、GQA、SwiGLU、KV Cache，并兼容 HuggingFace `PreTrainedModel` + `GenerationMixin`（因此 `eval.py` 中的 `generate()` / `TextStreamer` 可用）。修改架构时通常需要在两个文件中同步改动，并同步 `llm_profiler/`。

`attn_output_gate.py` 实现可选的 Gated Attention（`attn_output * sigmoid(W_g(x))`），由两个模型共用，粒度由 `attn_gate_type` 控制。`GateMonitor` 记录每层门控统计，通过 `ForCausalLM.get_gate_monitor_stats()` 暴露，训练脚本通过 `train/utils.py:collect_gate_stats()`（自动剥掉 DDP 和 torch.compile 外壳）和 `format_gate_stats()` 记录。

模型/配置超参（hidden_size、num_hidden_layers、architecture_type、MoE 专家参数、门控参数）在各训练脚本中都是 CLI 参数，必须与权重匹配。`eval.py` 会根据 state_dict 的 key 和形状自动推断架构与门控类型。保存的是普通 `state_dict` `.pth` 文件，不是 HF checkpoint。

### 训练（`train/`）
- `pretrain_ddp.py` 是主预训练入口；`pretrain_single.py` 是其单卡版本；`pretrain_fsdp.py` 是 FSDP2 版本。三者大量代码复制，差异用 `[DDP]` / `[FSDP]` 注释标出——修复通常需要同步应用到三个文件。
- `train_sft.py` 同时承担 SFT 与 CoT 蒸馏（`<think>` 标签），只是数据不同。
- `train_grpo.py` 从零实现 GRPO：每个 prompt 采样 `num_generations` 条回复，规则格式检查（`<think>\n...\n</think>\n...`），DeepSeek LLM-as-Judge 奖励（fluency/factuality/instruction_following），组内相对优势，对抗冻结参考模型（`ref_model`）的 KL 惩罚。
- `train_tokenizer.py` 训练 BBPE 分词器；产物在 `tokenizer_15k/`。
- `utils.py`：`get_lr()`（线性 warmup + 余弦衰减）、`SkipBatchSampler`（配合按 epoch 固定种子的打乱与 DistributedSampler 实现无损断点续训）、`init_distributed_mode()`、日志与门控统计辅助函数。

训练基础设施约定：
- Checkpoint：`<save_dir>/.../<epoch>_<step>.pth` 权重文件，外加保存 model/optimizer/epoch/step/`swanlab_id` 的 `resume.pth`。`--from_resume 1` 找到最新 checkpoint 目录并无损续训，包括当前 epoch 完全一致的数据打乱顺序。
- 日志走 `swanlab`（仅主进程/rank 0）和 `Logger()`（仅 rank 0 输出）。`DEEPSEEK_API_KEY` / `SWANLAB_API_KEY` 通过 `python-dotenv` 从 `.env` 读取，或由 CLI 参数传入。
- 默认开启 `torch.compile`（`--use_compile 1`）；CPU 调试应使用 `--use_compile 0 --use_swanlab 0 --device cpu`。
- MoE 专家分发特意写成不打断 `torch.compile` 图（不要在那里引入 graph break）。
- 多进程启动（`torchrun`）时每个进程设置 `args.device = f"cuda:{local_rank}"`；batch size 参数是每进程的。

### 评测与数据
- `benchmark/evaluator.py`：`run_benchmark()` 通过比较各选项 loss 运行 C3 和 XCOPA 选择题评测（预训练脚本在每个 `--eval_interval` 调用）。
- `benchmark/mini_bench/eval.py`：生成式 mini 评测（`100_mini_prompt.jsonl`），经 DeepSeek judge 打分，由 `train_sft.py` 异步调用（`run_judge_async`）；SFT 在 step 0 会先跑一次初始评测。
- `eval.py`：CLI 对话/续写入口，从权重推断配置。`model_path` 文件名需包含 `pretrain` 或 `sft` 以选择 prompt 格式。
- 数据集：`dataset/pretrain_dataset.py`（`.bin` memmap）、`dataset/sft_dataset.py`（JSONL `conversations`，对 user token 屏蔽 loss）、`dataset/grpo_dataset.py`（prompt JSONL）。
- `llm_profiler/`：独立的参数量估算器；`module.py` 镜像了模型定义——架构变更时需同步更新。

### 数据与权重
`data/pretrain_data/` 和 `data/sft_data/` 是被 git 忽略的本地数据；`data/rl_data/GRPO_train.jsonl` 受版本控制。`model_weight/` 存放下载/训练得到的 `.pth` 权重，`practice/` 是草稿目录；两者目前都未被 git 跟踪，不要提交。

## 操作记录约定

每一个关键操作或修改完成后，都要在本文件末尾的「操作记录」中写一条精简记录（做了什么、涉及哪些文件、关键结论/坑），以便后续操作参考，避免反复读取相同的文件。

## 操作记录

- 初始化 `CLAUDE.md`（项目概览、命令、架构、约定）。
- 将 `pretrain_tutorial.md` 中有价值的内容（环境变量、数据下载与规范化、冒烟测试命令与成功标志、常见问题）并入本文件「环境配置与验收」，删除重复内容后删除 `pretrain_tutorial.md`。注：教程里提到的 `Dataset loaded:` 日志在当前代码中不存在，实际成功标志为 `Starting training:` 和 `Epoch:[`。
- 清理 `README.md` 中对已删除 `pretrain_tutorial.md` 的两处引用：目录树条目删除，文末链接替换为精简的环境/数据/验收说明。
