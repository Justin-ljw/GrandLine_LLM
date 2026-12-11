"""
GrandLine 预训练脚本 —— FSDP2（Fully Sharded Data Parallel v2）版本

本脚本由 pretrain_ddp.py 改写而来：数据处理、训练循环、学习率调度、梯度累积、日志、
gate monitor、benchmark 评测、断点续训的流程都原样保留，只把“多卡并行”那一层
从 DDP 换成了 FSDP2。所有 FSDP 相关的改动都用 [FSDP] 标出，方便对照学习。

==================== DDP 与 FSDP2 的区别 ====================
DDP（数据并行）：
    每张卡都保存一份【完整的】模型副本（参数、梯度、优化器状态都是全量的），
    只是每张卡喂不同的数据分片，各自算完梯度后用 all-reduce 求平均来同步模型。
    问题：模型越大，单卡显存占用越高，模型大到单卡放不下时就没法训练。

FSDP2（分片数据并行）：
    把参数（按层）“切碎”分给各卡，每张卡只存自己那一小片（shard）。
    前向：算到某一层时，用 all-gather 把该层参数临时拼完整 → 算完立即释放（reshard）；
    反向：梯度用 reduce-scatter 只保留自己那一片。
    因此参数 / 梯度 / 优化器状态的显存都按卡数均摊，卡越多每卡越省，可以训练更大的模型。
    代价是多出 all-gather / reduce-scatter 通信（量级与 DDP 的 all-reduce 相当）。

==================== 代码上真正改动的地方 ====================
1. 用 fully_shard() 把模型分片（先逐层分片，再对根模块分片），替代 DDP(model) 包模型；
2. 初始化权重时固定随机种子：DDP 在包装模型时会广播一份完整参数来对齐各卡，
   FSDP2 分片时不做这件事，所以各 rank 必须自己保证初始权重一致
   （同种子初始化，或加载同一份权重）；
3. 优化器必须在【分片之后】创建：这时 model.parameters() 才是各卡自己的分片（DTensor）；
4. checkpoint 要处理“分片参数 ↔ 完整权重”的转换：
   - 保存：get_model_state_dict / get_optimizer_state_dict 把所有分片聚合成完整权重。
     这是集合通信，所有 rank 都必须调用，但只有主进程真正写盘；
   - 恢复：完整权重在分片之前直接 load 进普通模型（和 DDP 脚本一样），
     分片后建好优化器，再用 set_optimizer_state_dict 把优化器状态装回去；
5. benchmark 评测必须所有 rank 一起跑：FSDP2 的 forward 里含有 all-gather 集合通信，
   只让 rank0 跑评测会让其它 rank 不参与通信而卡住；日志/上报仍然只由主进程做；
6. 混合精度改用 FSDP2 的 MixedPrecisionPolicy（模块级 cast），替代 autocast + GradScaler，
   训练循环里因此不再有 autocast 上下文和 scaler 调用。
其余部分（DistributedSampler 数据分片、梯度裁剪、gate monitor 等）与 DDP 版本一致。

==================== 运行方式 ====================
单机 8 卡：
    torchrun --standalone --nproc_per_node 8 train/pretrain_fsdp.py \
        --data_path data/pretrain_data/xxx.bin --save_dir ../model_weight/pretrain/exp_FSDP
单卡（RANK 未设置时不会初始化进程组，直接当普通单卡训练运行）：
    python train/pretrain_fsdp.py --data_path data/pretrain_data/xxx.bin
"""
import os
import sys

from dotenv import load_dotenv  # 从 .env 加载 API Key 等敏感配置
load_dotenv()

# 禁用 tokenizers 并行警告
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

__package__ = "train"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import time
import warnings
import torch
import torch.distributed as dist  # [FSDP] 多进程/多 GPU 通信
from torch import optim
from torch.distributed.device_mesh import init_device_mesh  # [FSDP] 设备网格：描述参数如何切分到各卡
from torch.distributed.fsdp import fully_shard  # [FSDP] FSDP2 核心 API：原地把模块参数分片
from torch.distributed.fsdp import MixedPrecisionPolicy  # [FSDP] FSDP2 的模块级混合精度策略
from torch.distributed.checkpoint.state_dict import (  # [FSDP] 分片参数 <-> 完整权重 的转换工具
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
    StateDictOptions,
)
from torch.utils.data import DataLoader, DistributedSampler  # [FSDP] 和 DDP 一样按卡分数据
from dataset.pretrain_dataset import PretrainDataset
from model.config import GrandLineConfig
from model.model_grandline import GrandLineForCausalLM
# [MoE兼容] 引入 MoE 架构的配置类与模型类
from model.config_moe import GrandLineMoEConfig
from model.model_grandline_moe import GrandLineMoEForCausalLM

from utils import get_lr, Logger, is_main_process, init_distributed_mode, SkipBatchSampler, collect_gate_stats, format_gate_stats  # is_main_process/init_distributed_mode 多卡时用到
from benchmark.evaluator import run_benchmark

_BENCH_PRETRAIN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmark")

warnings.filterwarnings('ignore')

# [FSDP] checkpoint 的两个选项：
#   full_state_dict=True：把各卡的参数分片聚合成【完整】的普通张量（而不是分片的 DTensor）
#   cpu_offload=True    ：聚合结果放到 CPU 内存，避免保存时把 GPU 显存顶爆
_SAVE_SD_OPTS = StateDictOptions(full_state_dict=True, cpu_offload=True)  # 保存用
_LOAD_SD_OPTS = StateDictOptions(full_state_dict=True)                    # 恢复用

### 混合精度：autocast 与 MixedPrecisionPolicy 的区别
# autocast（DDP 版本用的写法）是"逐算子"的：参数始终是 FP32，每个算子被调用时
#   临时把输入转成低精度，因此需要在训练循环里手写 with autocast():，FP16 还要配 GradScaler。
# MixedPrecisionPolicy（FSDP2）是"逐模块"的：all-gather 出完整参数后，FSDP 一次性把参数
#   转成 param_dtype 参与前向/反向，cast 只发生在模块边界，训练循环里不再需要 autocast。
#   参数分片本身仍以 FP32 保存供优化器更新，所以不需要额外的 FP32 参数副本。


def train_epoch(epoch, loader, iters, start_step=0, swanlab=None, total_steps=None, warmup_steps=None, full_save_dir=None):
    '''
    训练一个 epoch 的函数，包含前向传播、反向传播、日志打印、checkpoint 保存和 benchmark 评测

    Args:
        epoch: 当前 epoch 索引
        loader: 从 start_step 开始的 DataLoader 对象，提供训练数据
        iters: 当前 epoch 的总迭代次数（steps）
        start_step: 当前 epoch 已经完成的 step 数（用于断点续训）
        swanlab: SwanLab 运行对象（可选，用于日志记录）
        total_steps: 预训练的总步数（用于学习率调度）
        warmup_steps: 学习率预热的步数（用于学习率调度）
        full_save_dir: 模型 checkpoint 的保存目录（用于保存模型权重）
    '''
    start_time = time.time()

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids, labels = input_ids.to(args.device), labels.to(args.device)

        current_step = epoch * iters + step

        # 根据当前 step 调节学习率，并设置到优化器中
        lr = get_lr(
            lr=args.learning_rate,
            current_step=current_step,
            total_steps=total_steps,
            warmup_steps=warmup_steps)

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # [FSDP] 混合精度由 MixedPrecisionPolicy 在模块边界完成，这里不再需要 with autocast()
        # [MoE兼容] dense 和 MoE 的 forward 都返回 CausalLMOutputWithPast，统一用 res.loss 取损失；
        # MoE 的负载均衡损失 aux_loss 已在模型内部按 moe_aux_loss_coef 加权并进 loss，训练循环无需额外处理
        # [FSDP] 前向过程中 FSDP2 会自动 all-gather 每一层被分片的参数，用完再 reshard，训练循环无需感知
        res = model(input_ids=input_ids, labels=labels)
        loss = res.loss / args.accumulation_steps

        # [FSDP] bf16 的动态范围足够大，不会出现 FP16 那种梯度下溢，所以不需要 GradScaler 缩放 loss
        loss.backward()

        # 梯度累积以实现更大的有效 batch size
        if (step + 1) % args.accumulation_steps == 0:
            # 梯度裁剪，防止梯度爆炸，减缓训练波动
            # [FSDP] 这里的参数是分片后的 DTensor，clip_grad_norm_ 会把各卡的局部范数一起归约成全局范数
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        global_step = epoch * iters + step

        # 定期打印日志
        if step % args.log_interval == 0 or step == iters - 1:
            spend_time = time.time() - start_time
            current_lr = optimizer.param_groups[-1]['lr']
            current_loss = loss.item() * args.accumulation_steps
            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), Loss: {current_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')

            if swanlab:
                swanlab.log({"loss": current_loss, "learning_rate": current_lr, "eta_time": eta_min}, step=global_step)

            # gate_monitor：统计并打印各层 Gated Attention 门控分布（仅在 --enable_gate_monitor 1 时）
            # [FSDP] FSDP2 是原地改造模型，没有 DDP 那样的 .module 外壳；compile 的 _orig_mod 外壳由 utils 自动剥掉
            # 每张卡统计的是自己那份数据，日志只在主进程打印
            if args.enable_gate_monitor:
                gate_payload, gate_text = format_gate_stats(collect_gate_stats(model))
                if gate_text:
                    Logger(f'GateMonitor: {gate_text}')
                    if swanlab:
                        swanlab.log(gate_payload, step=global_step)

        # 保存 checkpoint
        # [FSDP] 把分散在各卡的参数分片聚合成完整权重是【集合通信】，所有 rank 都必须参与，
        #        因此这里不再用 is_main_process() 跳过整段，只把"写盘"这一步留给主进程
        if global_step % args.save_interval == 0 or step == iters - 1:
            model.eval()

            # [FSDP] 剥掉 torch.compile 的外壳（没开 compile 时就是 model 本身）
            raw_model = getattr(model, '_orig_mod', model)
            # [FSDP] 聚合出完整的模型权重 / 优化器状态（只有 rank0 拿到的 dict 是完整非空的）
            state_dict = get_model_state_dict(raw_model, options=_SAVE_SD_OPTS)
            optim_state = get_optimizer_state_dict(raw_model, optimizer, options=_SAVE_SD_OPTS)

            if is_main_process():
                ckp_dir = f'{full_save_dir}/global_step_{global_step}'
                os.makedirs(ckp_dir, exist_ok=True)

                # 把权重参数转换为 FP16 来保存
                state_dict = {k: v.half().cpu() for k, v in state_dict.items()}
                torch.save(state_dict, f'{ckp_dir}/{args.save_weight}_{lm_config.hidden_size}.pth')
                # 同时保存一个 resume.pth，方便后续断点续训时自动加载
                # [FSDP] optimizer 里存的是聚合后的完整状态（普通张量），恢复时由 set_optimizer_state_dict 重新切分
                torch.save({
                    'model': state_dict,
                    'optimizer': optim_state,
                    'epoch': epoch,
                    'step': step,
                    'global_step': global_step,
                    'swanlab_id': getattr(swanlab, 'id', None) if swanlab else None
                }, f'{ckp_dir}/resume.pth')

                Logger(f'Checkpoint saved at step {global_step} to {ckp_dir}')
            model.train()

        # Benchmark 评测
        # [FSDP] 评测同样会让模型前向，而 FSDP2 的前向里有 all-gather 集合通信，
        #        只让 rank0 跑评测 → rank0 卡在通信上等待其它 rank，会直接死锁；
        #        所以这里所有 rank 都跑一遍评测（算出的结果相同，evaluator 内部也会各自打印进度），
        #        训练日志与 swanlab 上报仍然只由主进程做（Logger / swanlab 已做限制）
        if args.eval_bench == 1 and tokenizer is not None and global_step % args.eval_interval == 0:
            model.eval()
            # benchmark 的数据路径
            c3_path = os.path.join(_BENCH_PRETRAIN_DIR, "clue_c3_eval_500.jsonl")
            xcopa_path = os.path.join(_BENCH_PRETRAIN_DIR, "xcopa_zh_merged.jsonl")
            eval_results = run_benchmark(model=model, tokenizer=tokenizer, c3_path=c3_path, xcopa_path=xcopa_path)

            if swanlab:
                swanlab.log(eval_results, step=global_step)
            Logger(f'Benchmark evaluated at step {global_step}: {eval_results}')

            model.train()

        # 清理本 epoch 的变量，释放显存
        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GrandLine Pretraining (FSDP2)")
    parser.add_argument("--save_dir", type=str, default="../model_weight/pretrain/exp_FSDP_1", help="模型保存根目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=128, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="初始学习率")
    parser.add_argument("--warmup_percent", type=float, default=0.03, help="warmup 占比 3%%")  # %% 转义，否则 argparse 打印帮助时会报 incomplete format
    parser.add_argument("--weight_decay", type=float, default=0.1, help="权重衰减系数")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=10, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=3000, help="模型保存间隔")
    # [FSDP] 所有 rank 必须用同一个种子初始化，保证各卡起始权重一致（FSDP2 不会自动广播初始参数）
    parser.add_argument("--seed", type=int, default=42, help="随机种子（多卡时各 rank 必须一致）")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=12, type=int, help="隐藏层数量")
    parser.add_argument('--num_attention_heads', default=12, type=int, help="注意力 Query 头数")
    parser.add_argument('--num_key_value_heads', default=4, type=int, help="注意力 Key/Value 头数")
    parser.add_argument('--head_size', default=None, type=int, help="每个注意力头的维度；默认由 hidden_size // num_attention_heads 推导")
    parser.add_argument('--intermediate_size', default=2048, type=int, help="FFN 中间层维度（dense 架构）")
    parser.add_argument('--vocab_size', default=15000, type=int, help="词表大小")
    parser.add_argument('--max_position_embeddings', default=32768, type=int, help="RoPE 最大位置长度")
    parser.add_argument('--rope_theta', default=10000.0, type=float, help="RoPE 基础频率")
    parser.add_argument('--hidden_act', default='silu', type=str, help="隐藏层激活函数")
    parser.add_argument('--dropout', default=0.0, type=float, help="Dropout 比例")
    # [MoE兼容] 架构选择：dense=标准 FFN 架构，moe=混合专家架构
    parser.add_argument("--architecture_type", type=str, default="dense", choices=["dense", "moe"], help="模型架构类型（dense=标准FFN，moe=混合专家）")
    # [MoE] 专家相关超参（仅 architecture_type=moe 时生效），默认值与 GrandLineMoEConfig 一致
    parser.add_argument("--moe_intermediate_size", default=512, type=int, help="MoE 每个专家的 FFN 中间层维度")
    parser.add_argument("--n_shared_experts", default=1, type=int, help="MoE 共享专家数量")
    parser.add_argument("--n_routed_experts", default=15, type=int, help="MoE 路由专家数量")
    parser.add_argument("--num_experts_per_tok", default=3, type=int, help="MoE 每个 token 激活的路由专家数（top-k）")
    parser.add_argument("--moe_aux_loss_coef", default=0.01, type=float, help="MoE 负载均衡损失权重")
    parser.add_argument('--max_seq_len', default=512, type=int, help="序列长度")
    parser.add_argument("--data_path", type=str, default="", help="预处理后的.bin文件路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_swanlab", type=int, default=1, choices=[0, 1], help="是否使用swanlab（0=否，1=是）")
    parser.add_argument("--swanlab_project", type=str, default="GrandLine-Pretrain", help="swanlab项目名")
    parser.add_argument("--use_compile", default=1, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--eval_bench", default=1, type=int, choices=[0, 1], help="是否评测benchmark（0=否，1=是）")
    parser.add_argument("--eval_interval", type=int, default=1000, help="评测间隔步数")
    # Gated Attention
    parser.add_argument("--attn_gate_type", type=str, default="none", help="注意力门控类型")
    parser.add_argument("--attn_gate_init_bias", type=float, default=4.0, help="注意力门控投影层bias初始值")
    parser.add_argument("--enable_gate_monitor", default=0, type=int, choices=[0, 1], help="是否启用注意力门控监控（统计各层 gate 的 mean/std/min/max 与开合比例）")

    args = parser.parse_args()


    # ========== 1. [FSDP] 初始化分布式环境 ==========
    # 和 DDP 版本完全一样：torchrun 会为每张卡起一个进程并设置 RANK / LOCAL_RANK，
    # 这里初始化 NCCL 进程组、绑定当前进程到对应 GPU
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"  # 多卡时每进程用不同 GPU
    # world_size = 卡数（进程数）；FSDP2 的分片就是沿着这个维度切的
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    # ========== 2. 配置目录、检查 checkpoint ==========
    # 生成 run_name（用于后续创建子目录）

    # [MoE兼容] 按架构生成不同的 run_name：MoE 加 "moe_" 前缀，保证 dense 与 MoE 的权重不会写进同一个目录；
    # 两种架构都带上 Gated Attention 配置，不同 gate 配置的实验也不会互相覆盖。
    arch_prefix = "moe_" if args.architecture_type == "moe" else ""
    # 把影响模型结构的参数也写进目录名，避免不同 heads/FFN/vocab 的实验互相覆盖
    arch_tag = f"_ah{args.num_attention_heads}_v{args.vocab_size}"
    if args.architecture_type == "moe":
        arch_tag += (f"_se{args.n_shared_experts}_re{args.n_routed_experts}"
                     f"_epk{args.num_experts_per_tok}_ei{args.moe_intermediate_size}"
                     f"_aux{args.moe_aux_loss_coef}")
    else:
        arch_tag += f"_i{args.intermediate_size}"
    run_name = f"FSDP_{arch_prefix}gt{args.attn_gate_type}_gb{args.attn_gate_init_bias}_h{args.hidden_size}_l{args.num_hidden_layers}{arch_tag}_bs{args.batch_size}_lr{args.learning_rate}"
    full_save_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(full_save_dir, exist_ok=True)

    # 断点续训时自动检测最新 checkpoint 并加载
    ckp_data = None
    if args.from_resume == 1:
        ckp_dirs = [d for d in os.listdir(full_save_dir) if d.startswith('global_step_')]
        if ckp_dirs:
            latest_ckp = max(ckp_dirs, key=lambda x: int(x.split('_')[-1]))
            resume_path = f'{full_save_dir}/{latest_ckp}/resume.pth'
            if os.path.exists(resume_path):
                ckp_data = torch.load(resume_path, map_location='cpu')
                Logger(f'Found checkpoint: {full_save_dir}/{latest_ckp}')

    # ========== 3. 设置混合精度（FSDP2 MixedPrecisionPolicy） ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    # [FSDP] bf16 动态范围大、不需要 loss scaling；fp16 必须配合 GradScaler，本脚本的 MP 路径未实现
    if args.dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32
    else:
        raise ValueError(
            f"--dtype {args.dtype} 不受支持：MixedPrecisionPolicy 版本只支持 bfloat16 / float32；"
            "fp16 需要 GradScaler 做 loss scaling，请改用 bfloat16")
    # [FSDP] MixedPrecisionPolicy 的关键点，对照 autocast 理解：
    #   1) 参数分片始终以 FP32 存放（master weights），优化器更新也在 FP32 上做；
    #      所以不像 autocast 那样"什么都不改"，也不像朴素 .half() 那样丢掉精度。
    #   2) all-gather 出完整参数后，FSDP 一次性把参数 cast 成 param_dtype 再参与前向/反向：
    #      cast 只发生在每个 FSDP 单元（这里是每一层）的边界，而不是像 autocast 那样逐算子判断，
    #      因此连 param all-gather 的通信量也能减半。
    #   3) 梯度按 reduce_dtype 做 reduce-scatter 通信，这一点 autocast 控制不了（它的梯度恒为 FP32）。
    # 注意：autocast 有算子名单，LayerNorm/softmax 等会保持 FP32；MP policy 是"参数层面一把切"，
    #      这些算子拿到的是 param_dtype，数值上不完全等价，但整体更快、更省通信。
    mp_policy = MixedPrecisionPolicy(
        param_dtype=dtype,    # 前向/反向计算 + 参数 all-gather 的精度
        reduce_dtype=dtype,   # 梯度通信精度；改成 torch.float32 更稳定，代价是通信量翻倍
    )

    # ========== 4. 配置swanlab ==========
    swanlab_run = None
    if args.use_swanlab == 1 and is_main_process():  # 仅主进程上报
        import swanlab
        # 传自己的 API Key
        swanlab.login(api_key=os.environ.get("SWANLAB_API_KEY", ""))
        swanlab_id = ckp_data.get('swanlab_id') if ckp_data else None
        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=run_name,
            id=swanlab_id,
            resume=True,
            config=vars(args)
        )
        Logger(f'SwanLab initialized: {run_name}')

    # ========== 5. 定义模型、数据 ==========
    # [MoE兼容] 根据 --architecture_type 选择配置类和模型类，后续代码统一使用 model_cls / lm_config
    if args.architecture_type == "moe":
        # MoE 架构：专家超参由命令行/环境变量控制，默认值与 GrandLineMoEConfig 一致
        if args.intermediate_size != 2048:
            Logger('[warn] --intermediate_size 对 MoE 架构不生效；请改用 --moe_intermediate_size')
        lm_config = GrandLineMoEConfig(hidden_size=args.hidden_size,
                                       num_hidden_layers=args.num_hidden_layers,
                                       num_attention_heads=args.num_attention_heads,
                                       num_key_value_heads=args.num_key_value_heads,
                                       head_size=args.head_size,
                                       moe_intermediate_size=args.moe_intermediate_size,
                                       n_shared_experts=args.n_shared_experts,
                                       n_routed_experts=args.n_routed_experts,
                                       num_experts_per_tok=args.num_experts_per_tok,
                                       moe_aux_loss_coef=args.moe_aux_loss_coef,
                                       vocab_size=args.vocab_size,
                                       max_position_embeddings=args.max_position_embeddings,
                                       rope_theta=args.rope_theta,
                                       hidden_act=args.hidden_act,
                                       dropout=args.dropout,
                                       enable_gate_monitor=args.enable_gate_monitor,
                                       # Gated Attention（MoE 与 dense 共用同一套门控实现）
                                       attn_gate_type=args.attn_gate_type,
                                       attn_gate_init_bias=args.attn_gate_init_bias)
        model_cls = GrandLineMoEForCausalLM
    else:
        # dense 架构：与原逻辑完全一致（支持 Gated Attention）
        lm_config = GrandLineConfig(hidden_size=args.hidden_size,
                                    num_hidden_layers=args.num_hidden_layers,
                                    num_attention_heads=args.num_attention_heads,
                                    num_key_value_heads=args.num_key_value_heads,
                                    head_size=args.head_size,
                                    intermediate_size=args.intermediate_size,
                                    vocab_size=args.vocab_size,
                                    max_position_embeddings=args.max_position_embeddings,
                                    rope_theta=args.rope_theta,
                                    hidden_act=args.hidden_act,
                                    dropout=args.dropout,
                                    enable_gate_monitor=args.enable_gate_monitor,
                                    # Gated Attention
                                    attn_gate_type=args.attn_gate_type,
                                    attn_gate_init_bias=args.attn_gate_init_bias)
        model_cls = GrandLineForCausalLM

    # [FSDP] 关键一步：所有 rank 用相同种子初始化
    # FSDP2 不像 DDP 那样在包模型时广播一遍参数（DDP 的 __init__ 会做 broadcast），
    # 如果各卡随机初始化出不同的权重，分片后拼出来的模型就是"每张卡各取一段"的四不像。
    # 所以这里统一 seed；用 --from_weight / 断点续训时加载的是同一份权重，天然一致。
    torch.manual_seed(args.seed)

    # 创建或加载模型
    if args.from_weight.lower() != 'none' and os.path.exists(args.from_weight):
        Logger(f'Loading model from {args.from_weight}')
        model = model_cls.from_pretrained(args.from_weight)  # [MoE兼容] 由 model_cls 决定加载 dense / MoE 权重
    else:
        Logger(f'Creating new {args.architecture_type} model: hidden_size={args.hidden_size}, num_layers={args.num_hidden_layers}')
        model = model_cls(lm_config)
    model = model.to(args.device)
    Logger(f'Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
    # [MoE兼容] MoE 每个 token 只激活部分专家：打印专家配置和激活比例，便于理解实际计算量
    if args.architecture_type == "moe":
        Logger(f'[MoE] shared={lm_config.n_shared_experts}, routed={lm_config.n_routed_experts}, '
               f'top_k={lm_config.num_experts_per_tok}, expert_hidden={lm_config.moe_intermediate_size} '
               f'(每个 token 激活 {lm_config.n_shared_experts + lm_config.num_experts_per_tok}/'
               f'{lm_config.n_shared_experts + lm_config.n_routed_experts} 个专家)')

    # 加载 tokenizer（用于 benchmark 评测）
    if args.eval_bench == 1:
        from transformers import AutoTokenizer
        # 评测时需要 tokenizer 来处理输入文本，但预训练阶段不直接使用（预训练数据已在 dataset 中处理）
        # 传模型的 tokenizer 的路径
        tokenizer = AutoTokenizer.from_pretrained('../tokenizer_15k')
        Logger('Tokenizer loaded for benchmark evaluation')
    else:
        tokenizer = None

    # ========== 6. [FSDP] 断点续训：把完整权重 load 进【尚未分片】的普通模型 ==========
    # 这一步必须在 fully_shard 之前完成：
    #   分片前，model 还是普通 nn.Module，参数是普通张量，直接 load_state_dict 就行（和 DDP 版本一致）；
    #   分片后，参数变成各卡自己的 DTensor 分片，普通 load_state_dict 会因为"普通张量 vs DTensor"而报错。
    start_epoch, start_step = 0, 0
    if ckp_data:
        Logger('Loading checkpoint weights...')
        model.load_state_dict(ckp_data['model'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
        Logger(f'Checkpoint weights loaded: epoch={start_epoch}, step={start_step}')

    # ========== 7. [FSDP] 用 FSDP2 把模型参数分片到各卡 ==========
    # fully_shard() 是"原地"操作：它改造模块的参数存储方式（普通张量 -> 分片 DTensor），
    # 并给模块挂上前向 all-gather / 反向 reduce-scatter 的钩子，不会额外包一层 Module。
    if dist.is_initialized():
        Logger('Sharding model with FSDP2...')
        # 设备网格：一维网格，dim 0 = 数据并行维度（卡数），参数就沿这个维度切分
        dp_mesh = init_device_mesh(device_type, (world_size,))

        # 先逐层分片：每个 Transformer Block 是一个独立的 FSDP 单元。
        # 这样前向时只把"正在计算的那一层"的参数 all-gather 出来，算完立刻 reshard 释放，
        # 显存峰值最低，是训练大模型的常用做法。
        # [FSDP] 传入 mp_policy：每个单元在自己的边界处完成"参数 cast + 计算 + 梯度 reduce"，
        #        所以每层都要传，漏传的那一层就会退回 FP32 计算。
        for layer in model.model.layers:
            fully_shard(layer, mesh=dp_mesh, mp_policy=mp_policy)
        # 再对根模块分片：embedding / final_norm / lm_head 这些不在 layers 里的参数由根单元统一管理
        # （embed_token 与 lm_head 共享同一份权重，FSDP2 会自动识别为同一个参数，不会重复分片）
        fully_shard(model, mesh=dp_mesh, mp_policy=mp_policy)

        # 说明：freqs_cos / freqs_sin 是 RoPE 的 buffer。FSDP2 只分片"参数"，
        # buffer 保持每张卡一份完整副本，因此不需要像 DDP 那样写 _ddp_params_and_buffers_to_ignore。
        # 另外它们会作为 forward 参数传进每一层；mp_policy 默认 cast_forward_inputs=True，
        # 会在每个 FSDP 单元入口把浮点输入 cast 成 param_dtype，所以不会出现 bf16 与 fp32 混算。
        Logger(f'FSDP2 ready: {world_size} ranks')
    else:
        # [FSDP] mp_policy 是挂在 fully_shard 上的，不分片就不会生效：单进程回退会以 FP32 训练
        Logger('RANK 未设置：单进程运行，跳过分片（等同普通单卡训练，混合精度不生效，按 FP32 运行）')

    # 使用 torch.compile 加速模型前向和反向传播
    # [FSDP] 放在分片之后编译：这样编译出来的计算图对应"分片模型的 all-gather 流程"。
    # 注意 compile 会在模型外面套一层 OptimizedModule，之后保存 checkpoint / 取原始模块时
    # 需要用 getattr(model, '_orig_mod', model) 剥掉这层外壳。
    if args.use_compile == 1:
        # [MoE] 按专家 gather token 时输出长度依赖数据（nonzero）；打开这个开关后
        # Dynamo 会把这类算子留在图里，而不是每个专家断一次图（配合该开关才有效）
        torch._dynamo.config.capture_dynamic_output_shape_ops = True
        model = torch.compile(model)
        Logger('torch.compile enabled')

    # 数据集（加载预处理好的.bin文件）
    Logger('Loading dataset...')
    train_ds = PretrainDataset(data_path=args.data_path, seq_len=args.max_seq_len)
    # [FSDP] 数据分片方式和 DDP 完全一样：FSDP 仍然是数据并行，每张卡处理不同的数据分片
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    Logger('Dataset ready')

    # ========== 8. [FSDP] 优化器（必须在分片之后创建） ==========
    # 分片前 model.parameters() 是普通张量；分片后 model.parameters() 才是各卡自己的 DTensor 分片。
    # 优化器必须拿到分片后的参数，才能只更新本卡负责的那一片，进而实现"优化器状态也按卡均摊"。
    # 注意这里拿到的是 FP32 的 master weights（mp_policy 只影响计算精度，不改参数存储），
    # 所以优化器状态和参数更新始终是 FP32，不需要 GradScaler。
    raw_model = getattr(model, '_orig_mod', model)  # 剥掉 torch.compile 外壳（没开 compile 时就是 model）
    Logger('Initializing optimizer...')
    optimizer = optim.AdamW(raw_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    Logger('Optimizer ready')

    # [FSDP] 恢复优化器状态（模型权重已经在第 6 步 load 过了）
    # 直接用 optimizer.load_state_dict(完整状态) 会因为"普通张量 vs DTensor"报错，
    # 需要用 set_optimizer_state_dict：它会按分片规则把完整状态切成和参数一致的 DTensor 分片。
    if ckp_data:
        Logger('Restoring optimizer state...')
        set_optimizer_state_dict(raw_model, optimizer, ckp_data['optimizer'], options=_LOAD_SD_OPTS)
        Logger('Optimizer state restored')

    # ========== 9. 计算总步数 ==========
    # 多卡时除以 world_size（每张卡只看 1/world_size 的数据）；单卡为 len(train_ds) // args.batch_size
    steps_per_epoch = len(train_ds) // (args.batch_size * world_size)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(total_steps * args.warmup_percent)  # 3% warmup
    Logger(f'World size: {world_size}, Steps per epoch: {steps_per_epoch}')
    Logger(f'Total training steps: {total_steps}, Warmup steps: {warmup_steps} (3%)')

    # ========== 9.5. 初始评测 (step 0) ==========
    # [FSDP] 和训练循环里一样：评测的前向包含集合通信，所有 rank 都要参与，日志只在主进程输出
    if args.eval_bench == 1 and tokenizer is not None and start_epoch == 0 and start_step == 0:
        Logger('Running initial benchmark evaluation (step 0)...')
        model.eval()
        # benchmark 的数据路径
        c3_path = os.path.join(_BENCH_PRETRAIN_DIR, "clue_c3_eval_500.jsonl")
        xcopa_path = os.path.join(_BENCH_PRETRAIN_DIR, "xcopa_zh_merged.jsonl")
        eval_results = run_benchmark(model=model, tokenizer=tokenizer, c3_path=c3_path, xcopa_path=xcopa_path)

        if swanlab_run:
            swanlab_run.log(eval_results, step=0)
        Logger(f'Initial benchmark results (step 0): {eval_results}')

        model.train()

    # ========== 10. 开始训练 ==========
    Logger(f'Starting training: {args.epochs} epochs, batch_size={args.batch_size}')
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)  # 多卡时打乱各卡分片
        # 用 epoch 固定种子，保证续训时同一 epoch 的打乱顺序与初次训练完全一致
        g = torch.Generator()
        g.manual_seed(epoch)
        indices = torch.randperm(len(train_ds), generator=g).tolist()

        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        # 多卡用 train_sampler，单卡用 indices
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        Logger(f'Creating DataLoader for epoch {epoch+1}...')
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        Logger(f'DataLoader ready, starting epoch {epoch+1}...')
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(
                epoch=epoch,
                loader=loader,
                iters=len(loader) + skip,
                start_step=start_step,
                swanlab=swanlab_run,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                full_save_dir=full_save_dir
                )
        else:
            train_epoch(
                epoch=epoch,
                loader=loader,
                iters=len(loader),
                start_step=0,
                swanlab=swanlab_run,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                full_save_dir=full_save_dir
                )

    # ========== 11. 清理分布式进程组 ==========
    if dist.is_initialized(): dist.destroy_process_group()

    Logger('Training done.')
