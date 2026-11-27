"""
训练工具函数集合
"""
import os
import sys
__package__ = "train"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import math
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


# 多 GPU 分布式训练中，判断当前进程是否为主进程（rank 0），用于控制日志输出和模型保存等操作
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# 简单的日志函数，只有主进程会输出日志，避免多 GPU 训练时日志重复
def Logger(content):
    if is_main_process():
        print(content)
        

def collect_gate_stats(model):
    """
    收集 Gated Attention 的 gate_monitor 统计（供训练日志使用）。

    训练时 model 可能被 DDP 和/或 torch.compile 包了两层，因此这里依次剥掉：
        DDP      -> model.module
        compile  -> model._orig_mod
    再调用模型自身的 get_gate_monitor_stats()。

    Returns:
        dict: {layer_id: stats_dict}；未启用 gate monitor 时为空 dict。
    """
    raw_model = getattr(model, 'module', model)              # 剥掉 DDP 外壳
    raw_model = getattr(raw_model, '_orig_mod', raw_model)   # 剥掉 torch.compile 外壳
    getter = getattr(raw_model, 'get_gate_monitor_stats', None)
    return getter() if callable(getter) else {}


def format_gate_stats(gate_stats):
    """
    把 collect_gate_stats() 的结果整理成日志友好的两种形式。

    Args:
        gate_stats: {layer_id: stats_dict}

    Returns:
        payload: 可直接传给 swanlab.log 的扁平 dict，key 形如 gate/layer_0/mean
        text:    一行可读摘要，key 见 model/attn_output_gate.py 中 GateMonitor 的说明
    """
    payload = {}
    parts = []
    for layer_id in sorted(gate_stats):
        s = gate_stats[layer_id]
        prefix = f'gate/layer_{layer_id}'
        for key in ('mean', 'std', 'min', 'max', 'closed_ratio', 'open_ratio'):
            if key in s:
                payload[f'{prefix}/{key}'] = s[key]
        parts.append(
            f'L{layer_id}: mean={s["mean"]:.3f} std={s["std"]:.3f} '
            f'min={s["min"]:.3f} max={s["max"]:.3f} '
            f'closed={s["closed_ratio"]:.1%} open={s["open_ratio"]:.1%}'
        )
    return payload, ' | '.join(parts)


def get_lr(lr, current_step, total_steps, warmup_steps=0):
    """
    学习率调度器：Warmup + Cosine Decay
    - warmup_steps: 线性warmup的步数
    - 之后使用cosine decay衰减
    """
    if current_step < warmup_steps:
        # 线性warmup: 从 0 增长到 lr
        return lr * (current_step / warmup_steps)
    else:
        # Cosine decay: 从 lr 衰减到 0.1*lr
        progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
        return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
    

def init_distributed_mode():
    """
    初始化分布式训练环境（多 GPU DDP）。
    若未设置 RANK（如直接 python 跑单卡），则按单机模式处理并返回 0。
    """
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # 非 DDP：单进程，使用默认设备（如 cuda:0）

    dist.init_process_group(backend="nccl")  # NCCL 用于多 GPU 通信
    local_rank = int(os.environ["LOCAL_RANK"])  # 当前进程在本机上的 GPU 编号
    torch.cuda.set_device(local_rank)  # 绑定当前进程到对应 GPU
    return local_rank


class SkipBatchSampler(Sampler):
    '''
    自定义 BatchSampler，支持跳过前 skip 个样本，适用于训练恢复时的情况
    '''
    def __init__(self, sampler, batch_size: int, skip_batches: int=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches
        
    def __iter__(self):
        batch = []
        skipped = 0
        
        for idx in self.sampler:
            batch.append(idx)
            # 当积累的样本数量达到 batch_size 时输出
            if len(batch) == self.batch_size:
                # 跳过前 skip_batches 个批次
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                
                yield batch
                batch = []
        
        # 最后一个批次的样本数可能不足 batch_size，但仍然需要输出（如果没有被跳过）
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch
    
    # Sampler 的长度要减去被跳过的批次数量
    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)
                
                