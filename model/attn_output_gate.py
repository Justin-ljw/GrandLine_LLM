"""
Gated Attention 的注意力输出门控模块。

本模块同时支持 Dense（GrandLineConfig）与 MoE（GrandLineMoEConfig）两种架构：
它只依赖两种 config 共有的字段
    hidden_size / num_attention_heads / attn_gate_type / attn_gate_init_bias / enable_gate_monitor
不依赖 intermediate_size、moe_intermediate_size、n_routed_experts 等架构特有字段。
注意力头的维度与两个模型文件保持一致，统一由 hidden_size // num_attention_heads 推导，
保证 Dense / MoE 以及从 config.json 加载的模型上，门控形状都与 attention 的真实输出形状匹配。
"""

import torch
import torch.nn as nn

try:
    # torch>=2.1 的公开 API：torch.compiler.disable。
    # 被装饰的函数不会被 Dynamo 追踪，即使开启了 torch.compile，
    # 监控逻辑也只会产生一次 graph break，而不会破坏/重编译计算图。
    from torch.compiler import disable as _dynamo_disable
except Exception:  # pragma: no cover - 兼容 torch 2.0：只有私有的 torch._dynamo.disable
    try:
        from torch._dynamo import disable as _dynamo_disable
    except Exception:  # pragma: no cover - 极端旧环境（没有 dynamo）下退化为普通函数
        def _dynamo_disable(fn):
            return fn


class GateMonitor:
    """
    Gated Attention 门控监控器（gate_monitor）。

    ========== gate_monitor 的作用 ==========
    Gated Attention 在注意力输出上乘一个 sigmoid 门控：
        attn_output = attn_output * sigmoid(W_g(x))
    其中 sigmoid(W_g(x)) ∈ (0, 1)：接近 0 表示该位置的注意力输出被"关闭/抑制"，
    接近 1 表示门控近似恒等映射（保留注意力输出）。

    AttnOutputGate 的 W_g 是零初始化 + bias=attn_gate_init_bias(默认 4.0)，
    因此训练开始时 gate ≈ sigmoid(4.0) ≈ 0.982，几乎不改变注意力输出。
    随着训练进行，W_g 学到东西，gate 才会在不同 token / head / channel 上产生分化。

    但"门控是否真的在起作用"从 loss 曲线是看不出来的。gate_monitor 的作用就是：
      1. 统计每一层 gate 的分布（mean/std/min/max）；
      2. 统计 gate 塌缩到两端的比例：
         - closed_ratio: gate < 0.01 的比例（注意力输出几乎被完全关闭）；
         - open_ratio:   gate > 0.99 的比例（门控几乎完全打开，等价于没有门控）；
      3. 把这些标量接入日志 / SwanLab，用于判断：
         - std 长期接近 0  ⇒ 所有 token/head 的 gate 几乎相同，门控没有学到自适应信息；
         - mean 长期趋向 0 或 1，或 closed/open 比例接近 100% ⇒ 门控塌缩，该层可能"失效"；
         - mean/std 随训练平稳变化 ⇒ 门控正在正常工作。

    注意：监控只在 forward 中读取 gate 张量做统计，使用 no_grad + detach，
    不会产生梯度、不会改变前向数值，也不会被写进 state_dict（不污染 checkpoint）。

    DDP 场景下每个 rank 统计的是自己那份数据，日志通常只由 rank 0 打印，
    因此看到的是全局 batch 中该 rank 分片的近似结果（batch 足够大时可代表整体）。
    """

    def __init__(
        self,
        layer_id: int = None,
        closed_threshold: float = 0.01,
        open_threshold: float = 0.99,
    ):
        self.layer_id = layer_id
        # 判定"门控关闭 / 打开"的阈值：gate ∈ (0, 1)
        self.closed_threshold = closed_threshold
        self.open_threshold = open_threshold
        # 保存最近一次 forward 的统计结果（Tensor 形式，避免每次 forward 都 .item() 触发 GPU 同步）
        self._stats = None

    @_dynamo_disable
    def update(self, gate: torch.Tensor) -> None:
        """
        记录最近一次 forward 的 gate 统计。

        Args:
            gate: sigmoid 后的门控张量，形状由 gate 粒度决定，例如
                  (batch, seq, 1) / (batch, seq, num_attention_heads) / (batch, seq, num_attention_heads * head_size)
        """
        # 监控只做统计，不需要梯度；detach 后再算，完全不影响反向传播
        with torch.no_grad():
            g = gate.detach().float()
            numel = g.numel()
            if numel == 0:
                return

            # 注意这里保存的是 Tensor，真正转成 Python float 是在 get_stats() 里，
            # 这样可以把多次 .item() 的 GPU 同步推迟到打印日志的那一刻（每 log_interval 步一次）。
            self._stats = {
                "mean": g.mean(),                                      # gate 平均激活强度
                "std": g.std(unbiased=False) if numel > 1 else torch.zeros((), device=g.device),
                "min": g.min(),
                "max": g.max(),
                "closed_ratio": (g < self.closed_threshold).float().mean(),  # 几乎关闭的比例
                "open_ratio": (g > self.open_threshold).float().mean(),      # 几乎全开的比例
                "numel": numel,                                              # 统计元素个数，便于判断样本量
            }

    def get_stats(self):
        """
        取出最近一次 forward 的统计结果（转为 Python 标量）。
        把 kernel 计算和 .item() 分离，在打印日志的那一刻，多个 .item() 统一处理，只进行一次GPU同步

        Returns:
            dict 或 None：尚未记录过任何 forward 时返回 None。
        """
        if self._stats is None:
            return None
        return {
            key: (value.item() if isinstance(value, torch.Tensor) else value)
            for key, value in self._stats.items()
        }

    def reset(self):
        """清空统计结果（例如每轮日志打印后可调用，防止旧数据被误读）。"""
        self._stats = None


class AttnOutputGate(nn.Module):
    """
    注意力输出门控模块（Gated Attention）。

    计算公式：
        gate = sigmoid(W_g(x))          # x 为 Attention 的输入（RMSNorm 之后）
        attn_output = attn_output * gate

    门控粒度由 config.attn_gate_type 决定：
        - 'token'   : 每个 token 一个标量门
        - 'head'    : 每个注意力头一个门
        - 'channel' : 每个隐藏通道一个门（num_attention_heads * head_size）

    兼容性：
        config 可以是 GrandLineConfig（Dense）或 GrandLineMoEConfig（MoE），
        本模块只使用两者共有的字段；head 维度按 hidden_size // num_attention_heads
        推导，与 model_grandline.py / model_grandline_moe.py 中 Attention 的 head_dim 完全一致。
    """

    _VALID_GATE_TYPES = ('token', 'head', 'channel')

    def __init__(self, config, layer_id: int = None):
        super().__init__()
        self.config = config
        # 所属 Transformer 层编号，gate_monitor 打印日志时用于区分不同层
        self.layer_id = layer_id

        self.gate_type = getattr(config, 'attn_gate_type', 'none')
        self.init_bias = getattr(config, 'attn_gate_init_bias', 4.0)

        if self.gate_type not in self._VALID_GATE_TYPES:
            raise ValueError(
                f'AttnOutputGate 只支持 attn_gate_type ∈ {self._VALID_GATE_TYPES}，'
                f'当前为 {self.gate_type!r}（"none" 时不应创建 AttnOutputGate）'
            )

        # 与 Dense / MoE 两个模型文件一致：head_dim 由 hidden_size // num_attention_heads 推导，
        # 而不是依赖 config.head_size（从 config.json 加载的配置可能没有该字段）。
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                f'hidden_size={self.hidden_size} 不能被 '
                f'num_attention_heads={self.num_attention_heads} 整除'
            )
        self.head_dim = self.hidden_size // self.num_attention_heads

        # 根据不同的 Gate 粒度调整 W_g 的维度
        if self.gate_type == 'token':
            out_dim = 1
        elif self.gate_type == 'head':
            out_dim = self.num_attention_heads
        else:  # 'channel'
            out_dim = self.num_attention_heads * self.head_dim

        self.W_g = nn.Linear(self.hidden_size, out_dim, bias=True)
        nn.init.zeros_(self.W_g.weight)
        nn.init.constant_(self.W_g.bias, self.init_bias)

        # 是否启用门控监控（config.enable_gate_monitor）
        self.enable_monitor = bool(getattr(config, 'enable_gate_monitor', False))
        self.monitor = GateMonitor(layer_id=layer_id) if self.enable_monitor else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
            x: (batch_size, seq_len, hidden_size)
            attn_output: (batch_size, num_attn_head, seq_len, head_size)

            'token': (batch_size, seq_len, 1) -> (batch_size, 1, seq_len, 1)
            'head': (batch_size, seq_len, num_attn_head) -> (batch_size, num_attn_head, seq_len, 1)
            'channel': (batch_size, seq_len, num_attn_head * head_size) -> (batch_size, num_attn_head, seq_len, head_size)
        """
        batch_size, seq_len, _ = x.shape

        gate = torch.sigmoid(self.W_g(x))

        # 门控监控：只统计 gate 的分布，不改变返回值（no_grad + detach，见 GateMonitor）
        if self.monitor is not None:
            self.monitor.update(gate)

        # 根据不同的 Gate 粒度，让gate与attn_output形状适配
        if self.gate_type == 'token':
            gate = gate.squeeze(-1)[:, None, :, None]
        elif self.gate_type == 'head':
            gate = gate.permute(0, 2, 1).unsqueeze(-1)
        else:  # 'channel'
            gate = gate.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).permute(0, 2, 1, 3)

        return gate
