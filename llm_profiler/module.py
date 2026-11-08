from typing import Optional

from .config import ModelConfig


class RMSNormParams:
    def __init__(self, config: ModelConfig):
        self.config = config

    def total_params(self):
        return self.config.hidden_size


class AttentionParams:
    def __init__(self, config: ModelConfig):
        self.config = config

    def total_params(self):
        c = self.config

        Wq_params = c.hidden_size * c.num_attention_heads * c.head_size
        Wk_params = c.hidden_size * c.num_key_value_heads * c.head_size
        Wv_params = c.hidden_size * c.num_key_value_heads * c.head_size
        Wo_params = c.hidden_size * c.num_attention_heads * c.head_size

        # Gated Attention：W_g = Linear(hidden_size, out_dim, bias=True)
        # 与 model/attn_output_gate.py 保持一致，权重 + 偏置都要计入
        if c.attn_gate_type == 'none':
            gate_params = 0
        elif c.attn_gate_type == 'token':
            gate_params = c.hidden_size * 1 + 1
        elif c.attn_gate_type == 'head':
            gate_params = c.hidden_size * c.num_attention_heads + c.num_attention_heads
        elif c.attn_gate_type == 'channel':
            out_dim = c.num_attention_heads * c.head_size
            gate_params = c.hidden_size * out_dim + out_dim
        else:
            gate_params = 0

        return Wq_params + Wk_params + Wv_params + Wo_params + gate_params


class FFNParams:
    """
    标准 SwiGLU FFN 的参数量：gate_proj + up_proj + down_proj（均无 bias）。

    Dense 架构使用 config.intermediate_size；
    MoE 架构下每个专家使用 config.moe_intermediate_size。
    """

    def __init__(self, config: ModelConfig, intermediate_size: Optional[int] = None):
        self.config = config
        if intermediate_size is None:
            intermediate_size = config.intermediate_size
        if intermediate_size is None:
            raise ValueError("FFN intermediate_size 未设置")
        self.intermediate_size = intermediate_size

    def total_params(self):
        return 3 * self.config.hidden_size * self.intermediate_size


class MoERouterParams:
    """路由门控：nn.Linear(hidden_size, n_routed_experts, bias=False)"""

    def __init__(self, config: ModelConfig):
        self.config = config

    def total_params(self):
        return self.config.hidden_size * self.config.n_routed_experts


class MoEParams:
    """
    DeepSeekMoE 风格的前馈层参数量：

        total = router + n_shared_experts * expert + n_routed_experts * expert

    同时提供 active_params()：每个 token 实际激活的参数量
        active = router + n_shared_experts * expert + num_experts_per_tok * expert
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.router_params = MoERouterParams(config)
        self.shared_expert_params = FFNParams(config, config.moe_intermediate_size)
        self.routed_expert_params = FFNParams(config, config.moe_intermediate_size)

    def total_params(self):
        return (
            self.router_params.total_params()
            + self.config.n_shared_experts * self.shared_expert_params.total_params()
            + self.config.n_routed_experts * self.routed_expert_params.total_params()
        )

    def active_params(self):
        return (
            self.router_params.total_params()
            + self.config.n_shared_experts * self.shared_expert_params.total_params()
            + self.config.num_experts_per_tok * self.routed_expert_params.total_params()
        )


class TransformerBlockParams:
    def __init__(self, config: ModelConfig):
        self.config = config

        self.pre_attn_norm_params = RMSNormParams(config)
        self.attn_params = AttentionParams(config)
        self.pre_ffn_norm_params = RMSNormParams(config)

        if config.is_moe:
            self.ffn_params = MoEParams(config)
        else:
            self.ffn_params = FFNParams(config)

    def total_params(self):
        return (
            self.pre_attn_norm_params.total_params()
            + self.attn_params.total_params()
            + self.pre_ffn_norm_params.total_params()
            + self.ffn_params.total_params()
        )

    def active_params(self):
        """每个 token 在该 block 中实际激活的参数量（Dense 等于 total_params）。"""
        if self.config.is_moe:
            return (
                self.pre_attn_norm_params.total_params()
                + self.attn_params.total_params()
                + self.pre_ffn_norm_params.total_params()
                + self.ffn_params.active_params()
            )
        return self.total_params()


class EmbeddingParams:
    def __init__(self, config: ModelConfig):
        self.config = config

    def total_params(self):
        return self.config.vocab_size * self.config.hidden_size


class TransformerModelProfile:
    def __init__(self, config: ModelConfig):
        self.config = config

        self.embedding_params = EmbeddingParams(config)
        self.transformer_block_params = TransformerBlockParams(config)
        self.final_norm_params = RMSNormParams(config)

    def total_params(self):
        """模型全部参数量（含所有 MoE 专家，以及 tied embedding/lm_head 只计一次）。"""
        return (
            self.embedding_params.total_params()
            + self.config.num_hidden_layers * self.transformer_block_params.total_params()
            + self.final_norm_params.total_params()
        )

    def active_params(self):
        """
        每个 token 前向时实际激活的参数量。
        Dense 架构与 total_params() 相同；MoE 架构只计 top-k 路由专家。
        """
        return (
            self.embedding_params.total_params()
            + self.config.num_hidden_layers * self.transformer_block_params.active_params()
            + self.final_norm_params.total_params()
        )
