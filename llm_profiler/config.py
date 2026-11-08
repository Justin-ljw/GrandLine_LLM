from typing import Optional


class ModelConfig:
    model_type = "grandline"

    """
    模型配置类（同时兼容 Dense 与 MoE 架构）

    参数说明：
        hidden_size: 隐藏层维度
        num_hidden_layers: Transformer-Decoder 层数
        num_attention_heads: 注意力Query头数
        num_key_value_heads: KV 头数（用于 Grouped Query Attention）
        head_size: 每个头的维度；为 None 时由 hidden_size // num_attention_heads 推导
        intermediate_size: Dense 架构 FFN 中间层维度（MoE 架构下不生效）
        vocab_size: 词表大小
        attn_gate_type: gate attn的粒度，只能是("none", "token", "head", "channel")之一，其中"none"表示不使用gate

        architecture_type: 架构类型，"dense" 或 "moe"；
                          为 None 时根据是否传入 MoE 专家参数自动推断
        moe_intermediate_size: MoE 每个专家的 FFN 中间层维度
        n_shared_experts: 共享专家数量（每个 token 必激活）
        n_routed_experts: 路由专家数量
        num_experts_per_tok: 每个 token 激活的路由专家数量（top-k）
        moe_aux_loss_coef: 路由负载均衡损失权重（不影响参数量，仅作为配置项保留）
    """

    # 这些参数只要被显式传入，就说明调用方想描述一个 MoE 模型
    _MOE_ONLY_ARGS = (
        "moe_intermediate_size",
        "n_shared_experts",
        "n_routed_experts",
        "num_experts_per_tok",
    )

    def __init__(
        self,
        # 模型核心架构参数（0.1B 标准配置）
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        head_size: Optional[int] = None,
        intermediate_size: int = 2048,
        vocab_size: int = 15000,
        attn_gate_type: str = 'none',

        # 架构类型与 MoE 配置（默认值与 model/config_moe.py 保持一致）
        architecture_type: Optional[str] = None,
        moe_intermediate_size: Optional[int] = None,
        n_shared_experts: Optional[int] = None,
        n_routed_experts: Optional[int] = None,
        num_experts_per_tok: Optional[int] = None,
        moe_aux_loss_coef: float = 0.01,

        **kwargs
    ):
        # 兼容直接从 HuggingFace 配置 dump 出来的 JSON：
        # model_type / architectures / torch_dtype 等与参数量无关的字段直接忽略
        self.extra_config = kwargs

        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads 必须被 num_key_value_heads 整除")

        # head_size 与 model/config.py 的处理方式保持一致：
        # 默认由 hidden_size // num_attention_heads 推导，显式传入时必须与推导值一致
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f'hidden_size={hidden_size} 不能被 num_attention_heads={num_attention_heads} 整除，无法推导 head_size'
            )
        computed_head_size = hidden_size // num_attention_heads
        if head_size is None:
            head_size = computed_head_size
        elif head_size != computed_head_size:
            raise ValueError(
                f'head_size={head_size} 与推导值 hidden_size // num_attention_heads={computed_head_size} 不一致'
            )
        self.head_size = head_size

        # Gated Attention
        if attn_gate_type not in ("none", "token", "head", "channel"):
            raise ValueError(f'Invalid attn_gate_type={attn_gate_type}')
        self.attn_gate_type = attn_gate_type

        self.vocab_size = vocab_size

        # ===== 架构推断与 MoE 配置 =====
        moe_args_provided = any(
            value is not None for value in (
                moe_intermediate_size,
                n_shared_experts,
                n_routed_experts,
                num_experts_per_tok,
            )
        )

        if architecture_type is None:
            # 未显式指定时：传入了任意 MoE 专有参数（例如加载 MoE 模型 dump 的配置）即视为 MoE
            architecture_type = "moe" if moe_args_provided else "dense"
        if architecture_type not in ("dense", "moe"):
            raise ValueError(f'Invalid architecture_type={architecture_type}，只能是 "dense" 或 "moe"')

        self.architecture_type = architecture_type

        if self.is_moe:
            # 未传的专家超参回落到 GrandLineMoEConfig 的默认值
            self.moe_intermediate_size = 512 if moe_intermediate_size is None else moe_intermediate_size
            self.n_shared_experts = 1 if n_shared_experts is None else n_shared_experts
            self.n_routed_experts = 15 if n_routed_experts is None else n_routed_experts
            self.num_experts_per_tok = 3 if num_experts_per_tok is None else num_experts_per_tok

            if self.moe_intermediate_size <= 0:
                raise ValueError(f'moe_intermediate_size 必须为正数，当前为 {self.moe_intermediate_size}')
            if self.n_shared_experts < 0:
                raise ValueError(f'n_shared_experts 不能为负数，当前为 {self.n_shared_experts}')
            if self.n_routed_experts <= 0:
                raise ValueError(f'n_routed_experts 必须为正数，当前为 {self.n_routed_experts}')
            if not 0 < self.num_experts_per_tok <= self.n_routed_experts:
                raise ValueError(
                    f'num_experts_per_tok={self.num_experts_per_tok} 必须满足 '
                    f'0 < num_experts_per_tok <= n_routed_experts({self.n_routed_experts})'
                )

            # Dense 的 intermediate_size 对 MoE 不生效
            self.intermediate_size = None
        else:
            self.moe_intermediate_size = None
            self.n_shared_experts = 0
            self.n_routed_experts = 0
            self.num_experts_per_tok = 0
            self.intermediate_size = intermediate_size

        self.moe_aux_loss_coef = moe_aux_loss_coef

    @property
    def is_moe(self) -> bool:
        return self.architecture_type == "moe"
