from transformers import PretrainedConfig

class GrandLineMoEConfig(PretrainedConfig):
    model_type = "grandline"
    
    """
    GrandLine 模型配置类
    
    参数说明：
        hidden_size: 隐藏层维度
        num_hidden_layers: Transformer-Decoder 层数
        num_attention_heads: 注意力Query头数
        num_key_value_heads: KV 头数（用于 Grouped Query Attention）
        head_size: 每个头的维度，由 hidden_size // num_attention_heads 推导（默认 64）
        intermediate_size: FFN 中间层维度
        vocab_size: 词表大小
        num_experts: MoE专家数量
        max_position_embeddings: 最大序列长度
        rope_theta: RoPE 基础频率
        hidden_act: 激活函数类型
        dropout: Dropout 比例
        weight_decay: 权重衰减系数
        rms_norm_eps: RMSNorm 的 epsilon
        bos_token_id: 开始 token ID
        eos_token_id: 结束 token ID
        flash_attn: 是否启用 Flash Attention

        # Gated Attention
        attn_gate_type: gate attn的粒度，只能是("none", "token", "head", "channel")之一
        attn_gate_init_bias: W_gate 的初始偏置值
        enable_gate_monitor: 是否启用门控监控。开启后会统计每层注意力输出门控的分布
                             （mean/std/min/max、接近 0/1 的比例），具体逻辑见
                             model/attn_output_gate.py 中的 GateMonitor
    """
    
    def __init__(
        self,
        # 模型核心架构参数（0.1B 标准配置）
        hidden_size: int = 768, 
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        # head_size 不再独立配置：默认由 hidden_size // num_attention_heads 推导（默认 768 // 12 = 64，与原默认值一致）
        head_size: int = None,

        # ===== 前馈网络 & MoE 配置 =====
        # 原 Dense 的 intermediate_size 是 2048。
        # 在 DeepSeekMoE 中，我们将专家体积缩小为原来的 1/4
        moe_intermediate_size: int = 512, 
        
        n_shared_experts: int = 1,         # 共享专家数量（每个 token 必激活，捕捉常识）
        n_routed_experts: int = 15,        # 路由专家数量（独立专家）
        num_experts_per_tok: int = 3,      # top-k 激活：每个 token 从 15 个路由专家中选 3 个
        
        # 可选：路由负载均衡损失权重
        moe_aux_loss_coef: float = 0.01,
        
        vocab_size: int = 15000,
        
        # 位置编码
        max_position_embeddings: int = 32768,
        rope_theta: float = 10000.0,
        
        # 激活函数和正则化
        hidden_act: str = 'silu',
        dropout: float = 0.0,
        rms_norm_eps: float = 1e-05,
        
        # 特殊token
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        
        # flash注意力机制
        flash_attn: bool = True,

        # Gated Attention
        attn_gate_type: str = 'none',
        attn_gate_init_bias: float = 4.0,
        enable_gate_monitor: bool = False,

        **kwargs):
            super().__init__(**kwargs)
            
            self.hidden_size = hidden_size
            self.num_hidden_layers = num_hidden_layers
            self.num_attention_heads = num_attention_heads
            self.num_key_value_heads = num_key_value_heads
            # head_size 必须等于 hidden_size // num_attention_heads：
            # 先校验能整除，再推导 head_size；若显式传入的值与推导值不符则报错，避免后续 Gated Attention 维度错乱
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

            self.moe_intermediate_size = moe_intermediate_size
            self.n_shared_experts = n_shared_experts
            self.n_routed_experts = n_routed_experts
            self.num_experts_per_tok = num_experts_per_tok
            self.moe_aux_loss_coef = moe_aux_loss_coef
            
            self.vocab_size = vocab_size
            self.max_position_embeddings = max_position_embeddings
            self.rope_theta = rope_theta
            self.hidden_act = hidden_act
            self.dropout = dropout
            self.rms_norm_eps = rms_norm_eps
            self.bos_token_id = bos_token_id
            self.eos_token_id = eos_token_id
            self.flash_attn = flash_attn

            # Gated Attention（校验规则与 GrandLineConfig 保持一致）
            if attn_gate_type not in ("none", "token", "head", "channel"):
                raise ValueError(f'Invalid attn_gate_type={attn_gate_type}')
            self.attn_gate_type = attn_gate_type
            self.attn_gate_init_bias = attn_gate_init_bias
            # 门控监控开关：开启后 AttnOutputGate 会在 forward 中记录 gate 统计（见 GateMonitor）
            self.enable_gate_monitor = bool(enable_gate_monitor)

    
    
    