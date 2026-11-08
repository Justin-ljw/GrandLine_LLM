from .module import TransformerModelProfile
from .config import ModelConfig

import json
import sys


def format_params(num_params: int) -> str:
    if num_params >= 1_000_000_000:
        return f"{num_params / 1_000_000_000:.2f}B"
    if num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.2f}M"
    if num_params >= 1_000:
        return f"{num_params / 1_000:.2f}K"
    return str(num_params)


def main():
    if len(sys.argv) < 2:
        print(f"usage: python -m llm_profiler.main <config.json>", file=sys.stderr)
        sys.exit(1)

    json_path = sys.argv[1]

    with open(json_path, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    model_config = ModelConfig(**data)
    model = TransformerModelProfile(model_config)

    total_params = model.total_params()

    print(f'architecture: {model_config.architecture_type}')
    print(f'total params: {total_params}')
    print(f'human_readable: {format_params(total_params)}')

    if model_config.is_moe:
        active_params = model.active_params()
        print(f'active params (per token): {active_params}')
        print(f'active human_readable: {format_params(active_params)}')
        print(
            f'moe: shared={model_config.n_shared_experts}, '
            f'routed={model_config.n_routed_experts}, '
            f'top_k={model_config.num_experts_per_tok}, '
            f'expert_intermediate={model_config.moe_intermediate_size} '
            f'(每个 token 激活 '
            f'{model_config.n_shared_experts + model_config.num_experts_per_tok}/'
            f'{model_config.n_shared_experts + model_config.n_routed_experts} 个专家)'
        )


if __name__ == "__main__":
    main()
