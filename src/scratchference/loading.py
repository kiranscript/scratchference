"""Maps the checkpoint's tensor names onto the engine's weights."""

from dataclasses import dataclass
from os import PathLike

from safetensors import safe_open
from torch import Tensor

from scratchference.config import Config
from scratchference.experts import PlainExperts


@dataclass
class PhysicalLayer:
    index: int
    # Keyed by the checkpoint's names, without the `model.llm.layers.{index}.` prefix.
    weights: dict[str, Tensor]
    experts: PlainExperts
    # Attention-residual queries. Physical layer 0 has none for its attention input.
    attn_query: Tensor | None
    mlp_query: Tensor


def load_layer(checkpoint: str | PathLike, config: Config, index: int) -> PhysicalLayer:
    """Load one local, non-looped physical layer from a single-file safetensors checkpoint."""
    looped = config.loop_layer_index_start <= index < config.loop_layer_index_end
    if looped or index in config.global_layers:
        raise NotImplementedError(f"physical layer {index}: only local, non-looped layers are supported")

    prefix = f"model.llm.layers.{index}."
    with safe_open(checkpoint, framework="pt") as file:
        names = [name for name in file.keys() if name.startswith(prefix)]
        if f"{prefix}mlp.experts.w13_weight_scale" in names:
            raise NotImplementedError(f"physical layer {index}: quantized expert weights are not supported")
        weights = {name.removeprefix(prefix): file.get_tensor(name) for name in names}
        # The checkpoint keeps these queries at model level. `attn_queries` starts at physical layer 1.
        attn_query = file.get_tensor(f"model.llm.attn_res.attn_queries.{index - 1}") if index > 0 else None
        mlp_query = file.get_tensor(f"model.llm.attn_res.mlp_queries.{index}")

    experts = PlainExperts(weights.pop("mlp.experts.w13_weight"), weights.pop("mlp.experts.w2_weight"))
    return PhysicalLayer(index, weights, experts, attn_query, mlp_query)
