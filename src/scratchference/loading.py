"""Maps the checkpoint's tensor names onto the engine's weights."""

from dataclasses import dataclass
from os import PathLike

import torch
from safetensors import safe_open
from torch import Tensor

from scratchference.config import Config
from scratchference.experts import Experts


@dataclass
class PhysicalLayer:
    index: int
    # Keyed by the checkpoint's names, without the `model.llm.layers.{index}.` prefix.
    weights: dict[str, Tensor]
    experts: Experts
    # Attention-residual queries. A global layer has three for its attention, [3, hidden] in query, key, value order.
    # Physical layer 0 has none for its attention input.
    attn_query: Tensor | None
    mlp_query: Tensor
    # A loop layer's message queries, [4, hidden] in query, key, value and MLP order. Other layers have none.
    message_queries: Tensor | None = None


@dataclass
class Model:
    """The text model's weights."""

    embedding: Tensor  # [padded vocab, hidden]
    embed_norm: Tensor
    layers: list[PhysicalLayer]
    # The query of the final attention residual, over the block states and the last state.
    output_query: Tensor
    norm: Tensor
    unembedding: Tensor  # [unpadded vocab, hidden]


def load_model(checkpoint: str | PathLike, config: Config) -> Model:
    """Load the text model from a single-file safetensors checkpoint. Anything else in the file is never read."""
    layers = [load_layer(checkpoint, config, index) for index in range(config.num_hidden_layers)]
    with safe_open(checkpoint, framework="pt") as file:
        return Model(
            embedding=file.get_tensor("model.llm.embed.weight"),
            embed_norm=file.get_tensor("model.llm.embed_norm.weight"),
            layers=layers,
            output_query=file.get_tensor("model.llm.attn_res.output_query"),
            norm=file.get_tensor("model.llm.norm.weight"),
            # The checkpoint pads the unembedding past the real vocabulary. Those rows aren't read.
            unembedding=file.get_slice("model.llm.unembed.weight")[: config.unpadded_vocab_size],
        )


def load_layer(checkpoint: str | PathLike, config: Config, index: int) -> PhysicalLayer:
    """Load one physical layer from a single-file safetensors checkpoint."""
    prefix = f"model.llm.layers.{index}."
    with safe_open(checkpoint, framework="pt") as file:
        names = [name for name in file.keys() if name.startswith(prefix)]
        weights = {name.removeprefix(prefix): file.get_tensor(name) for name in names}
        # The checkpoint keeps these queries at model level. `attn_queries` starts at physical layer 1.
        attn_query = file.get_tensor(f"model.llm.attn_res.attn_queries.{index - 1}") if index > 0 else None
        mlp_query = file.get_tensor(f"model.llm.attn_res.mlp_queries.{index}")
        looped = config.loop_layer_index_start <= index < config.loop_layer_index_end
        message_queries = load_message_queries(file, index - config.loop_layer_index_start) if looped else None

    experts = Experts.take(weights)
    return PhysicalLayer(index, weights, experts, attn_query, mlp_query, message_queries)


def load_message_queries(file: safe_open, loop_index: int) -> Tensor:
    """The checkpoint keeps two model-level arrays with two rows per loop layer: query and MLP, then key and value."""
    rows = slice(2 * loop_index, 2 * loop_index + 2)
    query, mlp = file.get_tensor("model.llm.middle_cycle_cross_pass_queries")[rows]
    key, value = file.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")[rows]
    return torch.stack([query, key, value, mlp])
