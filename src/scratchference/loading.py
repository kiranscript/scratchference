"""Maps the checkpoint's tensor names onto the engine's weights."""

from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike

import torch
from safetensors import safe_open
from torch import Tensor

from scratchference.config import Config
from scratchference.experts import Experts
from scratchference.precision import COMPUTE_PRECISION_WEIGHTS

# Weights that multiply the same input, loaded as rows of one tensor so that one matmul can compute them without a copy
# (see `joined_rows`). The key and value projections lead: a loop layer with messages projects them from other inputs
# and joins only the rest.
JOINED_WEIGHTS = (
    tuple(f"attn.{name}.weight" for name in ("wk_dv", "wv_dv", "wq_du", "wr_du", "attn_sink_proj", "gate_attn")),
    *((f"controllers.{name}.forget_weight", f"controllers.{name}.gain_weight") for name in ("attn", "k", "v", "mlp")),
)


@dataclass(frozen=True)
class Placement:
    """Which device holds which weights, and the compute precision. By default, everything on the CPU in FP32.

    The embedding and the physical layers before `split` go on the first device. The other layers, the final attention
    residual and norm, and the unembedding go on the second.
    """

    first_device: str = "cpu"
    second_device: str = "cpu"
    split: int = 13
    compute_dtype: torch.dtype = torch.float32

    def device_of(self, layer_index: int) -> str:
        return self.first_device if layer_index < self.split else self.second_device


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

    @property
    def device(self) -> torch.device:
        return self.mlp_query.device

    @property
    def compute_dtype(self) -> torch.dtype:
        """The compute precision, as the layer's weights show it."""
        return self.weights["attn.wq_du.weight"].dtype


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


def load_model(checkpoint: str | PathLike, config: Config, placement: Placement = Placement()) -> Model:
    """Load the text model from a single-file safetensors checkpoint. Anything else in the file is never read.

    The file is memory-mapped: what stays on the CPU in its stored dtype is read only when it is used.
    """
    layers = [load_layer(checkpoint, config, index, placement) for index in range(config.num_hidden_layers)]
    first, second = placement.first_device, placement.second_device
    with safe_open(checkpoint, framework="pt") as file:
        # The checkpoint pads the unembedding past the real vocabulary. Those rows aren't read.
        unembedding = file.get_slice("model.llm.unembed.weight")[: config.unpadded_vocab_size].to(
            placement.compute_dtype
        )
        if not unembedding.isfinite().all():
            raise ValueError(f"the unembedding is not all finite after converting to {placement.compute_dtype}")
        return Model(
            embedding=file.get_tensor("model.llm.embed.weight").to(first),
            embed_norm=file.get_tensor("model.llm.embed_norm.weight").to(first, torch.float32),
            layers=layers,
            output_query=file.get_tensor("model.llm.attn_res.output_query").to(second, torch.float32),
            norm=file.get_tensor("model.llm.norm.weight").to(second, torch.float32),
            unembedding=unembedding.to(second),
        )


def load_layer(
    checkpoint: str | PathLike, config: Config, index: int, placement: Placement = Placement()
) -> PhysicalLayer:
    """Load one physical layer from a single-file safetensors checkpoint onto its device."""
    prefix = f"model.llm.layers.{index}."
    device = placement.device_of(index)
    with safe_open(checkpoint, framework="pt") as file:

        def query(name: str) -> Tensor:
            return file.get_tensor(f"model.llm.attn_res.{name}").to(device, torch.float32)

        weights, packed = {}, {}
        for name in file.keys():
            if not name.startswith(prefix):
                continue
            short_name, tensor = name.removeprefix(prefix), file.get_tensor(name)
            if short_name.startswith("mlp.experts."):
                packed[short_name] = tensor.to(device)
            else:
                dtype = placement.compute_dtype if short_name in COMPUTE_PRECISION_WEIGHTS else torch.float32
                weights[short_name] = tensor.to(device, dtype)
        # The checkpoint keeps these queries at model level. `attn_queries` starts at physical layer 1.
        attn_query = query(f"attn_queries.{index - 1}") if index > 0 else None
        mlp_query = query(f"mlp_queries.{index}")
        looped = config.loop_layer_index_start <= index < config.loop_layer_index_end
        message_queries = None
        if looped:
            message_queries = load_message_queries(file, index - config.loop_layer_index_start).to(device)

    _join(weights)
    experts = Experts.take(packed, placement.compute_dtype)
    return PhysicalLayer(index, weights, experts, attn_query, mlp_query, message_queries)


def _join(weights: dict[str, Tensor]) -> None:
    """Move each group of `JOINED_WEIGHTS` into one tensor, leaving every name a view of its rows."""
    for names in JOINED_WEIGHTS:
        if all(name in weights for name in names):
            parts = [weights[name] for name in names]
            weights.update(zip(names, torch.cat(parts).split([len(part) for part in parts])))


def joined_rows(parts: Sequence[Tensor]) -> Tensor | None:
    """`parts` stacked along their rows, as a view, if their rows follow one another in the same memory."""
    first = parts[0]
    storage, end = first.untyped_storage().data_ptr(), first.storage_offset()
    for part in parts:
        if (
            part.untyped_storage().data_ptr() != storage
            or part.storage_offset() != end
            or part.dtype != first.dtype
            or part.shape[1:] != first.shape[1:]
            or not part.is_contiguous()
        ):
            return None
        end += part.numel()
    # Not through the view's base: under `torch.inference_mode`, PyTorch doesn't record one.
    return first.as_strided((sum(map(len, parts)), *first.shape[1:]), first.stride(), first.storage_offset())


def load_message_queries(file: safe_open, loop_index: int) -> Tensor:
    """The checkpoint keeps two model-level arrays with two rows per loop layer: query and MLP, then key and value."""
    rows = slice(2 * loop_index, 2 * loop_index + 2)
    query, mlp = file.get_tensor("model.llm.middle_cycle_cross_pass_queries")[rows]
    key, value = file.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")[rows]
    return torch.stack([query, key, value, mlp]).float()
