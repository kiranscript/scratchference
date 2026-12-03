"""The whole text model: token ids in, logits out."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import torch
from torch import Tensor

from scratchference import decode_kernels
from scratchference.cache import Cache, check_limits
from scratchference.config import Config
from scratchference.interventions import Interventions, Probe
from scratchference.layer import (
    attention_residual,
    block_states_after,
    forward_layer,
    loop_messages,
    softcap,
)
from scratchference.loading import Model, PhysicalLayer
from scratchference.precision import linear


class NonFiniteLogitsError(FloatingPointError):
    """A logit was infinite or not a number before the final softcap, which would have hidden it."""


class States(NamedTuple):
    """What one physical layer hands to the next."""

    hidden_states: Tensor  # [batch, sequence, hidden]
    block_states: Tensor  # [batch, sequence, blocks, hidden], saved at the block boundaries so far


class LayerApplication(NamedTuple):
    """One execution of a physical layer in a forward pass: what it received and what it returned."""

    layer_index: int
    pass_index: int
    hidden_states: Tensor
    block_states: Tensor
    messages: Tensor | None
    positions: Tensor
    output: Tensor


def forward_model(
    config: Config,
    model: Model,
    token_ids: Tensor,
    cache: Cache | None = None,
    logits_for_last: int | None = None,
    observe: Callable[[LayerApplication], None] | None = None,
    interventions: Interventions | None = None,
    probe: Probe | None = None,
    return_finite: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Next-token logits [batch, sequence, unpadded vocab] at the positions of `token_ids` [batch, sequence].

    The prelude runs once, the loop `loop_num_passes` times and the coda once. The first pass continues from the
    prelude. Every later pass restarts from what the prelude ended with, and receives messages made from the pass
    before it. The coda continues from the last pass.

    With a `cache`, `token_ids` continue the sequences it has seen, and it takes them in. Only the last
    `logits_for_last` positions get logits, all of them by default. `observe` is called with every layer application
    as it finishes. `interventions` alters loop execution for ablation and routing studies; None runs unmodified.
    """
    if interventions is not None:
        interventions.validate_for(config)
    if cache is not None and (flush := getattr(cache, "_flush_graph", None)) is not None:
        flush()
    past = 0 if cache is None else cache.length
    positions = torch.arange(past, past + token_ids.shape[1], device=token_ids.device)
    pass_kv: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}
    pass_routes: dict[tuple[int, int], Tensor] = {}

    def store_kv(key: tuple[int, int], k: Tensor, v: Tensor) -> None:
        pass_kv[key] = (k, v)

    def store_route(key: tuple[int, int], chosen: Tensor) -> None:
        pass_routes[key] = chosen

    def apply(
        layers: list[PhysicalLayer], start: States, pass_index: int = 0, previous: States | None = None
    ) -> States:
        """Apply physical layers in order. `previous` is what the pass before this one ended with."""
        hidden_states, block_states = start
        for layer in layers:
            # The next layer may be on the other device.
            hidden_states, block_states = hidden_states.to(layer.device), block_states.to(layer.device)
            messages = None
            if previous is not None:
                messages = loop_messages(config, layer, previous.block_states, previous.hidden_states)
            shared_kv = record_kv = shared_chosen = record_chosen = None
            if interventions is not None:
                kv_source = interventions.kv_source_for(config, layer.index, pass_index)
                if kv_source is not None:
                    shared_kv = pass_kv[(layer.index, kv_source)]
                elif interventions.kv_needed_by_later_pass(config, layer.index, pass_index):
                    record_kv = partial(store_kv, (layer.index, pass_index))
                route_source = interventions.route_source_for(config, layer.index, pass_index)
                if route_source is not None:
                    shared_chosen = pass_routes[(layer.index, route_source)]
                elif interventions.route_needed_by_later_pass(config, layer.index, pass_index):
                    record_chosen = partial(store_route, (layer.index, pass_index))
            layer_probe = probe if (probe is not None and Interventions.in_loop(config, layer.index)) else None
            output = forward_layer(
                config,
                layer,
                hidden_states,
                block_states,
                positions,
                pass_index,
                messages,
                cache,
                interventions=interventions,
                shared_kv=shared_kv,
                record_kv=record_kv,
                shared_chosen=shared_chosen,
                record_chosen=record_chosen,
                probe=layer_probe,
                check_positions=False,
            )
            if observe is not None:
                observe(
                    LayerApplication(
                        layer.index, pass_index, hidden_states, block_states, messages, positions, output
                    )
                )
            block_states = block_states_after(config, layer.index, block_states, hidden_states)
            hidden_states = output
        return States(hidden_states, block_states)

    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    prelude, loop, coda = model.layers[:start], model.layers[start:end], model.layers[end:]

    embedded = embed(config, model, token_ids)
    no_block_states = embedded.unsqueeze(-2)[..., :0, :]
    after_prelude = apply(prelude, States(embedded, no_block_states))
    after_pass = apply(loop, after_prelude)
    for pass_index in range(1, config.loop_num_passes):
        after_pass = apply(loop, after_prelude, pass_index, previous=after_pass)
    hidden_states, block_states = apply(coda, after_pass)

    device = model.output_query.device
    hidden_states, block_states = hidden_states.to(device), block_states.to(device)
    if logits_for_last is not None:
        first = max(token_ids.shape[1] - logits_for_last, 0)
        hidden_states, block_states = hidden_states[:, first:], block_states[:, first:]
    hidden_states = attention_residual(model.output_query, block_states, hidden_states)
    return unembed(config, model, hidden_states, return_finite=return_finite)


def embed(config: Config, model: Model, token_ids: Tensor) -> Tensor:
    """The first states [batch, sequence, hidden]: the tokens' embeddings, normed and rounded to the compute
    precision.
    """
    raw = model.embedding[token_ids.to(model.embedding.device)].float()
    return decode_kernels.rms_norm(raw, config.rms_norm_eps, model.embed_norm, round_dtype=model.layers[0].compute_dtype)


def unembed(
    config: Config, model: Model, hidden_states: Tensor, return_finite: bool = False
) -> Tensor | tuple[Tensor, Tensor]:
    """The final norm, the unembedding and the softcap: states [..., hidden] to logits [..., unpadded vocab].

    The norm's output is rounded to the compute precision, and the projection runs in the compute precision with FP32
    accumulation (matching the reference). Overflow becomes non-finite logits and is caught before the softcap. When
    `return_finite` is set, returns `(logits, finite)` so the caller can fold the check into its own host transfer.
    """
    normed = decode_kernels.rms_norm(
        hidden_states.to(model.norm.device), config.rms_norm_eps, model.norm, out_dtype=model.layers[-1].compute_dtype
    )
    logits = linear(normed, model.unembedding)
    finite = torch.isfinite(logits).all()
    capped = softcap(logits, config.final_logit_softcapping)
    if return_finite:
        return capped, finite
    if not finite:
        raise NonFiniteLogitsError("the logits are not all finite before the softcap")
    return capped


def prefill(
    config: Config,
    model: Model,
    token_ids: Tensor,
    cache: Cache,
    interventions: Interventions | None = None,
    probe: Probe | None = None,
) -> Tensor:
    """Run a prompt, or more of a sequence, through the model a chunk at a time, into the `cache`.

    Returns the next-token logits [batch, 1, unpadded vocab] after the last token.
    """
    # The whole of it, so that a prompt that is too long fails before any of it has run.
    check_limits(config, cache.length, *token_ids.shape)
    *earlier, last = token_ids.split(config.prefill_chunk_size, dim=1)
    for chunk in earlier:
        forward_model(config, model, chunk, cache, logits_for_last=0, interventions=interventions, probe=probe)
    return forward_model(config, model, last, cache, logits_for_last=1, interventions=interventions, probe=probe)
