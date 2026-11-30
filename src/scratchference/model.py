"""The whole text model: token ids in, logits out."""

from typing import NamedTuple

import torch
from torch import Tensor

from scratchference.config import Config
from scratchference.layer import attention_residual, forward_layer, loop_messages, opens_block, rms_norm, softcap
from scratchference.loading import Model, PhysicalLayer


class States(NamedTuple):
    """What one physical layer hands to the next."""

    hidden_states: Tensor  # [batch, sequence, hidden]
    block_states: Tensor  # [batch, sequence, blocks, hidden], saved at the block boundaries so far


def forward_model(config: Config, model: Model, token_ids: Tensor) -> Tensor:
    """Next-token logits [batch, sequence, unpadded vocab] at every position of `token_ids` [batch, sequence].

    The prelude runs once, the loop `loop_num_passes` times and the coda once. The first pass continues from the
    prelude. Every later pass restarts from what the prelude ended with, and receives messages made from the pass
    before it. The coda continues from the last pass.
    """
    eps = config.rms_norm_eps
    positions = torch.arange(token_ids.shape[1], device=token_ids.device)

    def apply(
        layers: list[PhysicalLayer], start: States, pass_index: int = 0, previous: States | None = None
    ) -> States:
        """Apply physical layers in order. `previous` is what the pass before this one ended with."""
        hidden_states, block_states = start
        for layer in layers:
            messages = None
            if previous is not None:
                messages = loop_messages(config, layer, previous.block_states, previous.hidden_states)
            output = forward_layer(config, layer, hidden_states, block_states, positions, pass_index, messages)
            if opens_block(config, layer.index):
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = output
        return States(hidden_states, block_states)

    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    prelude, loop, coda = model.layers[:start], model.layers[start:end], model.layers[end:]

    embedded = rms_norm(model.embedding[token_ids], eps) * model.embed_norm
    no_block_states = embedded.unsqueeze(-2)[..., :0, :]
    after_prelude = apply(prelude, States(embedded, no_block_states))
    after_pass = apply(loop, after_prelude)
    for pass_index in range(1, config.loop_num_passes):
        after_pass = apply(loop, after_prelude, pass_index, previous=after_pass)
    hidden_states, block_states = apply(coda, after_pass)

    hidden_states = attention_residual(model.output_query, block_states, hidden_states)
    hidden_states = rms_norm(hidden_states, eps) * model.norm
    return softcap(hidden_states @ model.unembedding.T, config.final_logit_softcapping)
