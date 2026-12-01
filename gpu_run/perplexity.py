"""Perplexity on a passage: how surprised the model is by each token, given those before it. The passage runs through
the model a prefill chunk at a time, with logits at every position.
"""

import math
from time import perf_counter

import torch
import torch.nn.functional as F

from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.loading import Model
from scratchference.model import forward_model


@torch.inference_mode()
def measure_perplexity(config: Config, model: Model, token_ids: list[int], from_position: int = 0) -> dict:
    """The perplexity of the predictions made at positions `from_position` and later, and over all positions.

    The prediction made at a position is of the next token, so a passage's first token is never predicted.
    """
    predictions = len(token_ids) - 1
    if from_position >= predictions:
        raise ValueError(
            f"a passage of {len(token_ids)} tokens makes no prediction at position {from_position} or later"
        )
    passage = torch.tensor([token_ids], device=model.embedding.device)
    cache = Cache(config)
    losses = []
    started = perf_counter()
    for first in range(0, passage.shape[1], config.prefill_chunk_size):
        logits = forward_model(config, model, passage[:, first : first + config.prefill_chunk_size], cache)[0]
        targets = passage[0, first + 1 : first + 1 + len(logits)].to(logits.device)
        # The loss is brought to the CPU, so the clock is read only after the device has finished.
        losses.append(F.cross_entropy(logits[: len(targets)], targets, reduction="none").double().cpu())
    seconds = perf_counter() - started
    losses = torch.cat(losses)

    return {
        "tokens": len(token_ids),
        "from_position": from_position,
        "predicted_tokens": predictions - from_position,
        "perplexity": math.exp(losses[from_position:].mean()),
        "perplexity_all_positions": math.exp(losses.mean()),
        "seconds": round(seconds, 2),
        "tokens_per_second": len(token_ids) / seconds,
    }
