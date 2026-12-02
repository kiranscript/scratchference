"""Perplexity on a passage: how surprised the model is by each token, given those before it. The passage runs through
the model a prefill chunk at a time, with logits at every position.
"""

import contextlib
import math
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import Tensor

from scratchference import model as model_mod
from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.layer import rms_norm, softcap
from scratchference.loading import Model
from scratchference.model import forward_model
from scratchference.precision import linear, rounded

FP32_COMPARE_ROWS_PER_CHUNK = 16384


def _fp32_unembed_diff(config: Config, model: Model, hidden_states: Tensor, logits: Tensor) -> dict[str, float | int]:
    """Compare compute-precision `logits` against a chunked FP32 projection on `hidden_states`."""
    hidden = rms_norm(hidden_states.to(model.norm.device), config.rms_norm_eps) * model.norm
    hidden = rounded(hidden, model.layers[-1].compute_dtype)
    max_abs = 0.0
    sum_abs = 0.0
    best_val = torch.full(logits.shape[:-1], float("-inf"), device=logits.device, dtype=torch.float32)
    best_idx = torch.zeros(logits.shape[:-1], device=logits.device, dtype=torch.long)
    offset = 0
    for chunk in model.unembedding.split(FP32_COMPARE_ROWS_PER_CHUNK):
        fp32_chunk = softcap(linear(hidden, chunk.float()), config.final_logit_softcapping)
        diff = (logits[..., offset : offset + chunk.shape[0]] - fp32_chunk).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        sum_abs += float(diff.sum().item())
        chunk_max, chunk_idx = fp32_chunk.max(dim=-1)
        better = chunk_max > best_val
        best_val = torch.where(better, chunk_max, best_val)
        best_idx = torch.where(better, offset + chunk_idx, best_idx)
        offset += chunk.shape[0]
    return {
        "tokens": math.prod(logits.shape[:-1]),
        "max_abs": max_abs,
        "sum_abs": sum_abs,
        "top1_matches": int((logits.argmax(-1) == best_idx).sum().item()),
    }


@contextlib.contextmanager
def _capture_fp32_unembed_diff(model: Model, records: list[dict[str, float | int]], compare_seconds: list[float]):
    original = model_mod.unembed

    def wrapped(cfg: Config, mdl: Model, hidden_states: Tensor, *args, **kwargs) -> Tensor:
        logits = original(cfg, mdl, hidden_states, *args, **kwargs)
        if mdl is model:
            started = perf_counter()
            records.append(_fp32_unembed_diff(cfg, mdl, hidden_states, logits))
            compare_seconds[0] += perf_counter() - started
        return logits

    model_mod.unembed = wrapped
    try:
        yield
    finally:
        model_mod.unembed = original


@torch.inference_mode()
def measure_perplexity(
    config: Config,
    model: Model,
    token_ids: list[int],
    from_position: int = 0,
    compare_fp32_unembed: bool = False,
) -> dict:
    """The perplexity of the predictions made at positions `from_position` and later, and over all positions.

    The prediction made at a position is of the next token, so a passage's first token is never predicted. When
    `compare_fp32_unembed` is true, also records how the compute-precision unembedding's logits differ from an FP32
    projection across the passage.
    """
    predictions = len(token_ids) - 1
    if from_position >= predictions:
        raise ValueError(
            f"a passage of {len(token_ids)} tokens makes no prediction at position {from_position} or later"
        )
    passage = torch.tensor([token_ids], device=model.embedding.device)
    cache = Cache(config)
    losses = []
    diffs: list[dict[str, float | int]] = []
    compare_seconds = [0.0]
    ctx = (
        _capture_fp32_unembed_diff(model, diffs, compare_seconds)
        if compare_fp32_unembed
        else contextlib.nullcontext()
    )
    started = perf_counter()
    with ctx:
        for first in range(0, passage.shape[1], config.prefill_chunk_size):
            logits = forward_model(config, model, passage[:, first : first + config.prefill_chunk_size], cache)[0]
            targets = passage[0, first + 1 : first + 1 + len(logits)].to(logits.device)
            # The loss is brought to the CPU, so the clock is read only after the device has finished.
            losses.append(F.cross_entropy(logits[: len(targets)], targets, reduction="none").double().cpu())
    seconds = max(perf_counter() - started - compare_seconds[0], 1e-9)
    losses = torch.cat(losses)

    result: dict = {
        "tokens": len(token_ids),
        "from_position": from_position,
        "predicted_tokens": predictions - from_position,
        "perplexity": math.exp(losses[from_position:].mean()),
        "perplexity_all_positions": math.exp(losses.mean()),
        "seconds": round(seconds, 2),
        "tokens_per_second": len(token_ids) / seconds,
    }
    if compare_fp32_unembed:
        total_tokens = int(sum(d["tokens"] for d in diffs))
        result["unembedding_fp32_diff"] = {
            "tokens": total_tokens,
            "max_abs_difference": max(float(d["max_abs"]) for d in diffs),
            "mean_abs_difference": (
                sum(float(d["sum_abs"]) for d in diffs) / (total_tokens * config.unpadded_vocab_size)
            ),
            "top1_agreement": sum(int(d["top1_matches"]) for d in diffs) / total_tokens,
        }
    return result


@torch.inference_mode()
def measure_unembedding_fp32_diff(config: Config, model: Model, token_ids: list[int]) -> dict[str, float | int]:
    """Compare the model's unembedding logits against a chunked FP32 projection across `token_ids`."""
    return measure_perplexity(config, model, token_ids, compare_fp32_unembed=True)["unembedding_fp32_diff"]
