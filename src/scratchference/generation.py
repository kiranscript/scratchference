"""A prompt's token ids in, new token ids out: prefill, then sample and decode a token at a time."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from time import perf_counter

import torch
from torch import Tensor

from scratchference.cache import Cache, check_context_length, check_limits
from scratchference.config import Config
from scratchference.interventions import Interventions, Probe
from scratchference.loading import Model
from scratchference.model import NonFiniteLogitsError, forward_model, prefill


@dataclass(frozen=True)
class Sampling:
    """How the next token is picked. The defaults are a choice of this engine's: temperature 1.0, as in the
    checkpoint's `generation_config.json`, with top-p and top-k off.
    """

    temperature: float = 1.0  # 0 is greedy: always the most likely token
    top_p: float = 1.0  # sample from the smallest set of most likely tokens whose probabilities reach this
    top_k: int | None = None  # sample from this many most likely tokens at most

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature must be 0 or more, not {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be above 0 and at most 1, not {self.top_p}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, not {self.top_k}")


@dataclass
class Generation:
    token_ids: list[int]  # the new tokens, ending with the end-of-sequence token if that is what stopped them
    prefill_seconds: float  # running the prompt through the model and picking the first new token
    decode_seconds: float  # running each later new token's predecessor through the model and picking it


@torch.no_grad()
def generate(
    config: Config,
    model: Model,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    sampling: Sampling = Sampling(),
    generator: torch.Generator | None = None,
    *,
    interventions: Interventions | None = None,
    probe: Probe | None = None,
    use_cuda_graph: bool | None = None,
) -> Generation:
    """Continue a prompt until the end-of-sequence token, or for `max_new_tokens`.

    The prompt and `max_new_tokens` together must fit within the context cap. Sampling draws from `generator`, a CPU
    one, or torch's global one without it. The KV cache is this call's own, so a call that fails leaves nothing behind.
    Prefill stays eager; batch-1 decode uses CUDA graphs on CUDA unless `interventions`, `probe`, or
    `use_cuda_graph=False` forces eager fallback.
    """
    if not prompt_ids:
        raise ValueError("the prompt has no tokens")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be at least 1, not {max_new_tokens}")
    asked = f"{len(prompt_ids)} prompt tokens and up to {max_new_tokens} new ones"
    check_context_length(config, len(prompt_ids) + max_new_tokens, asked)
    use_graph = max_new_tokens > 1 and _should_use_cuda_graph(model, None, interventions, probe, use_cuda_graph)
    cache = Cache(config, global_capacity=len(prompt_ids) if use_graph else None)
    token_buf = torch.empty((1, 1), dtype=torch.long, device=model.embedding.device)

    # `sample` brings the logits to the CPU, so the clock is read only after the device has finished with them.
    start = perf_counter()
    logits = prefill(
        config,
        model,
        torch.tensor([prompt_ids], device=model.embedding.device),
        cache,
        interventions=interventions,
        probe=probe,
    )
    token_ids = [sample(logits[0, -1], sampling, generator)]
    prefilled = perf_counter()
    decoder_before = getattr(model, "_decode_graph", None)
    captured_before = 0.0 if decoder_before is None else decoder_before.capture_seconds
    while token_ids[-1] != config.eos_token_id and len(token_ids) < max_new_tokens:
        token_ids.append(
            decode_step(
                config,
                model,
                cache,
                token_buf,
                token_ids[-1],
                sampling,
                generator,
                interventions=interventions,
                probe=probe,
                use_cuda_graph=use_cuda_graph,
            )
        )
    if len(token_ids) > 1:
        decoder_after = getattr(model, "_decode_graph", None)
        captured_after = 0.0 if decoder_after is None else decoder_after.capture_seconds
        decode_seconds = max((perf_counter() - prefilled) - (captured_after - captured_before), 1e-9)
    else:
        decode_seconds = 0.0
    return Generation(token_ids, prefilled - start, decode_seconds)


def _should_use_cuda_graph(
    model: Model,
    token_buf: Tensor | None,
    interventions: Interventions | None,
    probe: Probe | None,
    use_cuda_graph: bool | None,
) -> bool:
    if interventions is not None or probe is not None or use_cuda_graph is False:
        return False
    supported = (
        model.embedding.device.type == "cuda"
        and (token_buf is None or token_buf.shape == (1, 1))
        and model.output_query.device == model.norm.device == model.unembedding.device
    )
    if use_cuda_graph is True and not supported:
        raise RuntimeError("CUDA graph decode requires CUDA, batch size 1, and output/norm/unembedding on one device")
    return supported


def decode_step(
    config: Config,
    model: Model,
    cache: Cache,
    token_buf: Tensor,
    token_id: int,
    sampling: Sampling = Sampling(),
    generator: torch.Generator | None = None,
    *,
    interventions: Interventions | None = None,
    probe: Probe | None = None,
    use_cuda_graph: bool | None = None,
) -> int:
    """Run one decode token without host syncs until sampling pulls the result."""
    if _should_use_cuda_graph(model, token_buf, interventions, probe, use_cuda_graph):
        from scratchference.cuda_graph import CudaGraphDecoder

        check_limits(config, cache.length, 1, 1)
        graph_key = replace(config, eos_token_id=0, prefill_chunk_size=0)
        decoder = getattr(model, "_decode_graph", None)
        if decoder is None or getattr(decoder, "_config_key", None) != graph_key:
            decoder = CudaGraphDecoder(config, model, token_buf=token_buf)
            decoder._config_key = graph_key  # type: ignore[attr-defined]
            model._decode_graph = decoder  # type: ignore[attr-defined]
        logits, finite, greedy_pair = decoder.step(cache, token_id)
        return _sample_checked(logits[0, -1], finite, sampling, generator, greedy_pair=greedy_pair)

    token_buf.fill_(token_id)
    logits, finite = forward_model(
        config,
        model,
        token_buf,
        cache,
        interventions=interventions,
        probe=probe,
        return_finite=True,
    )
    return _sample_checked(logits[0, -1], finite, sampling, generator)


def _sample_checked(
    logits: Tensor,
    finite: Tensor,
    sampling: Sampling = Sampling(),
    generator: torch.Generator | None = None,
    greedy_pair: Tensor | None = None,
) -> int:
    """Pick the next token and verify pre-softcap finiteness in a single device-to-host transfer."""
    if sampling.temperature == 0:
        pair = torch.stack([logits.argmax(), finite.to(torch.long)]) if greedy_pair is None else greedy_pair
        token, is_finite = pair.tolist()
        if not is_finite:
            raise NonFiniteLogitsError("the logits are not all finite before the softcap")
        return token
    row = torch.cat([logits.float(), finite.to(torch.float32).unsqueeze(0)]).cpu()
    if not bool(row[-1]):
        raise NonFiniteLogitsError("the logits are not all finite before the softcap")
    return sample(row[:-1], sampling, generator)


def sample(logits: Tensor, sampling: Sampling = Sampling(), generator: torch.Generator | None = None) -> int:
    """Pick a token from next-token logits [vocab].

    Temperature applies first, then top-k, then top-p to what top-k keeps, as in transformers. It samples on the CPU,
    so a CPU `generator` with the same seed repeats the choice whichever device the logits come from.
    """
    logits = logits.float().cpu()
    if sampling.temperature == 0:
        return int(logits.argmax())
    # Most likely first, so that top-k and top-p both keep a run from the start.
    logits, token_ids = (logits / sampling.temperature).sort(descending=True)
    if sampling.top_k is not None:
        logits, token_ids = logits[: sampling.top_k], token_ids[: sampling.top_k]
    probabilities = torch.softmax(logits, dim=-1)
    if sampling.top_p < 1:
        # A token stays while those more likely than it haven't reached top-p. The most likely one always does.
        before = probabilities.cumsum(0) - probabilities
        probabilities = probabilities.masked_fill(before >= sampling.top_p, 0.0)
    # `multinomial` takes the weights as they are: they needn't sum to 1.
    return int(token_ids[torch.multinomial(probabilities, 1, generator=generator)])
