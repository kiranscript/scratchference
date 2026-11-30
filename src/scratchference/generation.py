"""A prompt's token ids in, new token ids out: prefill, then sample and decode a token at a time."""

from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.loading import Model
from scratchference.model import forward_model, prefill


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
) -> Generation:
    """Continue a prompt until the end-of-sequence token, or for `max_new_tokens`.

    The prompt and `max_new_tokens` together must fit within the context cap. Sampling draws from `generator`, a CPU
    one, or torch's global one without it. The KV cache is this call's own, so a call that fails leaves nothing behind.
    """
    if not prompt_ids:
        raise ValueError("the prompt has no tokens")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be at least 1, not {max_new_tokens}")
    if len(prompt_ids) + max_new_tokens > config.max_context_length:
        raise ValueError(
            f"{len(prompt_ids)} prompt tokens and up to {max_new_tokens} new ones exceed the context cap of "
            f"{config.max_context_length} (Config.max_context_length)"
        )
    cache = Cache(config)

    def tensor(token_ids: Sequence[int]) -> Tensor:
        return torch.tensor([token_ids], device=model.embedding.device)

    # `sample` brings the logits to the CPU, so the clock is read only after the device has finished with them.
    start = perf_counter()
    logits = prefill(config, model, tensor(prompt_ids), cache)
    token_ids = [sample(logits[0, -1], sampling, generator)]
    prefilled = perf_counter()
    while token_ids[-1] != config.eos_token_id and len(token_ids) < max_new_tokens:
        logits = forward_model(config, model, tensor(token_ids[-1:]), cache)
        token_ids.append(sample(logits[0, -1], sampling, generator))
    decode_seconds = perf_counter() - prefilled if len(token_ids) > 1 else 0.0
    return Generation(token_ids, prefilled - start, decode_seconds)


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
