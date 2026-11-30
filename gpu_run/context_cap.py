"""The smoke test at the context cap: prefill that many tokens, produce the last logits, and see what memory it took.

Memory is what torch's allocator holds on each GPU. Scratch is the peak less what is still held at the end, which is
the weights and the full cache: global layers set aside their room for the cap at the start, and local layers keep a
window's worth.
"""

from time import perf_counter

import torch

from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.loading import Model
from scratchference.model import prefill


@torch.inference_mode()
def prefill_to_cap(config: Config, model: Model, text_ids: list[int]) -> dict:
    """Prefill `text_ids`, repeated up to the context cap, in an otherwise idle process."""
    cap = config.max_context_length
    token_ids = torch.tensor([(text_ids * (cap // len(text_ids) + 1))[:cap]], device=model.embedding.device)
    devices = sorted({layer.device.index for layer in model.layers if layer.device.type == "cuda"})
    for device in devices:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    weights = [torch.cuda.memory_allocated(device) for device in devices]

    cache = Cache(config)
    started = perf_counter()
    logits = prefill(config, model, token_ids, cache)[0, -1]
    # Brought to the CPU, so the clock is read only after the device has finished.
    logit, token = (value.item() for value in logits.max(dim=-1))
    seconds = perf_counter() - started
    del logits

    return {
        "tokens": cap,
        "seconds": round(seconds, 2),
        "tokens_per_second": cap / seconds,
        "next_token_id": token,
        "next_token_logit": logit,
        "gpu_memory": [memory(device, before) for device, before in zip(devices, weights)] or None,
    }


def memory(device: int, weights: int) -> dict[str, float]:
    """What a GPU held, in GiB. `weights` is what it held in bytes before the prefill."""
    held, peak = torch.cuda.memory_allocated(device), torch.cuda.max_memory_allocated(device)
    measured = {
        "weights": weights,
        "cache": held - weights,
        "scratch": peak - held,
        "peak": peak,
        # What the allocator took from the GPU, fragmentation included, and what the GPU has.
        "reserved_peak": torch.cuda.max_memory_reserved(device),
        "total": torch.cuda.get_device_properties(device).total_memory,
    }
    return {name: round(value / 2**30, 3) for name, value in measured.items()}
