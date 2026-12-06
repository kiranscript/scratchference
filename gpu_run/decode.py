"""Decode benchmark stage and profiler helpers: throughput, peak GPU memory, and single-step kernel/sync counts."""

import dataclasses
import time
from collections.abc import Callable

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.generation import Sampling, decode_step, generate, sample
from scratchference.loading import Model
from scratchference.model import prefill

PROFILE_SCOPE = "_scratchference_profile_target"
LAUNCH_EVENTS = frozenset(
    {"cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx", "cudaGraphLaunch"}
)
SYNC_EVENTS = frozenset({"cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize"})
D2H_EVENTS = frozenset({"aten::item", "aten::_local_scalar_dense"})


def _sync_cuda() -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def summarize_profiler_events(events) -> dict[str, float | int]:
    """Count CUDA kernels, host syncs, D2H reads, and summed CUDA kernel time (ms) from profiler events."""
    cuda = torch.autograd.DeviceType.CUDA
    cpu = torch.autograd.DeviceType.CPU
    scope_bounds = next(
        ((e.time_range.start, e.time_range.end) for e in events if e.device_type == cpu and e.name == PROFILE_SCOPE),
        None,
    )
    gpu_kernels = 0
    host_launches = 0
    host_syncs = 0
    d2h_reads = 0
    busy_us = 0.0
    for event in events:
        if event.name == PROFILE_SCOPE:
            continue
        if event.device_type == cuda:
            gpu_kernels += 1
            busy_us += event.device_time_total
            continue
        if scope_bounds is not None:
            start = event.time_range.start
            if start < scope_bounds[0] or start > scope_bounds[1]:
                continue
        if event.name in LAUNCH_EVENTS:
            host_launches += 1
        elif event.name in SYNC_EVENTS:
            host_syncs += 1
        elif "DtoH" in event.name or event.name in D2H_EVENTS:
            d2h_reads += 1
    return {
        "gpu_kernels": gpu_kernels,
        "host_launches": host_launches,
        "host_syncs": host_syncs,
        "d2h_reads": d2h_reads,
        "gpu_busy_ms": round(busy_us / 1e3, 3),
    }


def profile_call(fn: Callable[[], object], device: str, warmup: int = 1, iters: int = 1) -> dict[str, float | int]:
    """Time `fn` over `iters` calls and profile one call for CUDA kernel, host-sync, and D2H counts."""
    on_gpu = device == "cuda"
    for _ in range(warmup):
        fn()
    if on_gpu:
        _sync_cuda()
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    if on_gpu:
        _sync_cuda()
    wall_ms = (time.perf_counter() - started) / iters * 1e3

    if not on_gpu:
        return {
            "wall_ms": round(wall_ms, 3),
            "gpu_kernels": 0,
            "host_launches": 0,
            "host_syncs": 0,
            "d2h_reads": 0,
            "gpu_busy_ms": 0.0,
        }

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with record_function(PROFILE_SCOPE):
            fn()
        _sync_cuda()
    return {"wall_ms": round(wall_ms, 3), **summarize_profiler_events(prof.events())}


def _prompt_ids(base_ids: list[int], length: int) -> list[int]:
    return (base_ids * (length // len(base_ids) + 1))[:length]


def _gpu_devices(model: Model) -> list[int]:
    devices = {model.embedding.device, model.norm.device, *(layer.device for layer in model.layers)}
    return sorted(device.index for device in devices if device.type == "cuda")


def _peak_gpu_memory(devices: list[int]) -> list[dict[str, float]] | None:
    if not devices:
        return None
    return [
        {
            "allocated_peak": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            "reserved_peak": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
        }
        for device in devices
    ]


@torch.inference_mode()
def profile_model_decode_step(
    config: Config, model: Model, prompt_ids: list[int], device_type: str, iters: int = 5
) -> dict[str, float | int]:
    """Prefill `prompt_ids` once and profile a single greedy decode step."""
    greedy = Sampling(temperature=0)
    cache = Cache(config)
    first_logits = prefill(config, model, torch.tensor([prompt_ids], device=model.embedding.device), cache)
    next_id = sample(first_logits[0, -1], greedy)
    token_buf = torch.empty((1, 1), dtype=torch.long, device=model.embedding.device)

    def step() -> int:
        nonlocal next_id
        next_id = decode_step(config, model, cache, token_buf, next_id, greedy)
        return next_id

    return profile_call(step, device_type, warmup=1, iters=iters)


@torch.inference_mode()
def measure_decode(
    config: Config,
    model: Model,
    chat,
    passage_text: str,
    prompt_lengths: tuple[int, ...],
    max_new_tokens: int,
    record: Callable[[dict], None] = lambda measured: None,
) -> dict:
    """Measure greedy decode throughput, peak GPU memory, and single-step kernel/sync counts."""
    base_ids = chat.encode(passage_text)
    bench_config = dataclasses.replace(config, eos_token_id=-1)
    greedy = Sampling(temperature=0)
    devices = _gpu_devices(model)
    device_type = "cuda" if devices else "cpu"

    entries: list[dict] = []
    measured: dict = {
        "device": device_type,
        "compute_dtype": str(model.layers[0].compute_dtype),
        "prompts": entries,
    }

    if devices:
        from scratchference.cuda_graph import bucket_length

        generate(bench_config, model, _prompt_ids(base_ids, min(8, prompt_lengths[0])), 2, greedy)
        if (decoder := getattr(model, "_decode_graph", None)) is not None:
            needed_buckets = {
                bucket_length(length + step, bench_config.max_context_length)
                for length in prompt_lengths
                for step in range(1, max_new_tokens)
            }
            decoder.warm_buckets(needed_buckets)

    for length in prompt_lengths:
        prompt_ids = _prompt_ids(base_ids, length)
        if devices:
            torch.cuda.empty_cache()
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
        result = generate(bench_config, model, prompt_ids, max_new_tokens, greedy)
        decoded = len(result.token_ids) - 1
        entries.append(
            {
                "prompt_tokens": len(prompt_ids),
                "new_tokens": len(result.token_ids),
                "prefill_seconds": round(result.prefill_seconds, 4),
                "decode_seconds": round(result.decode_seconds, 4),
                "prefill_tokens_per_second": len(prompt_ids) / result.prefill_seconds,
                "decode_tokens_per_second": decoded / result.decode_seconds if decoded else None,
                "gpu_memory": _peak_gpu_memory(devices),
                "token_ids": result.token_ids,
            }
        )
        total_decoded = sum(entry["new_tokens"] - 1 for entry in entries)
        total_decode_s = sum(entry["decode_seconds"] for entry in entries)
        total_prefill_s = sum(entry["prefill_seconds"] for entry in entries)
        measured["prefill_tokens_per_second"] = sum(e["prompt_tokens"] for e in entries) / total_prefill_s
        measured["decode_tokens_per_second"] = total_decoded / total_decode_s if total_decoded else None
        record(measured)

    short_ids = _prompt_ids(base_ids, prompt_lengths[0])
    measured["step_profile"] = profile_model_decode_step(
        bench_config, model, short_ids, device_type, iters=5 if devices else 2
    )
    record(measured)
    return measured
