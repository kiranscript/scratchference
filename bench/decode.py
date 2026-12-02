"""Local decode benchmark: per-part timing (MoE, dense layers, unembedding) and tiny-width launch/sync counts."""

import argparse
import contextlib
import dataclasses
import gc
import json
import platform
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parent.parent
for extra in (ROOT, ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from gpu_run.decode import profile_call, profile_model_decode_step  # noqa: E402
from scratchference import layer as layer_mod  # noqa: E402
from scratchference.cache import Cache  # noqa: E402
from scratchference.config import Config  # noqa: E402
from scratchference.experts import Experts, MXFP8Weight, NVFP4Weight, PlainWeight  # noqa: E402
from scratchference.generation import Sampling, generate  # noqa: E402
from scratchference.loading import PhysicalLayer, Placement, load_model  # noqa: E402
from scratchference.model import unembed  # noqa: E402


def _empty_cache(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def _make_nvfp4(experts: int, rows: int, cols: int, device: str) -> NVFP4Weight:
    return NVFP4Weight(
        torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8, device=device),
        (0.5 + torch.rand(experts, rows, cols // 16, device=device)).to(torch.float8_e4m3fn),
        100 + 200 * torch.rand(experts, device=device),
        torch.tensor([2688.0], device=device),
    )


def _make_mxfp8(experts: int, rows: int, cols: int, device: str) -> MXFP8Weight:
    return MXFP8Weight(
        (torch.randn(experts, rows, cols, device=device) * 0.5).to(torch.float8_e4m3fn),
        torch.randint(118, 122, (experts, rows, cols // 32), dtype=torch.uint8, device=device),
    )


@torch.inference_mode()
def benchmark_moe(
    device: str,
    compute_dtype: torch.dtype,
    hidden: int = 2304,
    intermediate: int = 1152,
    num_experts: int = 128,
    top_k: int = 8,
    iters: int = 30,
) -> dict:
    """Time one 1-token MoE call in NVFP4 and MXFP8, plus packed-byte read floor and device copy bandwidth."""
    cfg = dataclasses.replace(Config(), hidden_size=hidden, num_experts_per_tok=top_k)
    x = torch.randn(1, 1, hidden, device=device, dtype=torch.float32)
    gate_w = (torch.randn(num_experts, hidden, device=device) * 0.02).to(torch.float32)
    gate_b = torch.zeros(num_experts, device=device, dtype=torch.float32)
    results: dict = {}

    for fmt, make in (("nvfp4", _make_nvfp4), ("mxfp8", _make_mxfp8)):
        layer = SimpleNamespace(
            index=0,
            compute_dtype=compute_dtype,
            experts=Experts(
                make(num_experts, 2 * intermediate, hidden, device),
                make(num_experts, hidden, intermediate, device),
                compute_dtype,
            ),
            weights={"mlp.gate.weight": gate_w, "mlp.gate.bias": gate_b},
        )
        results[fmt] = profile_call(lambda: layer_mod.moe(cfg, layer, x), device, warmup=min(3, iters), iters=iters)
        del layer
        _empty_cache(device)

    # Bandwidth floor: read 8 experts' packed NVFP4 bytes (+ scales) once.
    w13 = _make_nvfp4(num_experts, 2 * intermediate, hidden, device)
    w2 = _make_nvfp4(num_experts, hidden, intermediate, device)
    idx = torch.randperm(num_experts, device=device)[:top_k]

    def read_packed() -> torch.Tensor:
        acc = w13.weight[idx].sum(dtype=torch.int32) + w13.scale[idx].view(torch.uint8).sum(dtype=torch.int32)
        return acc + w2.weight[idx].sum(dtype=torch.int32) + w2.scale[idx].view(torch.uint8).sum(dtype=torch.int32)

    results["packed_read"] = profile_call(read_packed, device, warmup=min(3, iters), iters=iters)
    packed_bytes = top_k * (2 * intermediate * hidden + hidden * intermediate) * (0.5 + 1 / 16)
    results["packed_bytes_mb"] = round(packed_bytes / 1e6, 2)
    del w13, w2
    _empty_cache(device)

    if device == "cuda":
        buf = torch.empty(int(2e8), dtype=torch.uint8, device=device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(10):
            buf.clone()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) / 10
        results["copy_bandwidth_gb_s"] = round(2 * buf.numel() / elapsed / 1e9, 1)
        del buf
        _empty_cache(device)
    return results


@contextlib.contextmanager
def _bypass_moe():
    original = layer_mod.moe
    layer_mod.moe = lambda _cfg, _layer, x, **_kw: x
    try:
        yield
    finally:
        layer_mod.moe = original


def _random_dense_layer(
    config: Config, index: int, is_global: bool, device: str, compute_dtype: torch.dtype, rel_extent: int, taps: int
) -> PhysicalLayer:
    hidden, heads, kv_heads = config.hidden_size, config.num_attention_heads, config.num_key_value_heads
    head_dim, d_rel = config.head_dim, config.d_rel
    q_dim, kv_dim, rel_dim = heads * head_dim, kv_heads * head_dim, heads * d_rel

    def w(shape: tuple[int, ...], dtype: torch.dtype, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, device=device) * scale).to(dtype)

    weights = {
        "attn.wq_du.weight": w((q_dim, hidden), compute_dtype),
        "attn.wk_dv.weight": w((kv_dim, hidden), compute_dtype),
        "attn.wv_dv.weight": w((kv_dim, hidden), compute_dtype),
        "attn.wr_du.weight": w((rel_dim, hidden), compute_dtype),
        "attn.attn_sink_proj.weight": w((heads, hidden), compute_dtype),
        "attn.gate_attn.weight": w((q_dim, hidden), compute_dtype),
        "attn.wo_ud.weight": w((hidden, q_dim), compute_dtype),
        "attn.rel_logits_proj.proj": w((d_rel, rel_extent), compute_dtype),
        "attn.q_l2_clip.scale": torch.ones((heads, head_dim), device=device, dtype=torch.float32),
        "attn.rel_l2_clip.scale": torch.ones((heads, d_rel), device=device, dtype=torch.float32),
        "attn_sconv.weight": w((hidden, 1, taps), torch.float32),
        "mlp_norm.weight": torch.ones(hidden, device=device, dtype=torch.float32),
        "mlp_sconv.weight": w((hidden, 1, taps), torch.float32),
    }
    if is_global:
        for name in ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"):
            weights[name] = torch.ones(hidden, device=device, dtype=torch.float32)
        for conv in ("k_sconv", "v_sconv"):
            weights[f"attn.{conv}.static_w"] = w((taps, kv_dim), torch.float32)
            weights[f"attn.{conv}.weight_proj"] = w((kv_heads * taps, hidden), compute_dtype)
        attn_query = w((3, hidden), torch.float32)
    else:
        weights["attn_norm.weight"] = torch.ones(hidden, device=device, dtype=torch.float32)
        for conv in ("k_sconv", "v_sconv"):
            weights[f"attn.{conv}.weight"] = w((kv_dim, 1, taps), torch.float32)
        attn_query = w((hidden,), torch.float32)
    empty = PlainWeight(torch.empty(0, device=device, dtype=compute_dtype))
    return PhysicalLayer(
        index=index,
        weights=weights,
        experts=Experts(empty, empty, compute_dtype),
        attn_query=attn_query,
        mlp_query=w((hidden,), torch.float32),
    )


@torch.inference_mode()
def benchmark_dense_layers(
    device: str,
    compute_dtype: torch.dtype,
    config: Config | None = None,
    local_index: int = 1,
    global_index: int = 5,
    cache_tokens: int = 1024,
    rel_extent: int = 1024,
    taps: int = 4,
    iters: int = 30,
) -> dict:
    """Time one real-size dense layer application at decode (local and global) with ~1k cached tokens."""
    cfg = config or Config()
    results = {}
    block = cfg.n_layers_per_attn_res_block

    with _bypass_moe():
        for kind, index, is_global in (("local", local_index, False), ("global", global_index, True)):
            layer = _random_dense_layer(cfg, index, is_global, device, compute_dtype, rel_extent, taps)
            cache = Cache(cfg)
            num_blocks = max(1, (index + block - 1) // block)
            # Prefill `cache_tokens` into the layer's cache in chunks.
            offset = 0
            while offset < cache_tokens:
                chunk = min(cfg.prefill_chunk_size, cache_tokens - offset)
                x_pre = torch.randn(1, chunk, cfg.hidden_size, device=device, dtype=torch.float32)
                b_pre = torch.randn(1, chunk, num_blocks, cfg.hidden_size, device=device, dtype=torch.float32)
                p_pre = torch.arange(offset, offset + chunk, device=device)
                layer_mod.forward_layer(cfg, layer, x_pre, b_pre, p_pre, pass_index=0, cache=cache)
                offset += chunk

            x = torch.randn(1, 1, cfg.hidden_size, device=device, dtype=torch.float32)
            blocks = torch.randn(1, 1, num_blocks, cfg.hidden_size, device=device, dtype=torch.float32)
            entry = cache.layer_application(index, 0)

            def step() -> torch.Tensor:
                pos = torch.arange(entry.length, entry.length + 1, device=device)
                return layer_mod.forward_layer(cfg, layer, x, blocks, pos, pass_index=0, cache=cache)

            results[kind] = profile_call(step, device, warmup=min(3, iters), iters=iters)
            del layer, cache, x, blocks
            _empty_cache(device)
    return results


@torch.inference_mode()
def benchmark_unembed(
    device: str,
    compute_dtype: torch.dtype,
    hidden: int = 2304,
    vocab_size: int = 200058,
    iters: int = 20,
) -> dict:
    """Time one unembedding call (final norm + compute-dtype projection + finite check + softcap)."""
    cfg = dataclasses.replace(Config(), hidden_size=hidden, unpadded_vocab_size=vocab_size)
    model = SimpleNamespace(
        norm=torch.ones(hidden, device=device, dtype=torch.float32),
        unembedding=(torch.randn(vocab_size, hidden, device=device) * 0.02).to(compute_dtype),
        layers=[SimpleNamespace(compute_dtype=compute_dtype)],
    )
    x = torch.randn(1, 1, hidden, device=device, dtype=torch.float32)
    result = profile_call(lambda: unembed(cfg, model, x), device, warmup=min(3, iters), iters=iters)
    del model, x
    _empty_cache(device)
    return result


@torch.inference_mode()
def benchmark_step(
    device: str,
    compute_dtype: torch.dtype,
    prefill_tokens: int = 100,
    iters: int = 10,
    gen_steps: int = 10,
    num_experts: int = 128,
    hidden: int = 64,
    intermediate: int = 32,
) -> dict:
    """Profile one whole decode step at tiny widths with the real model structure (24 layers, 3 passes, top-8)."""
    import tiny
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    structure = dict(
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        n_layers_per_attn_res_block=6,
        global_layers=(5, 11, 17, 23),
        num_experts_per_tok=8,
        sliding_window_size=1024,
        hidden_size=hidden,
        log_scaling_n_floor=8192,
    )
    shared = tiny.SHARED | structure | {"moe_intermediate_size": intermediate}
    gl = shared.pop("global_layers")
    rc = Inkling2LoopTextConfig(
        num_attention_heads=tiny.HEADS,
        num_key_value_heads=tiny.KV_HEADS,
        swa_num_attention_heads=tiny.HEADS,
        swa_num_key_value_heads=tiny.KV_HEADS,
        swa_head_dim=shared["head_dim"],
        layer_types=["hybrid" if i in gl else "hybrid_sliding" for i in range(24)],
        vocab_size=64,
        rel_extent=6,
        n_routed_experts=num_experts,
        loop_gate_rank=4,
        initializer_range=0.2,
        **shared,
    )
    torch.manual_seed(0)
    ref = Inkling2LoopForCausalLM(rc).eval()
    cfg = dataclasses.replace(tiny.engine_config(**structure), eos_token_id=-1)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "plain").mkdir()
        (root / "q").mkdir()
        plain = tiny.save_checkpoint(ref, root / "plain")
        ckpt = tiny.save_quantized_checkpoint(plain, root / "q", first_mxfp8_layer=20)
        model = load_model(ckpt, cfg, Placement(device, device, compute_dtype=compute_dtype))
    del ref

    prompt_ids = torch.randint(0, tiny.UNPADDED_VOCAB_SIZE, (1, prefill_tokens))[0].tolist()
    gen = generate(cfg, model, prompt_ids, 1 + gen_steps, Sampling(temperature=0))
    generate_decode_ms = round(gen.decode_seconds / gen_steps * 1e3, 3)

    step_profile = profile_model_decode_step(cfg, model, prompt_ids, device, iters=iters)
    del model
    _empty_cache(device)
    return {"step": step_profile, "generate_decode_ms": generate_decode_ms}


def run_benchmark(device: str) -> dict:
    compute_dtype = torch.float16 if device == "cuda" else torch.float32
    triton_version = None
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        pass
    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton_version,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "platform": platform.release(),
    }
    return {
        "environment": env,
        "moe": benchmark_moe(device, compute_dtype),
        "dense_layer": benchmark_dense_layers(device, compute_dtype),
        "unembed": benchmark_unembed(device, compute_dtype),
        "tiny_step": benchmark_step(device, compute_dtype),
    }


def _fmt_row(label: str, m: dict) -> str:
    return (
        f"  {label:12s}: wall {m['wall_ms']:7.2f} ms | GPU busy {m['gpu_busy_ms']:7.2f} ms | "
        f"{m['gpu_kernels']:5d} kernels | {m['host_launches']:5d} launches | {m['host_syncs']:4d} syncs"
    )


def _print_summary(report: dict) -> None:
    env = report["environment"]
    print(f"Device: {env['device']} | torch {env['torch']} | triton {env['triton']}")
    print("\nPart 1 — Real-size MoE (1 token, H=2304, E=128, I=1152, top-8):")
    for key in ("nvfp4", "mxfp8", "packed_read"):
        print(_fmt_row(key, report["moe"][key]))
    if "copy_bandwidth_gb_s" in report["moe"]:
        moe = report["moe"]
        print(f"  copy bw     : {moe['copy_bandwidth_gb_s']} GB/s (packed bytes {moe['packed_bytes_mb']} MB)")
    print("\nPart 2 — Real-size dense layer application (~1k cache, MoE bypassed):")
    for kind in ("local", "global"):
        print(_fmt_row(kind, report["dense_layer"][kind]))
    print("\nPart 3 — Unembedding (200,058 x 2304):")
    print(_fmt_row("unembed", report["unembed"]))
    s = report["tiny_step"]["step"]
    print("\nPart 4 — Whole decode step (real structure, tiny widths):")
    print(f"{_fmt_row('step', s)} | {s['d2h_reads']} D2H")
    print(f"  generate()  : {report['tiny_step']['generate_decode_ms']:.2f} ms/tok")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--json", type=Path, default=None, help="write JSON results to PATH")
    args = parser.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA requested, but torch.cuda.is_available() is False")
    report = run_benchmark(device)
    _print_summary(report)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
