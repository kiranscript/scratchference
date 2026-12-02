"""Self-speculative decoding spike (#40): acceptance, verify distinct experts, weight bytes, and cache footprint."""

import dataclasses
import html
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from time import perf_counter

import torch
import torch.nn.functional as F
from torch import Tensor

from gpu_run.ablations import TIER_A_PASSAGES, TIER_B_PASSAGE, _model_uses_cuda
from scratchference import layer as layer_module
from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.experts import MXFP8Weight, NVFP4Weight, PlainWeight, Weight
from scratchference.loading import Model, PhysicalLayer, Placement
from scratchference.model import forward_model

DRAFT_PASSES: tuple[int, ...] = (1, 2)
HORIZONS: tuple[int, ...] = (2, 4, 8)


def _layer_applications(config: Config, num_passes: int) -> list[tuple[int, int, str]]:
    """Ordered `(layer_index, pass_index, role)` applications executed for `num_passes` loop passes."""
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    apps = [(i, 0, "prelude") for i in range(start)]
    for pass_index in range(num_passes):
        apps.extend((i, pass_index, "loop") for i in range(start, end))
    apps.extend((i, 0, "coda") for i in range(end, config.num_hidden_layers))
    return apps


def _expert_format_and_bytes(layer: PhysicalLayer) -> tuple[str, int]:
    """Expert storage format label and packed bytes per single expert across gate/up and down matrices."""

    def weight_info(weight: Weight) -> tuple[str, int]:
        if isinstance(weight, PlainWeight):
            return "plain", weight.weight[0].nbytes
        if isinstance(weight, NVFP4Weight):
            return "nvfp4", weight.weight[0].nbytes + weight.scale[0].nbytes + weight.amax[0].nbytes
        if isinstance(weight, MXFP8Weight):
            return "mxfp8", weight.weight[0].nbytes + weight.scale[0].nbytes
        raise TypeError(f"unsupported expert weight type: {type(weight).__name__}")

    fmt13, bytes13 = weight_info(layer.experts.w13)
    _, bytes2 = weight_info(layer.experts.w2)
    return fmt13, bytes13 + bytes2


def model_byte_profile(config: Config, model: Model) -> dict:
    """Compute exact weight-byte reads per forward pass for 1, 2, and 3 loop passes on `model`."""
    layer_stats: list[dict] = []
    for layer in model.layers:
        base_dense = sum(t.nbytes for k, t in layer.weights.items() if not k.startswith("controllers."))
        base_dense += layer.mlp_query.nbytes + (0 if layer.attn_query is None else layer.attn_query.nbytes)
        msg_dense = sum(t.nbytes for k, t in layer.weights.items() if k.startswith("controllers."))
        msg_dense += 0 if layer.message_queries is None else layer.message_queries.nbytes
        fmt, per_expert_bytes = _expert_format_and_bytes(layer)
        layer_stats.append(
            {
                "base_dense_bytes": base_dense,
                "message_dense_bytes": msg_dense,
                "expert_format": fmt,
                "per_expert_bytes": per_expert_bytes,
            }
        )

    unembed_bytes = model.output_query.nbytes + model.norm.nbytes + model.unembedding.nbytes
    by_passes: dict[str, dict] = {}
    per_app_3pass: list[dict] = []

    for passes in (1, 2, 3):
        apps = _layer_applications(config, passes)
        dense_total = 0
        expert_total = 0
        app_rows: list[dict] = []
        for layer_index, pass_index, role in apps:
            info = layer_stats[layer_index]
            dense = info["base_dense_bytes"] + (info["message_dense_bytes"] if pass_index > 0 else 0)
            dense_total += dense
            expert_total += config.num_experts_per_tok * info["per_expert_bytes"]
            app_rows.append(
                {
                    "layer": layer_index,
                    "pass": pass_index,
                    "role": role,
                    "expert_format": info["expert_format"],
                    "dense_bytes": dense,
                    "per_expert_bytes": info["per_expert_bytes"],
                }
            )
        if passes == 3:
            per_app_3pass = app_rows
        by_passes[str(passes)] = {
            "passes": passes,
            "layer_applications": len(apps),
            "dense_bytes": dense_total,
            "one_token_expert_bytes": expert_total,
            "layer_bytes_per_token": dense_total + expert_total,
            "unembed_bytes": unembed_bytes,
            "total_bytes_per_token": dense_total + expert_total + unembed_bytes,
        }

    base = by_passes["3"]
    for entry in by_passes.values():
        entry["layer_bytes_ratio_vs_3pass"] = entry["layer_bytes_per_token"] / base["layer_bytes_per_token"]
        entry["total_bytes_ratio_vs_3pass"] = entry["total_bytes_per_token"] / base["total_bytes_per_token"]

    return {"unembed_bytes": unembed_bytes, "by_passes": by_passes, "per_app_3pass": per_app_3pass}


def cache_footprint(config: Config, placement: Placement, sconv_taps: int = 4) -> dict:
    """KV and short-conv cache memory at `config.max_context_length` for 3-pass and both draft cache options."""
    dtype_bytes = torch.empty((), dtype=placement.compute_dtype).element_size()
    global_set = set(config.global_layers)
    sconv_channels = (
        2 * config.num_key_value_heads * config.head_dim
        + config.num_attention_heads * config.head_dim
        + config.hidden_size
    )
    sconv_bytes = config.max_batch_size * max(sconv_taps - 1, 0) * sconv_channels * dtype_bytes

    def entry_bytes(layer_index: int) -> int:
        seq_cap = config.max_context_length if layer_index in global_set else (config.sliding_window_size - 1)
        kv = 2 * config.max_batch_size * config.num_key_value_heads * seq_cap * config.head_dim * dtype_bytes
        return kv + sconv_bytes

    def summarize_apps(apps: Sequence[tuple[int, int, str]]) -> dict:
        gpu0 = sum(entry_bytes(layer) for layer, _, _ in apps if layer < placement.split)
        gpu1 = sum(entry_bytes(layer) for layer, _, _ in apps if layer >= placement.split)
        return {"entries": len(apps), "gpu0_bytes": gpu0, "gpu1_bytes": gpu1, "total_bytes": gpu0 + gpu1}

    base_apps = _layer_applications(config, 3)
    base_summary = summarize_apps(base_apps)

    out: dict[str, dict] = {"baseline_3pass": base_summary}
    for passes in DRAFT_PASSES:
        draft_apps = _layer_applications(config, passes)
        loop_apps = [app for app in draft_apps if app[2] == "loop"]
        options = {}
        for opt_name, extra_apps in (("separate", draft_apps), ("shared_prelude_coda", loop_apps)):
            extra = summarize_apps(extra_apps)
            options[opt_name] = {
                "extra_entries": extra["entries"],
                "extra_gpu0_bytes": extra["gpu0_bytes"],
                "extra_gpu1_bytes": extra["gpu1_bytes"],
                "extra_bytes": extra["total_bytes"],
                "combined_gpu0_bytes": base_summary["gpu0_bytes"] + extra["gpu0_bytes"],
                "combined_gpu1_bytes": base_summary["gpu1_bytes"] + extra["gpu1_bytes"],
                "combined_bytes": base_summary["total_bytes"] + extra["total_bytes"],
            }
        out[f"draft_{passes}pass"] = options
    return out


def expected_speedup(
    byte_profile: dict,
    draft_passes: int,
    verify_mean_distinct_per_app: Sequence[float],
    tokens_per_round: float,
    k: int,
) -> dict:
    """Tokens per unit of weight bytes relative to plain 3-pass decode from measured acceptance and verify experts."""
    if str(draft_passes) not in byte_profile["by_passes"]:
        raise ValueError(f"unsupported draft_passes={draft_passes}")
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    if tokens_per_round < 1.0:
        raise ValueError(f"tokens_per_round must be at least 1.0, not {tokens_per_round}")
    per_app = byte_profile["per_app_3pass"]
    if len(verify_mean_distinct_per_app) != len(per_app):
        raise ValueError(
            f"expected {len(per_app)} verify distinct-expert counts, got {len(verify_mean_distinct_per_app)}"
        )

    draft = byte_profile["by_passes"][str(draft_passes)]
    base = byte_profile["by_passes"]["3"]
    verify_dense = base["dense_bytes"]
    verify_unembed = base["unembed_bytes"]
    verify_experts = sum(
        float(distinct) * app["per_expert_bytes"] for distinct, app in zip(verify_mean_distinct_per_app, per_app)
    )
    verify_layer_bytes = verify_dense + verify_experts
    verify_step_bytes = verify_layer_bytes + verify_unembed

    round_layer_bytes = k * draft["layer_bytes_per_token"] + verify_layer_bytes
    round_total_bytes = k * draft["total_bytes_per_token"] + verify_step_bytes

    return {
        "draft_passes": draft_passes,
        "k": k,
        "tokens_per_round": tokens_per_round,
        "draft_step_bytes": draft["total_bytes_per_token"],
        "verify_dense_bytes": verify_dense,
        "verify_expert_bytes": verify_experts,
        "verify_unembed_bytes": verify_unembed,
        "verify_step_bytes": verify_step_bytes,
        "verify_ratio_vs_baseline_total": verify_step_bytes / base["total_bytes_per_token"],
        "round_bytes": round_total_bytes,
        "speedup_total_bytes": (tokens_per_round * base["total_bytes_per_token"]) / round_total_bytes,
        "speedup_excluding_unembed": (tokens_per_round * base["layer_bytes_per_token"]) / round_layer_bytes,
        "break_even_accepted_total": (round_total_bytes / base["total_bytes_per_token"]) - 1.0,
        "break_even_accepted_excluding_unembed": (round_layer_bytes / base["layer_bytes_per_token"]) - 1.0,
    }


def distinct_experts_for_windows(chosen_by_app: Sequence[Tensor], window: int, num_experts: int) -> dict:
    """Mean distinct experts per MoE layer application across every `window`-position span (`window = k + 1`)."""
    if window < 1:
        raise ValueError(f"window must be at least 1, not {window}")
    if not chosen_by_app:
        raise ValueError("chosen_by_app must not be empty")
    if num_experts < 1:
        raise ValueError(f"num_experts must be at least 1, not {num_experts}")

    per_app_mean: list[float] = []
    all_counts: list[Tensor] = []
    windows_per_app: int | None = None
    for app_chosen in chosen_by_app:
        if app_chosen.ndim != 2:
            raise ValueError(f"chosen tensor must be 2D [tokens, top_k], got shape {tuple(app_chosen.shape)}")
        n = app_chosen.shape[0]
        if n < window:
            raise ValueError(f"need at least {window} tokens for window {window}, got {n}")
        if windows_per_app is None:
            windows_per_app = n - window + 1
        one_hot = torch.zeros((n, num_experts), dtype=torch.bool)
        one_hot.scatter_(1, app_chosen.detach().to(device="cpu", dtype=torch.int64), True)
        prefix = F.pad(one_hot.to(torch.int32), (0, 0, 1, 0)).cumsum(dim=0)
        counts = ((prefix[window:] - prefix[:-window]) > 0).sum(dim=-1)
        per_app_mean.append(float(counts.to(torch.float64).mean().item()))
        all_counts.append(counts)

    stacked = torch.cat(all_counts).to(torch.float64)
    p50, p95 = torch.quantile(stacked, torch.tensor([0.50, 0.95], dtype=torch.float64)).tolist()
    return {
        "window": window,
        "windows_per_app": windows_per_app,
        "mean_distinct_per_app": sum(per_app_mean) / len(per_app_mean),
        "p50_distinct": float(p50),
        "p95_distinct": float(p95),
        "max_distinct": int(stacked.max().item()),
        "per_app_mean": per_app_mean,
    }


def accepted_run_lengths(agreed: Sequence[bool] | Tensor, k: int) -> dict:
    """Compute realized greedy accepted run length for draft horizon `k` from a boolean agreement sequence.

    Simulates sequential verify rounds starting at index 0: each round proposes `k` tokens, accepts `r in [0, k]`
    leading agreements, emits `r + 1` verified tokens, and advances the cursor by `r + 1`. Also reports the i.i.d.
    expectation `sum_{j=1..k} p^j` for direct comparison against the independence assumption.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    flags = [bool(v) for v in (agreed.tolist() if isinstance(agreed, Tensor) else agreed)]
    n = len(flags)
    if n == 0:
        raise ValueError("agreement sequence must not be empty")

    agreement_rate = sum(flags) / n
    iid_expected = sum(agreement_rate**j for j in range(1, k + 1))

    histogram = [0] * (k + 1)
    rounds = 0
    total_accepted = 0
    pos = 0
    while pos + k <= n:
        accepted = 0
        while accepted < k and flags[pos + accepted]:
            accepted += 1
        histogram[accepted] += 1
        total_accepted += accepted
        rounds += 1
        pos += accepted + 1

    expected_accepted = total_accepted / rounds if rounds > 0 else None
    tokens_per_round = 1.0 + expected_accepted if expected_accepted is not None else None
    return {
        "k": k,
        "positions": n,
        "agreement_rate": agreement_rate,
        "rounds": rounds,
        "expected_accepted": expected_accepted,
        "tokens_per_round": tokens_per_round,
        "iid_expected_accepted": iid_expected,
        "iid_tokens_per_round": 1.0 + iid_expected,
        "acceptance_histogram": {str(idx): count for idx, count in enumerate(histogram)},
    }


@contextmanager
def _capture_all_moe_routing(
    config: Config, collector: list[list[Tensor]], num_experts_box: list[int | None]
) -> Iterator[None]:
    """Capture MoE `chosen` indices across all layer applications (prelude, loop, coda) without engine edits."""
    apps = _layer_applications(config, config.loop_num_passes)
    original_moe = layer_module.moe
    call_counter = 0

    def wrapped_moe(
        cfg: Config,
        layer: PhysicalLayer,
        x: Tensor,
        top_k: int | None = None,
        shared_chosen: Tensor | None = None,
        record_chosen=None,
        on_routing=None,
    ) -> Tensor:
        nonlocal call_counter
        app_idx = call_counter % len(apps)
        expected_layer = apps[app_idx][0]
        if layer.index != expected_layer:
            raise RuntimeError(f"MoE capture out of order: expected layer {expected_layer}, got {layer.index}")
        call_counter += 1

        def capture(chosen: Tensor, mix: Tensor, num_experts: int) -> None:
            if num_experts_box[0] is None:
                num_experts_box[0] = num_experts
            store_dtype = torch.uint8 if num_experts <= 256 else torch.int64
            collector[app_idx].append(chosen.detach().to(device="cpu", dtype=store_dtype))
            if on_routing is not None:
                on_routing(chosen, mix, num_experts)

        return original_moe(
            cfg,
            layer,
            x,
            top_k=top_k,
            shared_chosen=shared_chosen,
            record_chosen=record_chosen,
            on_routing=capture,
        )

    layer_module.moe = wrapped_moe
    try:
        yield
    finally:
        layer_module.moe = original_moe


@torch.inference_mode()
def _run_top1_sequence(
    config: Config,
    model: Model,
    passage_tensor: Tensor,
    *,
    capture_routing: bool,
) -> tuple[Tensor, list[Tensor] | None, int | None, float]:
    """Run `passage_tensor` [1, N] chunk-by-chunk and return `(top1 [N], chosen_by_app, num_experts, seconds)`."""
    n_apps = len(_layer_applications(config, config.loop_num_passes))
    collector: list[list[Tensor]] = [[] for _ in range(n_apps)]
    num_experts_box: list[int | None] = [None]
    top1_parts: list[Tensor] = []
    cache: Cache | None = Cache(config)

    try:
        started = perf_counter()
        ctx = _capture_all_moe_routing(config, collector, num_experts_box) if capture_routing else nullcontext()
        with ctx:
            for first in range(0, passage_tensor.shape[1], config.prefill_chunk_size):
                chunk = passage_tensor[:, first : first + config.prefill_chunk_size]
                logits = forward_model(config, model, chunk, cache)[0]
                top1_parts.append(logits.argmax(dim=-1).to(dtype=torch.int64, device="cpu"))
                del logits
        seconds = perf_counter() - started
    finally:
        del cache
        if _model_uses_cuda(model):
            torch.cuda.empty_cache()

    chosen_by_app = [torch.cat(chunks, dim=0) for chunks in collector] if capture_routing else None
    return torch.cat(top1_parts), chosen_by_app, num_experts_box[0], seconds


def _group_means(per_app_mean: Sequence[float], per_app_meta: Sequence[dict], field: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for value, meta in zip(per_app_mean, per_app_meta):
        grouped.setdefault(meta[field], []).append(value)
    return {key: sum(vals) / len(vals) for key, vals in grouped.items()}


def _summarize_slice(
    agreed_by_passes: dict[int, Tensor],
    chosen_by_app: list[Tensor],
    byte_profile: dict,
    num_experts: int,
    horizons: Sequence[int],
) -> dict:
    """Compute acceptance, verify distinct experts, and speedups for one contiguous token slice."""
    n = next(iter(agreed_by_passes.values())).numel()
    per_app_meta = byte_profile["per_app_3pass"]

    drafts: dict[str, dict] = {}
    for passes, agreed in agreed_by_passes.items():
        agreement_rate = float(agreed.to(torch.float64).mean().item())
        horizon_out = {str(k): accepted_run_lengths(agreed, k) for k in horizons}
        drafts[str(passes)] = {"agreement_rate": agreement_rate, "horizons": horizon_out}

    verify: dict[str, dict | None] = {}
    for k in horizons:
        window = k + 1
        if n < window:
            verify[str(k)] = None
            continue
        stats = distinct_experts_for_windows(chosen_by_app, window=window, num_experts=num_experts)
        stats["by_role"] = _group_means(stats["per_app_mean"], per_app_meta, "role")
        stats["by_format"] = _group_means(stats["per_app_mean"], per_app_meta, "expert_format")
        verify[str(k)] = stats

    speedups: dict[str, dict | None] = {}
    for passes in agreed_by_passes:
        for k in horizons:
            key = f"{passes}pass_k{k}"
            tpr = drafts[str(passes)]["horizons"][str(k)]["tokens_per_round"]
            v = verify[str(k)]
            if tpr is None or v is None:
                speedups[key] = None
            else:
                speedups[key] = expected_speedup(byte_profile, passes, v["per_app_mean"], tpr, k)

    return {"tokens": n, "drafts": drafts, "verify": verify, "speedups": speedups}


@torch.inference_mode()
def measure_passage_self_draft(
    config: Config,
    model: Model,
    token_ids: Sequence[int],
    *,
    passage: str = "",
    from_position: int = 0,
    horizons: tuple[int, ...] = HORIZONS,
    draft_passes: tuple[int, ...] = DRAFT_PASSES,
    byte_profile: dict | None = None,
) -> dict:
    """Run teacher-forced 3-pass baseline and 1/2-pass drafts on `token_ids` and measure acceptance & verify cost."""
    if config.loop_num_passes != 3:
        raise ValueError(f"baseline config must have loop_num_passes=3, got {config.loop_num_passes}")
    tokens_list = list(token_ids)
    n = len(tokens_list)
    if n < 2:
        raise ValueError(f"need at least 2 tokens, got {n}")
    if not 0 <= from_position < n:
        raise ValueError(f"from_position must satisfy 0 <= from_position < {n}, got {from_position}")

    profile = model_byte_profile(config, model) if byte_profile is None else byte_profile
    passage_tensor = torch.tensor([tokens_list], dtype=torch.long, device=model.embedding.device)

    top1_base, chosen_by_app, num_experts, base_seconds = _run_top1_sequence(
        config, model, passage_tensor, capture_routing=True
    )
    assert chosen_by_app is not None and num_experts is not None

    agreed_by_passes: dict[int, Tensor] = {}
    draft_seconds: dict[str, float] = {}
    for passes in draft_passes:
        draft_config = dataclasses.replace(config, loop_num_passes=passes)
        top1_draft, _, _, sec = _run_top1_sequence(draft_config, model, passage_tensor, capture_routing=False)
        agreed_by_passes[passes] = top1_draft == top1_base
        draft_seconds[str(passes)] = round(sec, 2)

    full = _summarize_slice(agreed_by_passes, chosen_by_app, profile, num_experts, horizons)
    from_pos_slice = (
        _summarize_slice(
            {p: agreed[from_position:] for p, agreed in agreed_by_passes.items()},
            [app_chosen[from_position:] for app_chosen in chosen_by_app],
            profile,
            num_experts,
            horizons,
        )
        if from_position > 0
        else None
    )

    return {
        "passage": passage,
        "tokens": n,
        "from_position": from_position,
        "layer_applications": len(profile["per_app_3pass"]),
        "num_experts": num_experts,
        "top_k": config.num_experts_per_tok,
        "seconds": {"3": round(base_seconds, 2), **draft_seconds},
        "drafts": full["drafts"],
        "verify": full["verify"],
        "speedups": full["speedups"],
        "from_position_slice": from_pos_slice,
    }


def _pool_slices(
    slices: Sequence[dict],
    byte_profile: dict,
    horizons: Sequence[int],
    draft_passes: Sequence[int],
) -> dict:
    total_tokens = sum(s["tokens"] for s in slices)
    if total_tokens <= 0:
        raise ValueError("cannot pool empty passage slices")
    per_app_meta = byte_profile["per_app_3pass"]

    drafts: dict[str, dict] = {}
    for passes in draft_passes:
        pkey = str(passes)
        agree = sum(s["tokens"] * s["drafts"][pkey]["agreement_rate"] for s in slices) / total_tokens
        horizon_out: dict[str, dict] = {}
        for k in horizons:
            kkey = str(k)
            valid = [
                s["drafts"][pkey]["horizons"][kkey]
                for s in slices
                if s["drafts"][pkey]["horizons"][kkey]["rounds"] > 0
            ]
            total_rounds = sum(h["rounds"] for h in valid)
            exp_acc = (
                sum(h["rounds"] * h["expected_accepted"] for h in valid) / total_rounds if total_rounds > 0 else None
            )
            iid_acc = sum(agree**j for j in range(1, k + 1))
            horizon_out[kkey] = {
                "k": k,
                "agreement_rate": agree,
                "rounds": total_rounds,
                "expected_accepted": exp_acc,
                "tokens_per_round": 1.0 + exp_acc if exp_acc is not None else None,
                "iid_expected_accepted": iid_acc,
                "iid_tokens_per_round": 1.0 + iid_acc,
            }
        drafts[pkey] = {"agreement_rate": agree, "horizons": horizon_out}

    verify: dict[str, dict | None] = {}
    for k in horizons:
        kkey = str(k)
        valid_v = [s["verify"][kkey] for s in slices if s["verify"].get(kkey) is not None]
        total_w = sum(v["windows_per_app"] for v in valid_v)
        if total_w <= 0:
            verify[kkey] = None
            continue
        per_app_mean = [
            sum(v["windows_per_app"] * v["per_app_mean"][idx] for v in valid_v) / total_w
            for idx in range(len(per_app_meta))
        ]
        verify[kkey] = {
            "window": k + 1,
            "windows_per_app": total_w,
            "mean_distinct_per_app": sum(per_app_mean) / len(per_app_mean),
            "by_role": _group_means(per_app_mean, per_app_meta, "role"),
            "by_format": _group_means(per_app_mean, per_app_meta, "expert_format"),
            "per_app_mean": per_app_mean,
        }

    speedups: dict[str, dict | None] = {}
    for passes in draft_passes:
        for k in horizons:
            key = f"{passes}pass_k{k}"
            tpr = drafts[str(passes)]["horizons"][str(k)]["tokens_per_round"]
            v = verify[str(k)]
            if tpr is None or v is None:
                speedups[key] = None
            else:
                speedups[key] = expected_speedup(byte_profile, passes, v["per_app_mean"], tpr, k)

    return {"tokens": total_tokens, "drafts": drafts, "verify": verify, "speedups": speedups}


def aggregate_self_draft(
    passage_results: dict[str, dict],
    byte_profile: dict,
    *,
    tier_a_passages: Sequence[str] = TIER_A_PASSAGES,
    tier_b_passage: str = TIER_B_PASSAGE,
    horizons: tuple[int, ...] = HORIZONS,
    draft_passes: tuple[int, ...] = DRAFT_PASSES,
) -> dict:
    """Pool per-passage self-draft measurements over Tier A, all passages, and the long-context tail."""
    if not passage_results:
        raise ValueError("passage_results must not be empty")
    tier_a_entries = [passage_results[p] for p in tier_a_passages if p in passage_results]
    all_entries = list(passage_results.values())
    long_entry = passage_results.get(tier_b_passage)
    long_slice = long_entry.get("from_position_slice") if long_entry is not None else None

    out: dict[str, dict | None] = {
        "tier_a": _pool_slices(tier_a_entries, byte_profile, horizons, draft_passes) if tier_a_entries else None,
        "all_passages": _pool_slices(all_entries, byte_profile, horizons, draft_passes),
        "long_from_position": _pool_slices([long_slice], byte_profile, horizons, draft_passes) if long_slice else None,
    }
    return out


def recommend_go_no_go(aggregate: dict, threshold: float = 1.10) -> dict:
    """Decide go / no-go from pooled weight-byte speedups across all passages."""
    pooled = aggregate.get("all_passages") or aggregate.get("tier_a") or {}
    speedups = {name: val for name, val in pooled.get("speedups", {}).items() if val is not None}
    if not speedups:
        return {
            "decision": "pending",
            "best_config": None,
            "best_draft_passes": None,
            "best_k": None,
            "best_speedup_total_bytes": None,
            "best_speedup_excluding_unembed": None,
            "threshold": threshold,
            "rationale": "No complete draft/verify horizons were measured.",
        }

    best_name, best = max(speedups.items(), key=lambda item: item[1]["speedup_total_bytes"])
    total_sp = float(best["speedup_total_bytes"])
    layer_sp = float(best["speedup_excluding_unembed"])
    decision = "go" if total_sp >= threshold else "no_go"
    if decision == "go":
        rationale = (
            f"Best config {best_name} achieves {total_sp:.3f}x total weight-byte speedup "
            f"({layer_sp:.3f}x excluding unembedding), clearing the {threshold:.2f}x overhead margin."
        )
    else:
        rationale = (
            f"Best config {best_name} reaches only {total_sp:.3f}x total weight-byte speedup "
            f"({layer_sp:.3f}x excluding unembedding), below the {threshold:.2f}x margin needed to pay back "
            "draft KV cache, rollback, and extra verify expert reads."
        )
    return {
        "decision": decision,
        "best_config": best_name,
        "best_draft_passes": best["draft_passes"],
        "best_k": best["k"],
        "best_speedup_total_bytes": total_sp,
        "best_speedup_excluding_unembed": layer_sp,
        "threshold": threshold,
        "rationale": rationale,
    }


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _fmt_mib(num_bytes: float) -> str:
    return f"{num_bytes / 2**20:.1f} MiB"


def _fmt_mb(num_bytes: float) -> str:
    return f"{num_bytes / 1e6:.1f} MB"


def _fmt_opt(val: float | None, fmt: str = ".3f", suffix: str = "") -> str:
    return "—" if val is None else f"{val:{fmt}}{suffix}"


def render_self_draft_markdown(report: dict) -> str:
    """Render a concise Markdown findings summary from a completed `selfdraft` study report."""
    study = report["study"]
    rec = study.get("recommendation", {})
    lines = [
        "# Study Summary: selfdraft",
        "",
        f"- Run ID: `{report.get('run_id', '—')}` | Commit: `{report.get('commit', '—')}` | "
        f"Device: `{study.get('device', '—')}` (`{study.get('compute_dtype', '—')}`)",
        f"- Recommendation: **{rec.get('decision', 'pending').upper()}** — {rec.get('rationale', '')}",
        "",
    ]

    by_p = study.get("byte_profile", {}).get("by_passes", {})
    if by_p:
        rows = [
            [
                f"{p}-pass",
                str(by_p[p]["layer_applications"]),
                _fmt_mb(by_p[p]["dense_bytes"]),
                _fmt_mb(by_p[p]["one_token_expert_bytes"]),
                _fmt_mb(by_p[p]["unembed_bytes"]),
                f"{by_p[p]['layer_bytes_ratio_vs_3pass']:.3f}×",
                f"{by_p[p]['total_bytes_ratio_vs_3pass']:.3f}×",
            ]
            for p in ("1", "2", "3")
            if p in by_p
        ]
        lines += [
            "## Draft Cost (Weight Bytes per 1-Token Step)",
            "",
            *_md_table(
                ["Passes", "Layer Apps", "Dense", "1-Tok Experts", "Unembed", "Layer Ratio", "Total Ratio"],
                rows,
            ),
            "",
        ]

    passages = study.get("passages", {})
    agg_all = (study.get("aggregate") or {}).get("all_passages")
    if passages:
        acc_rows = []
        for name, entry in passages.items():
            for p in ("1", "2"):
                d = entry["drafts"][p]
                h = d["horizons"]
                acc_rows.append(
                    [
                        f"`{name}`",
                        f"{p}-pass",
                        str(entry["tokens"]),
                        f"{d['agreement_rate']:.3f}",
                        f"{_fmt_opt(h['2']['expected_accepted'])} (iid {h['2']['iid_expected_accepted']:.3f})",
                        f"{_fmt_opt(h['4']['expected_accepted'])} (iid {h['4']['iid_expected_accepted']:.3f})",
                        f"{_fmt_opt(h['8']['expected_accepted'])} (iid {h['8']['iid_expected_accepted']:.3f})",
                    ]
                )
        if agg_all:
            for p in ("1", "2"):
                d = agg_all["drafts"][p]
                h = d["horizons"]
                acc_rows.append(
                    [
                        "**all (pooled)**",
                        f"{p}-pass",
                        str(agg_all["tokens"]),
                        f"{d['agreement_rate']:.3f}",
                        f"{_fmt_opt(h['2']['expected_accepted'])} (iid {h['2']['iid_expected_accepted']:.3f})",
                        f"{_fmt_opt(h['4']['expected_accepted'])} (iid {h['4']['iid_expected_accepted']:.3f})",
                        f"{_fmt_opt(h['8']['expected_accepted'])} (iid {h['8']['iid_expected_accepted']:.3f})",
                    ]
                )
        lines += [
            "## Acceptance & Expected Accepted Run Length",
            "",
            *_md_table(
                ["Passage", "Draft", "Tokens", "Top-1 Agree", "E[accept] k=2", "E[accept] k=4", "E[accept] k=8"],
                acc_rows,
            ),
            "",
        ]

    if agg_all:
        sp_rows = []
        for p in ("1", "2"):
            for k in ("2", "4", "8"):
                v = agg_all["verify"].get(k)
                sp = agg_all["speedups"].get(f"{p}pass_k{k}")
                h = agg_all["drafts"][p]["horizons"][k]
                sp_rows.append(
                    [
                        f"{p}-pass",
                        k,
                        _fmt_opt(h["tokens_per_round"]),
                        _fmt_opt(v["mean_distinct_per_app"] if v else None, ".2f"),
                        _fmt_opt(sp["verify_ratio_vs_baseline_total"] if sp else None, ".3f", "×"),
                        _fmt_opt(sp["speedup_total_bytes"] if sp else None, ".3f", "×"),
                        _fmt_opt(sp["speedup_excluding_unembed"] if sp else None, ".3f", "×"),
                        _fmt_opt(sp["break_even_accepted_total"] if sp else None, ".2f"),
                    ]
                )
        lines += [
            "## Pooled Verification Cost & Expected Speedup",
            "",
            *_md_table(
                [
                    "Draft",
                    "k",
                    "Tokens/Round",
                    "Verify Distinct Experts",
                    "Verify Bytes/Base",
                    "Speedup (Total Bytes)",
                    "Speedup (Excl. Unembed)",
                    "Break-Even Accept",
                ],
                sp_rows,
            ),
            "",
        ]

    footprint = study.get("cache_footprint", {})
    if footprint:
        base_fp = footprint["baseline_3pass"]
        fp_rows = [
            [
                "baseline 3-pass",
                "—",
                str(base_fp["entries"]),
                _fmt_mib(base_fp["gpu0_bytes"]),
                _fmt_mib(base_fp["gpu1_bytes"]),
                _fmt_mib(base_fp["total_bytes"]),
            ]
        ]
        for passes in ("1", "2"):
            for opt in ("separate", "shared_prelude_coda"):
                entry = footprint[f"draft_{passes}pass"][opt]
                fp_rows.append(
                    [
                        f"{passes}-pass draft",
                        opt,
                        f"+{entry['extra_entries']}",
                        f"+{_fmt_mib(entry['extra_gpu0_bytes'])} ({_fmt_mib(entry['combined_gpu0_bytes'])})",
                        f"+{_fmt_mib(entry['extra_gpu1_bytes'])} ({_fmt_mib(entry['combined_gpu1_bytes'])})",
                        f"+{_fmt_mib(entry['extra_bytes'])} ({_fmt_mib(entry['combined_bytes'])})",
                    ]
                )
        lines += [
            "## Draft KV + Short-Conv Cache Options (at max_context_length)",
            "",
            *_md_table(
                ["Model", "Cache Option", "Entries", "GPU 0 (Combined)", "GPU 1 (Combined)", "Total (Combined)"],
                fp_rows,
            ),
            "",
        ]

    return "\n".join(lines).rstrip() + "\n"


def render_self_draft_html(report: dict) -> str:
    """Render a self-contained HTML report with charts and tables for the self-draft spike."""
    study = report["study"]
    rec = study.get("recommendation", {})
    by_p = study.get("byte_profile", {}).get("by_passes", {})
    agg_all = (study.get("aggregate") or {}).get("all_passages") or {}
    passages = study.get("passages", {})
    footprint = study.get("cache_footprint", {})

    decision = rec.get("decision", "pending").upper()
    best_sp = rec.get("best_speedup_total_bytes")
    best_sp_str = f"{best_sp:.3f}×" if best_sp is not None else "Pending"
    agree_1 = agg_all.get("drafts", {}).get("1", {}).get("agreement_rate")
    agree_2 = agg_all.get("drafts", {}).get("2", {}).get("agreement_rate")
    agree_tile = (
        f"{agree_1:.1%} / {agree_2:.1%}" if agree_1 is not None and agree_2 is not None else "Pending"
    )
    v_k4 = (agg_all.get("verify", {}).get("4") or {}).get("mean_distinct_per_app")
    v_tile = f"{v_k4:.2f}" if v_k4 is not None else "Pending"

    # Inline SVG bar chart of speedup (total bytes vs excluding unembed) relative to 1.00x break-even.
    speedup_items = []
    for p in ("1", "2"):
        for k in ("2", "4", "8"):
            sp = agg_all.get("speedups", {}).get(f"{p}pass_k{k}")
            if sp is not None:
                speedup_items.append((f"{p}p k={k}", sp["speedup_total_bytes"], sp["speedup_excluding_unembed"]))
    max_sp = max([1.5, *(s[1] for s in speedup_items), *(s[2] for s in speedup_items)])
    svg_h = max(60, 28 + 38 * len(speedup_items))
    chart_x0, chart_w = 90, 440
    break_x = chart_x0 + (1.0 / max_sp) * chart_w
    svg_rows = [
        f'<line x1="{break_x:.1f}" y1="12" x2="{break_x:.1f}" y2="{svg_h - 16}" '
        'stroke="#dc2626" stroke-dasharray="4 3" stroke-width="1.5"/>',
        f'<text x="{break_x:.1f}" y="{svg_h - 3}" text-anchor="middle" font-size="11" '
        'fill="#dc2626">1.00× break-even</text>',
    ]
    for idx, (label, sp_tot, sp_lay) in enumerate(speedup_items):
        y = 18 + idx * 38
        w_tot = (sp_tot / max_sp) * chart_w
        w_lay = (sp_lay / max_sp) * chart_w
        svg_rows.append(
            f'<text x="{chart_x0 - 8}" y="{y + 18}" text-anchor="end" font-size="12" fill="#334155">'
            f"{html.escape(label)}</text>"
            f'<rect x="{chart_x0}" y="{y + 2}" width="{w_tot:.1f}" height="12" rx="3" fill="#2563eb"/>'
            f'<text x="{chart_x0 + w_tot + 6:.1f}" y="{y + 12}" font-size="11" fill="#1e3a8a">{sp_tot:.3f}×</text>'
            f'<rect x="{chart_x0}" y="{y + 16}" width="{w_lay:.1f}" height="10" rx="3" fill="#94a3b8"/>'
            f'<text x="{chart_x0 + w_lay + 6:.1f}" y="{y + 25}" font-size="11" fill="#475569">'
            f"{sp_lay:.3f}× (no unembed)</text>"
        )
    svg_chart = (
        f'<svg viewBox="0 0 660 {svg_h}" width="100%" height="{svg_h}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(svg_rows)
        + "</svg>"
    )

    passage_rows_html = ""
    for name, entry in passages.items():
        for p in ("1", "2"):
            d = entry["drafts"][p]
            h = d["horizons"]
            passage_rows_html += (
                "<tr>"
                f"<td><code>{html.escape(name)}</code></td>"
                f"<td>{p}-pass</td>"
                f"<td>{entry['tokens']}</td>"
                f"<td>{d['agreement_rate']:.1%}</td>"
                f"<td>{_fmt_opt(h['2']['expected_accepted'])} (iid {h['2']['iid_expected_accepted']:.3f})</td>"
                f"<td>{_fmt_opt(h['4']['expected_accepted'])} (iid {h['4']['iid_expected_accepted']:.3f})</td>"
                f"<td>{_fmt_opt(h['8']['expected_accepted'])} (iid {h['8']['iid_expected_accepted']:.3f})</td>"
                "</tr>"
            )

    speedup_rows_html = ""
    for p in ("1", "2"):
        for k in ("2", "4", "8"):
            v = agg_all.get("verify", {}).get(k)
            sp = agg_all.get("speedups", {}).get(f"{p}pass_k{k}")
            h = agg_all.get("drafts", {}).get(p, {}).get("horizons", {}).get(k, {})
            speedup_rows_html += (
                "<tr>"
                f"<td>{p}-pass</td><td>{k}</td>"
                f"<td>{_fmt_opt(h.get('tokens_per_round'))}</td>"
                f"<td>{_fmt_opt(v['mean_distinct_per_app'] if v else None, '.2f')}</td>"
                f"<td>{_fmt_opt(sp['verify_ratio_vs_baseline_total'] if sp else None, '.3f', '×')}</td>"
                f"<td>{_fmt_opt(sp['speedup_total_bytes'] if sp else None, '.3f', '×')}</td>"
                f"<td>{_fmt_opt(sp['speedup_excluding_unembed'] if sp else None, '.3f', '×')}</td>"
                f"<td>{_fmt_opt(sp['break_even_accepted_total'] if sp else None, '.2f')}</td>"
                "</tr>"
            )

    cache_rows_html = ""
    if footprint:
        base_fp = footprint["baseline_3pass"]
        cache_rows_html += (
            f"<tr><td>baseline 3-pass</td><td>—</td><td>{base_fp['entries']}</td>"
            f"<td>{_fmt_mib(base_fp['gpu0_bytes'])}</td><td>{_fmt_mib(base_fp['gpu1_bytes'])}</td>"
            f"<td>{_fmt_mib(base_fp['total_bytes'])}</td></tr>"
        )
        for p in ("1", "2"):
            for opt in ("separate", "shared_prelude_coda"):
                e = footprint[f"draft_{p}pass"][opt]
                cache_rows_html += (
                    f"<tr><td>{p}-pass draft</td><td><code>{opt}</code></td><td>+{e['extra_entries']}</td>"
                    f"<td>+{_fmt_mib(e['extra_gpu0_bytes'])} ({_fmt_mib(e['combined_gpu0_bytes'])})</td>"
                    f"<td>+{_fmt_mib(e['extra_gpu1_bytes'])} ({_fmt_mib(e['combined_gpu1_bytes'])})</td>"
                    f"<td>+{_fmt_mib(e['extra_bytes'])} ({_fmt_mib(e['combined_bytes'])})</td></tr>"
                )

    draft_cost_rows = ""
    for p in ("1", "2", "3"):
        if p in by_p:
            e = by_p[p]
            draft_cost_rows += (
                f"<tr><td>{p}-pass</td><td>{e['layer_applications']}</td>"
                f"<td>{_fmt_mb(e['dense_bytes'])}</td><td>{_fmt_mb(e['one_token_expert_bytes'])}</td>"
                f"<td>{_fmt_mb(e['unembed_bytes'])}</td><td>{e['layer_bytes_ratio_vs_3pass']:.3f}×</td>"
                f"<td>{e['total_bytes_ratio_vs_3pass']:.3f}×</td></tr>"
            )

    device_label = html.escape(str(study.get("device", "")))
    dtype_label = html.escape(str(study.get("compute_dtype", "")))
    best_cfg_label = html.escape(str(rec.get("best_config") or "—"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Self-Speculative Loop Draft Spike (#40)</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --border:#e2e8f0; --text:#0f172a; --muted:#64748b; --radius:10px; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text);
         font-family:system-ui,-apple-system,sans-serif; }}
  .wrap {{ max-width:1040px; margin:0 auto; display:grid; gap:18px; }}
  h1 {{ font-size:20px; margin:0; }}
  h2 {{ font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin:0 0 10px; }}
  .tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }}
  .tile,.card {{ background:var(--card); border:1px solid var(--border); border-radius:var(--radius); padding:16px; }}
  .tile b {{ font-size:24px; display:block; margin-bottom:4px; }}
  .tile span,.note {{ font-size:13px; color:var(--muted); }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
  th,td {{ text-align:right; padding:6px 8px; border-bottom:1px solid var(--border); }}
  th:first-child,td:first-child,th:nth-child(2),td:nth-child(2) {{ text-align:left; }}
</style></head><body>
<div class="wrap">
  <h1>Self-Speculative Loop Draft Spike (#40) — {device_label} ({dtype_label})</h1>
  <div class="tiles">
    <div class="tile"><b>{html.escape(decision)}</b><span>{html.escape(rec.get('rationale', ''))}</span></div>
    <div class="tile"><b>{html.escape(best_sp_str)}</b><span>Best total-bytes speedup ({best_cfg_label})</span></div>
    <div class="tile"><b>{html.escape(agree_tile)}</b><span>Pooled top-1 agreement (1-pass / 2-pass)</span></div>
    <div class="tile"><b>{html.escape(v_tile)}</b><span>Mean distinct experts at verify k=4 (5 positions)</span></div>
  </div>
  <div class="card"><h2>Expected Weight-Byte Speedup vs 1.00× Break-Even</h2>{svg_chart}</div>
  <div class="card"><h2>Pooled Speedup &amp; Verification Cost</h2>
    <table><tr><th>Draft</th><th>k</th><th>Tokens/Round</th><th>Distinct Experts</th>
    <th>Verify/Base</th><th>Speedup (Total)</th><th>Speedup (No Unembed)</th>
    <th>Break-Even Accept</th></tr>{speedup_rows_html}</table>
  </div>
  <div class="card"><h2>Per-Passage Agreement &amp; Accepted Run Length (Actual vs i.i.d.)</h2>
    <table><tr><th>Passage</th><th>Draft</th><th>Tokens</th><th>Top-1 Agree</th>
    <th>E[accept] k=2</th><th>E[accept] k=4</th><th>E[accept] k=8</th></tr>{passage_rows_html}</table>
  </div>
  <div class="card"><h2>Draft Cost (Weight Bytes per 1-Token Forward)</h2>
    <table><tr><th>Passes</th><th>Layer Apps</th><th>Dense</th><th>1-Tok Experts</th>
    <th>Unembed</th><th>Layer Ratio</th><th>Total Ratio</th></tr>{draft_cost_rows}</table>
  </div>
  <div class="card"><h2>Cache Footprint Options (at max_context_length)</h2>
    <table><tr><th>Model</th><th>Option</th><th>Entries</th><th>GPU 0 (Combined)</th>
    <th>GPU 1 (Combined)</th><th>Total (Combined)</th></tr>{cache_rows_html}</table>
    <p class="note">Prelude and loop passes 0..p−1 match the 3-pass verifier on accepted tokens;
    only coda inputs differ.</p>
  </div>
</div></body></html>
"""
