"""Ablation evaluation harness: cached FP32 baseline log-probs, exact KLD, top-1, PPL and block-bootstrap CIs."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from gpu_run.telemetry import LoopTelemetry
from scratchference.cache import Cache
from scratchference.config import Config
from scratchference.interventions import Interventions
from scratchference.loading import Model
from scratchference.model import NonFiniteLogitsError, forward_model

KLD_SLICE_ROWS: int = 64

TIER_A_PASSAGES: tuple[str, ...] = ("perplexity_short", "code", "mathematics", "non_english")
TIER_B_PASSAGE: str = "perplexity_long"

StudyKind = Literal["loop", "moe", "all"]


@dataclass(frozen=True)
class ConditionSpec:
    """One named Track 1 or Track 3 ablation condition."""

    name: str
    track: Literal["loop", "moe"]
    category: str
    interventions: Interventions
    tier_b: bool
    savings_note: str


LOOP_CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(
        name="kv_p1_to_p23_all",
        track="loop",
        category="kv_sharing",
        interventions=Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"),
        tier_b=True,
        savings_note="-67% loop KV / -50% global KV",
    ),
    ConditionSpec(
        name="kv_p1_to_p23_local",
        track="loop",
        category="kv_sharing",
        interventions=Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="local"),
        tier_b=True,
        savings_note="-67% local loop KV",
    ),
    ConditionSpec(
        name="kv_p1_to_p23_global",
        track="loop",
        category="kv_sharing",
        interventions=Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="global"),
        tier_b=True,
        savings_note="-50% long-context global KV",
    ),
    ConditionSpec(
        name="kv_p2_to_p3_all",
        track="loop",
        category="kv_sharing",
        interventions=Interventions(kv_share_source=((2, 1),), kv_share_scope="all"),
        tier_b=True,
        savings_note="-33% loop KV / -25% global KV",
    ),
    ConditionSpec(
        name="kv_p2_to_p3_global",
        track="loop",
        category="kv_sharing",
        interventions=Interventions(kv_share_source=((2, 1),), kv_share_scope="global"),
        tier_b=True,
        savings_note="-25% long-context global KV",
    ),
    ConditionSpec(
        name="bypass_gate_attn",
        track="loop",
        category="message_gate",
        interventions=Interventions(bypass_message_gates=frozenset({"attn"})),
        tier_b=False,
        savings_note="diagnostic (query message gate off)",
    ),
    ConditionSpec(
        name="bypass_gate_k",
        track="loop",
        category="message_gate",
        interventions=Interventions(bypass_message_gates=frozenset({"k"})),
        tier_b=False,
        savings_note="diagnostic (key message gate off)",
    ),
    ConditionSpec(
        name="bypass_gate_v",
        track="loop",
        category="message_gate",
        interventions=Interventions(bypass_message_gates=frozenset({"v"})),
        tier_b=False,
        savings_note="diagnostic (value message gate off)",
    ),
    ConditionSpec(
        name="bypass_gate_mlp",
        track="loop",
        category="message_gate",
        interventions=Interventions(bypass_message_gates=frozenset({"mlp"})),
        tier_b=False,
        savings_note="diagnostic (MLP message gate off)",
    ),
    ConditionSpec(
        name="bypass_gate_all",
        track="loop",
        category="message_gate",
        interventions=Interventions(bypass_message_gates=frozenset({"attn", "k", "v", "mlp"})),
        tier_b=True,
        savings_note="diagnostic (all message gates off)",
    ),
    ConditionSpec(
        name="block_res_drop_prelude",
        track="loop",
        category="block_residual",
        interventions=Interventions(loop_block_residual="drop_prelude"),
        tier_b=False,
        savings_note="diagnostic (drop prelude block_0 in loop)",
    ),
    ConditionSpec(
        name="block_res_latest_only",
        track="loop",
        category="block_residual",
        interventions=Interventions(loop_block_residual="latest_only"),
        tier_b=True,
        savings_note="diagnostic (latest block boundary only in loop)",
    ),
)

MOE_CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(
        name="topk_8_4_4",
        track="moe",
        category="moe_top_k",
        interventions=Interventions(loop_top_k=(8, 4, 4)),
        tier_b=True,
        savings_note="-33% loop MoE FLOPs (16/24 slots)",
    ),
    ConditionSpec(
        name="topk_4_4_8",
        track="moe",
        category="moe_top_k",
        interventions=Interventions(loop_top_k=(4, 4, 8)),
        tier_b=True,
        savings_note="-33% loop MoE FLOPs (16/24 slots)",
    ),
    ConditionSpec(
        name="topk_4_6_6",
        track="moe",
        category="moe_top_k",
        interventions=Interventions(loop_top_k=(4, 6, 6)),
        tier_b=False,
        savings_note="-33% loop MoE FLOPs (16/24 slots)",
    ),
    ConditionSpec(
        name="topk_6_6_6",
        track="moe",
        category="moe_top_k",
        interventions=Interventions(loop_top_k=(6, 6, 6)),
        tier_b=False,
        savings_note="-25% loop MoE FLOPs (18/24 slots)",
    ),
    ConditionSpec(
        name="topk_4_4_4",
        track="moe",
        category="moe_top_k",
        interventions=Interventions(loop_top_k=(4, 4, 4)),
        tier_b=True,
        savings_note="-50% loop MoE FLOPs (12/24 slots)",
    ),
    ConditionSpec(
        name="route_p1_to_p23",
        track="moe",
        category="route_reuse",
        interventions=Interventions(route_reuse_source=((1, 0), (2, 0))),
        tier_b=True,
        savings_note="up to 3x fewer unique loop experts/token",
    ),
    ConditionSpec(
        name="route_p2_to_p3",
        track="moe",
        category="route_reuse",
        interventions=Interventions(route_reuse_source=((2, 1),)),
        tier_b=True,
        savings_note="up to 1.5x fewer unique loop experts/token",
    ),
)


def conditions_for_study(study: StudyKind) -> tuple[ConditionSpec, ...]:
    """Return the predefined condition suite for `study` (`'loop'`, `'moe'`, or `'all'`)."""
    if study == "loop":
        return LOOP_CONDITIONS
    if study == "moe":
        return MOE_CONDITIONS
    if study == "all":
        return LOOP_CONDITIONS + MOE_CONDITIONS
    raise ValueError(f"study must be 'loop', 'moe' or 'all', not {study!r}")


def _percentile_ci(samples: Tensor, quantiles: Tensor) -> dict[str, float]:
    bounds = torch.quantile(samples, quantiles)
    return {"low": float(bounds[0].item()), "high": float(bounds[1].item())}


def paired_block_bootstrap(
    kld: Tensor,
    top1_match: Tensor,
    base_losses: Tensor,
    abl_losses: Tensor,
    *,
    block_size: int = 32,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """Deterministic paired moving-block bootstrap 95% CIs over contiguous token blocks."""
    if block_size < 1:
        raise ValueError(f"block_size must be at least 1, not {block_size}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, not {n_resamples}")

    vectors = tuple(
        v.detach().to(device="cpu", dtype=torch.float64) for v in (kld, top1_match, base_losses, abl_losses)
    )
    if any(v.ndim != 1 for v in vectors):
        raise ValueError("bootstrap metric tensors must be 1-dimensional")
    n = vectors[0].numel()
    if n == 0:
        raise ValueError("cannot bootstrap empty metric tensors")
    if any(v.numel() != n for v in vectors[1:]):
        raise ValueError(f"all metric tensors must have equal length, got {[v.numel() for v in vectors]}")
    kld_t, top1_t, base_t, abl_t = vectors

    effective_block = min(block_size, max(1, n // 2)) if n >= 2 else 1
    n_blocks = math.ceil(n / effective_block)
    max_start = n - effective_block

    generator = torch.Generator(device="cpu").manual_seed(seed)
    starts = torch.randint(0, max_start + 1, (n_resamples, n_blocks), generator=generator)
    offsets = torch.arange(effective_block, dtype=torch.int64)
    indices = (starts.unsqueeze(-1) + offsets).reshape(n_resamples, -1)[:, :n]

    kld_samples = kld_t[indices].mean(dim=1)
    top1_samples = top1_t[indices].mean(dim=1)
    ppl_delta_samples = abl_t[indices].mean(dim=1).exp() - base_t[indices].mean(dim=1).exp()

    quantiles = torch.tensor([0.025, 0.975], dtype=torch.float64)
    return {
        "block_size": effective_block,
        "n_resamples": n_resamples,
        "seed": seed,
        "mean_kld": _percentile_ci(kld_samples, quantiles),
        "top1_agreement": _percentile_ci(top1_samples, quantiles),
        "perplexity_delta": _percentile_ci(ppl_delta_samples, quantiles),
    }


@dataclass
class BaselineCache:
    """Cached baseline FP32 log-probabilities on temporary disk plus per-position losses and top-1 tokens."""

    passage: str
    tokens: int
    from_position: int
    predicted_tokens: int
    vocab_size: int
    log_probs_path: Path
    losses: Tensor
    top1: Tensor
    perplexity: float
    perplexity_all_positions: float
    seconds: float
    tokens_per_second: float
    telemetry: dict | None = None

    def summary(self) -> dict:
        """Compact JSON-serializable summary of baseline perplexity and timing."""
        return {
            "passage": self.passage,
            "tokens": self.tokens,
            "from_position": self.from_position,
            "predicted_tokens": self.predicted_tokens,
            "vocab_size": self.vocab_size,
            "perplexity": self.perplexity,
            "perplexity_all_positions": self.perplexity_all_positions,
            "seconds": round(self.seconds, 2),
            "tokens_per_second": self.tokens_per_second,
        }


def _model_uses_cuda(model: Model) -> bool:
    return (
        model.embedding.is_cuda
        or model.unembedding.is_cuda
        or any(layer.device.type == "cuda" for layer in model.layers)
    )


def _check_finite_logits(logits: Tensor) -> None:
    if not torch.isfinite(logits).all():
        raise NonFiniteLogitsError("the logits are not all finite before the softcap")


def _slice_log_probs_losses_top1(
    logits: Tensor, passage_tensor: Tensor, first: int, start: int, end: int
) -> tuple[Tensor, Tensor, Tensor]:
    sub_lp = F.log_softmax(logits[start - first : end - first].float(), dim=-1)
    sub_targets = passage_tensor[0, start + 1 : end + 1].to(sub_lp.device)
    sub_losses = F.nll_loss(sub_lp, sub_targets, reduction="none").double().cpu()
    sub_top1 = sub_lp.argmax(dim=-1).to(dtype=torch.int64, device="cpu")
    return sub_lp.cpu(), sub_losses, sub_top1


@torch.inference_mode()
def measure_baseline(
    config: Config,
    model: Model,
    token_ids: Sequence[int],
    scratch_path: str | Path,
    *,
    passage: str = "",
    from_position: int = 0,
    collect_telemetry: bool = True,
) -> BaselineCache:
    """Run the unablated model once, stream FP32 log-probs to `scratch_path`, and optionally collect telemetry."""
    tokens_list = list(token_ids)
    predictions = len(tokens_list) - 1
    if predictions < 1:
        raise ValueError(f"need at least 2 tokens to make predictions, got {len(tokens_list)}")
    if not 0 <= from_position < predictions:
        raise ValueError(
            f"from_position must satisfy 0 <= from_position < {predictions}, got {from_position}"
        )

    path = Path(scratch_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

    predicted_tokens = predictions - from_position
    vocab_size = config.unpadded_vocab_size
    mm: Tensor | None = None
    cache: Cache | None = Cache(config)
    succeeded = False

    try:
        mm = torch.from_file(str(path), shared=True, size=predicted_tokens * vocab_size, dtype=torch.float32).view(
            predicted_tokens, vocab_size
        )
        telemetry = LoopTelemetry(config) if collect_telemetry else None
        passage_tensor = torch.tensor([tokens_list], dtype=torch.long, device=model.embedding.device)

        all_losses: list[Tensor] = []
        eval_losses: list[Tensor] = []
        eval_top1: list[Tensor] = []

        started = perf_counter()
        for first in range(0, len(tokens_list), config.prefill_chunk_size):
            chunk = passage_tensor[:, first : first + config.prefill_chunk_size]
            logits = forward_model(config, model, chunk, cache, probe=telemetry)[0]
            _check_finite_logits(logits)

            pred_end = min(first + logits.shape[0], predictions)
            pre_end = min(pred_end, from_position)
            for s in range(first, pre_end, KLD_SLICE_ROWS):
                e = min(s + KLD_SLICE_ROWS, pre_end)
                sub_logits = logits[s - first : e - first].float()
                sub_targets = passage_tensor[0, s + 1 : e + 1].to(sub_logits.device)
                all_losses.append(F.cross_entropy(sub_logits, sub_targets, reduction="none").double().cpu())

            eval_start = max(first, from_position)
            for s in range(eval_start, pred_end, KLD_SLICE_ROWS):
                e = min(s + KLD_SLICE_ROWS, pred_end)
                sub_lp_cpu, sub_losses, sub_top1 = _slice_log_probs_losses_top1(logits, passage_tensor, first, s, e)
                mm[s - from_position : e - from_position].copy_(sub_lp_cpu)
                all_losses.append(sub_losses)
                eval_losses.append(sub_losses)
                eval_top1.append(sub_top1)
                del sub_lp_cpu

            del logits

        seconds = perf_counter() - started
        losses = torch.cat(eval_losses)
        top1 = torch.cat(eval_top1)
        all_losses_cat = torch.cat(all_losses)
        succeeded = True
    finally:
        del mm
        del cache
        if not succeeded:
            path.unlink(missing_ok=True)
        if _model_uses_cuda(model):
            torch.cuda.empty_cache()

    return BaselineCache(
        passage=passage,
        tokens=len(tokens_list),
        from_position=from_position,
        predicted_tokens=predicted_tokens,
        vocab_size=vocab_size,
        log_probs_path=path,
        losses=losses,
        top1=top1,
        perplexity=math.exp(losses.mean().item()),
        perplexity_all_positions=math.exp(all_losses_cat.mean().item()),
        seconds=round(seconds, 2),
        tokens_per_second=len(tokens_list) / max(seconds, 1e-12),
        telemetry=telemetry.summary() if telemetry is not None else None,
    )


@torch.inference_mode()
def evaluate_intervention(
    config: Config,
    model: Model,
    token_ids: Sequence[int],
    baseline: BaselineCache,
    interventions: Interventions,
    *,
    block_size: int = 32,
    n_resamples: int = 1000,
    seed: int = 0,
) -> dict:
    """Evaluate `interventions` against cached FP32 `baseline` log-probs with exact KLD and block-bootstrap CIs."""
    interventions.validate_for(config)
    tokens_list = list(token_ids)
    if len(tokens_list) != baseline.tokens:
        raise ValueError(f"token_ids length ({len(tokens_list)}) does not match baseline ({baseline.tokens})")
    if config.unpadded_vocab_size != baseline.vocab_size:
        raise ValueError(
            f"config.unpadded_vocab_size ({config.unpadded_vocab_size}) does not match baseline ({baseline.vocab_size})"
        )
    predictions = len(tokens_list) - 1
    from_position = baseline.from_position
    predicted_tokens = predictions - from_position
    if predicted_tokens <= 0 or predicted_tokens != baseline.predicted_tokens:
        raise ValueError(
            f"predicted_tokens ({predicted_tokens}) does not match baseline ({baseline.predicted_tokens})"
        )
    if not baseline.log_probs_path.exists():
        raise FileNotFoundError(f"baseline log-probs file not found: {baseline.log_probs_path}")

    mm: Tensor | None = None
    cache: Cache | None = Cache(config)

    try:
        mm = torch.from_file(
            str(baseline.log_probs_path),
            shared=False,
            size=predicted_tokens * baseline.vocab_size,
            dtype=torch.float32,
        ).view(predicted_tokens, baseline.vocab_size)
        passage_tensor = torch.tensor([tokens_list], dtype=torch.long, device=model.embedding.device)

        kld_parts: list[Tensor] = []
        abl_losses_parts: list[Tensor] = []
        abl_top1_parts: list[Tensor] = []

        started = perf_counter()
        for first in range(0, len(tokens_list), config.prefill_chunk_size):
            chunk = passage_tensor[:, first : first + config.prefill_chunk_size]
            logits = forward_model(config, model, chunk, cache, interventions=interventions)[0]
            _check_finite_logits(logits)

            pred_end = min(first + logits.shape[0], predictions)
            eval_start = max(first, from_position)
            for s in range(eval_start, pred_end, KLD_SLICE_ROWS):
                e = min(s + KLD_SLICE_ROWS, pred_end)
                sub_abl_lp_cpu, sub_losses, sub_top1 = _slice_log_probs_losses_top1(logits, passage_tensor, first, s, e)
                base_d = mm[s - from_position : e - from_position].double()
                abl_d = sub_abl_lp_cpu.double()
                sub_kld = (base_d.exp() * (base_d - abl_d)).sum(dim=-1).clamp(min=0.0)
                del base_d, abl_d, sub_abl_lp_cpu

                kld_parts.append(sub_kld)
                abl_losses_parts.append(sub_losses)
                abl_top1_parts.append(sub_top1)

            del logits

        seconds = perf_counter() - started
    finally:
        del mm
        del cache
        if _model_uses_cuda(model):
            torch.cuda.empty_cache()

    kld = torch.cat(kld_parts)
    abl_losses = torch.cat(abl_losses_parts)
    abl_top1 = torch.cat(abl_top1_parts)
    top1_match = (abl_top1 == baseline.top1).to(torch.float64)

    median, p95, p99 = torch.quantile(kld, torch.tensor([0.50, 0.95, 0.99], dtype=torch.float64)).tolist()
    perplexity = math.exp(abl_losses.mean().item())
    perplexity_delta = perplexity - baseline.perplexity
    perplexity_delta_pct = (perplexity_delta / baseline.perplexity) * 100.0
    ci_95 = paired_block_bootstrap(
        kld,
        top1_match,
        baseline.losses,
        abl_losses,
        block_size=block_size,
        n_resamples=n_resamples,
        seed=seed,
    )

    return {
        "tokens": len(tokens_list),
        "from_position": from_position,
        "predicted_tokens": predicted_tokens,
        "kld": {
            "mean": float(kld.mean().item()),
            "median": float(median),
            "p95": float(p95),
            "p99": float(p99),
            "max": float(kld.max().item()),
        },
        "top1_agreement": float(top1_match.mean().item()),
        "perplexity": perplexity,
        "baseline_perplexity": baseline.perplexity,
        "perplexity_delta": perplexity_delta,
        "perplexity_delta_pct": perplexity_delta_pct,
        "ci_95": ci_95,
        "seconds": round(seconds, 2),
        "tokens_per_second": len(tokens_list) / max(seconds, 1e-12),
    }


def aggregate_tier_a(passage_results: dict[str, dict]) -> dict:
    """Compute macro (equal-passage) and predicted-token-weighted summaries across Tier A passages."""
    if not passage_results:
        raise ValueError("passage_results must not be empty")
    values = list(passage_results.values())
    total_predicted = sum(result["predicted_tokens"] for result in values)
    if total_predicted <= 0:
        raise ValueError(f"total predicted_tokens must be positive, got {total_predicted}")

    n_passages = len(values)
    metrics = {
        "mean_kld": lambda r: float(r["kld"]["mean"]),
        "top1_agreement": lambda r: float(r["top1_agreement"]),
        "perplexity_delta": lambda r: float(r["perplexity_delta"]),
        "perplexity_delta_pct": lambda r: float(r["perplexity_delta_pct"]),
    }
    macro = {name: sum(extract(r) for r in values) / n_passages for name, extract in metrics.items()}
    token_weighted = {
        name: sum(extract(r) * r["predicted_tokens"] for r in values) / total_predicted
        for name, extract in metrics.items()
    }
    return {
        "passages": list(passage_results.keys()),
        "tokens": sum(result["tokens"] for result in values),
        "predicted_tokens": total_predicted,
        "max_kld": max(float(result["kld"]["max"]) for result in values),
        "macro": macro,
        "token_weighted": token_weighted,
    }
