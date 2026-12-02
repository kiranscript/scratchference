"""Ablation evaluation harness tests on tiny config and CPU."""

import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch
from tiny import engine_config, prompt

from gpu_run.ablations import (
    LOOP_CONDITIONS,
    MOE_CONDITIONS,
    TIER_A_PASSAGES,
    TIER_B_PASSAGE,
    BaselineCache,
    ConditionSpec,
    aggregate_tier_a,
    conditions_for_study,
    evaluate_intervention,
    measure_baseline,
    paired_block_bootstrap,
)
from gpu_run.perplexity import measure_perplexity
from scratchference.config import Config
from scratchference.interventions import Interventions
from scratchference.loading import load_model
from scratchference.model import NonFiniteLogitsError, forward_model

PASSAGES_DIR = Path(__file__).resolve().parent.parent / "gpu_run" / "passages"
CONFIG = engine_config(prefill_chunk_size=5)


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, CONFIG)


def test_condition_suites_match_spec_25_and_validate_for_config():
    assert len(LOOP_CONDITIONS) == 12
    assert len(MOE_CONDITIONS) == 7
    assert all(isinstance(spec, ConditionSpec) for spec in (*LOOP_CONDITIONS, *MOE_CONDITIONS))
    assert all(spec.track == "loop" for spec in LOOP_CONDITIONS)
    assert all(spec.track == "moe" for spec in MOE_CONDITIONS)

    expected_loop_names = (
        "kv_p1_to_p23_all",
        "kv_p1_to_p23_local",
        "kv_p1_to_p23_global",
        "kv_p2_to_p3_all",
        "kv_p2_to_p3_global",
        "bypass_gate_attn",
        "bypass_gate_k",
        "bypass_gate_v",
        "bypass_gate_mlp",
        "bypass_gate_all",
        "block_res_drop_prelude",
        "block_res_latest_only",
    )
    expected_moe_names = (
        "topk_8_4_4",
        "topk_4_4_8",
        "topk_4_6_6",
        "topk_6_6_6",
        "topk_4_4_4",
        "route_p1_to_p23",
        "route_p2_to_p3",
    )
    assert tuple(spec.name for spec in LOOP_CONDITIONS) == expected_loop_names
    assert tuple(spec.name for spec in MOE_CONDITIONS) == expected_moe_names

    all_conditions = conditions_for_study("all")
    assert all_conditions == LOOP_CONDITIONS + MOE_CONDITIONS
    assert conditions_for_study("loop") == LOOP_CONDITIONS
    assert conditions_for_study("moe") == MOE_CONDITIONS
    assert len({spec.name for spec in all_conditions}) == 19

    loop_tier_b = [spec.name for spec in LOOP_CONDITIONS if spec.tier_b]
    moe_tier_b = [spec.name for spec in MOE_CONDITIONS if spec.tier_b]
    assert loop_tier_b == [
        "kv_p1_to_p23_all",
        "kv_p1_to_p23_local",
        "kv_p1_to_p23_global",
        "kv_p2_to_p3_all",
        "kv_p2_to_p3_global",
        "bypass_gate_all",
        "block_res_latest_only",
    ]
    assert moe_tier_b == [
        "topk_8_4_4",
        "topk_4_4_8",
        "topk_4_4_4",
        "route_p1_to_p23",
        "route_p2_to_p3",
    ]

    config = Config()
    for spec in all_conditions:
        spec.interventions.validate_for(config)
        assert spec.category
        assert spec.savings_note

    with pytest.raises(ValueError, match="study"):
        conditions_for_study("invalid")  # type: ignore[arg-type]


def test_tier_passages_match_spec_25_and_exist_on_disk():
    assert TIER_A_PASSAGES == ("perplexity_short", "code", "mathematics", "non_english")
    assert TIER_B_PASSAGE == "perplexity_long"
    for name in (*TIER_A_PASSAGES, TIER_B_PASSAGE):
        assert (PASSAGES_DIR / f"{name}.txt").is_file()


def test_paired_block_bootstrap_constant_zero_diff_gives_zero_width_cis():
    n = 64
    kld = torch.zeros(n, dtype=torch.float64)
    top1_match = torch.ones(n, dtype=torch.float64)
    base_losses = torch.full((n,), 1.5, dtype=torch.float64)
    abl_losses = base_losses.clone()

    ci = paired_block_bootstrap(kld, top1_match, base_losses, abl_losses, block_size=16, n_resamples=200, seed=42)

    assert ci["block_size"] == 16
    assert ci["n_resamples"] == 200
    assert ci["seed"] == 42
    assert ci["mean_kld"] == {"low": 0.0, "high": 0.0}
    assert ci["top1_agreement"] == {"low": 1.0, "high": 1.0}
    assert ci["perplexity_delta"] == {"low": 0.0, "high": 0.0}


def test_paired_block_bootstrap_deterministic_seed_sensitive_and_brackets_point_estimates():
    gen = torch.Generator().manual_seed(7)
    n = 128
    kld = torch.rand(n, generator=gen, dtype=torch.float64) * 0.5
    top1_match = (torch.rand(n, generator=gen) > 0.25).to(torch.float64)
    base_losses = 1.0 + torch.rand(n, generator=gen, dtype=torch.float64)
    abl_losses = base_losses + 0.1 + 0.2 * torch.rand(n, generator=gen, dtype=torch.float64)

    ci_a = paired_block_bootstrap(kld, top1_match, base_losses, abl_losses, block_size=16, n_resamples=1000, seed=0)
    ci_b = paired_block_bootstrap(kld, top1_match, base_losses, abl_losses, block_size=16, n_resamples=1000, seed=0)
    ci_other = paired_block_bootstrap(
        kld, top1_match, base_losses, abl_losses, block_size=16, n_resamples=1000, seed=99
    )

    assert ci_a == ci_b
    assert ci_a != ci_other

    point_estimates = {
        "mean_kld": float(kld.mean().item()),
        "top1_agreement": float(top1_match.mean().item()),
        "perplexity_delta": math.exp(abl_losses.mean().item()) - math.exp(base_losses.mean().item()),
    }
    for key, estimate in point_estimates.items():
        interval = ci_a[key]
        assert interval["low"] <= estimate <= interval["high"]
        assert interval["low"] < interval["high"]


def test_paired_block_bootstrap_small_n_and_validation_errors():
    ci_one = paired_block_bootstrap(
        torch.tensor([0.2]),
        torch.tensor([1.0]),
        torch.tensor([1.0]),
        torch.tensor([1.3]),
        block_size=32,
        n_resamples=50,
        seed=0,
    )
    assert ci_one["block_size"] == 1
    assert ci_one["mean_kld"]["low"] == pytest.approx(0.2)
    assert ci_one["mean_kld"]["high"] == pytest.approx(0.2)

    ci_four = paired_block_bootstrap(
        torch.tensor([0.1, 0.2, 0.3, 0.4]),
        torch.tensor([1.0, 0.0, 1.0, 1.0]),
        torch.tensor([1.0, 1.1, 1.2, 1.3]),
        torch.tensor([1.2, 1.3, 1.4, 1.5]),
        block_size=32,
        n_resamples=100,
        seed=3,
    )
    assert ci_four["block_size"] == 2
    assert ci_four["mean_kld"]["low"] <= 0.25 <= ci_four["mean_kld"]["high"]

    with pytest.raises(ValueError, match="empty"):
        paired_block_bootstrap(torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]))
    with pytest.raises(ValueError, match="length"):
        paired_block_bootstrap(torch.zeros(4), torch.ones(3), torch.ones(4), torch.ones(4))
    with pytest.raises(ValueError, match="block_size"):
        paired_block_bootstrap(torch.zeros(4), torch.ones(4), torch.ones(4), torch.ones(4), block_size=0)
    with pytest.raises(ValueError, match="n_resamples"):
        paired_block_bootstrap(torch.zeros(4), torch.ones(4), torch.ones(4), torch.ones(4), n_resamples=0)


def test_paired_block_bootstrap_samples_tokens_at_both_passage_ends():
    kld = torch.zeros(1000, dtype=torch.float64)
    kld[[0, -1]] = 1.0
    interval = paired_block_bootstrap(kld, torch.ones_like(kld), kld, kld)["mean_kld"]
    assert interval["low"] <= kld.mean() <= interval["high"]


def test_measure_baseline_validates_from_position_and_token_length(model, tmp_path):
    tokens = prompt()[0].tolist()
    with pytest.raises(ValueError, match="from_position"):
        measure_baseline(CONFIG, model, tokens, tmp_path / "neg.bin", from_position=-1)
    with pytest.raises(ValueError, match="from_position"):
        measure_baseline(CONFIG, model, tokens, tmp_path / "end.bin", from_position=len(tokens) - 1)
    with pytest.raises(ValueError, match="2 tokens"):
        measure_baseline(CONFIG, model, [tokens[0]], tmp_path / "short.bin")


def test_measure_baseline_streams_scratch_file_and_identity_intervention_matches(model, tmp_path):
    tokens = prompt()[0].tolist()
    scratch_path = tmp_path / "nested" / "baseline.bin"

    baseline = measure_baseline(
        CONFIG,
        model,
        tokens,
        scratch_path,
        passage="tiny_prompt",
        from_position=5,
        collect_telemetry=True,
    )
    assert isinstance(baseline, BaselineCache)
    assert baseline.passage == "tiny_prompt"
    assert baseline.tokens == len(tokens)
    assert baseline.from_position == 5
    assert baseline.predicted_tokens == len(tokens) - 1 - 5
    assert baseline.vocab_size == CONFIG.unpadded_vocab_size
    assert scratch_path.stat().st_size == baseline.predicted_tokens * CONFIG.unpadded_vocab_size * 4
    assert baseline.losses.shape == (baseline.predicted_tokens,)
    assert baseline.losses.dtype == torch.float64
    assert baseline.top1.shape == (baseline.predicted_tokens,)
    assert baseline.top1.dtype == torch.int64
    assert baseline.telemetry is not None
    assert baseline.telemetry["loop_num_passes"] == CONFIG.loop_num_passes
    json.dumps(baseline.summary())

    ppl_ref = measure_perplexity(CONFIG, model, tokens, from_position=5)
    assert baseline.perplexity == pytest.approx(ppl_ref["perplexity"], rel=1e-6)
    assert baseline.perplexity_all_positions == pytest.approx(ppl_ref["perplexity_all_positions"], rel=1e-6)

    baseline_no_telem = measure_baseline(
        CONFIG, model, tokens, tmp_path / "no_telem.bin", from_position=5, collect_telemetry=False
    )
    assert baseline_no_telem.telemetry is None

    identity = evaluate_intervention(
        CONFIG,
        model,
        tokens,
        baseline,
        Interventions(),
        block_size=4,
        n_resamples=200,
        seed=0,
    )
    assert identity["tokens"] == len(tokens)
    assert identity["from_position"] == 5
    assert identity["predicted_tokens"] == baseline.predicted_tokens
    assert identity["kld"]["mean"] <= 1e-6
    assert identity["kld"]["median"] <= 1e-6
    assert identity["kld"]["p95"] <= 1e-6
    assert identity["kld"]["p99"] <= 1e-6
    assert identity["kld"]["max"] <= 1e-6
    assert identity["top1_agreement"] == 1.0
    assert identity["perplexity_delta"] == pytest.approx(0.0, abs=1e-12)
    assert identity["perplexity_delta_pct"] == pytest.approx(0.0, abs=1e-10)
    assert identity["ci_95"]["top1_agreement"] == {"low": 1.0, "high": 1.0}
    assert identity["ci_95"]["perplexity_delta"]["low"] == pytest.approx(0.0, abs=1e-12)
    assert identity["ci_95"]["perplexity_delta"]["high"] == pytest.approx(0.0, abs=1e-12)
    assert identity["ci_95"]["mean_kld"]["high"] <= 1e-6

    identity_again = evaluate_intervention(
        CONFIG, model, tokens, baseline, Interventions(), block_size=4, n_resamples=200, seed=0
    )
    assert identity["ci_95"] == identity_again["ci_95"]

    round_tripped = json.loads(json.dumps(identity))
    assert round_tripped["top1_agreement"] == 1.0


def _brute_force_metrics(
    config: Config, model, tokens_tensor: torch.Tensor, interventions: Interventions, from_position: int
) -> dict:
    with torch.inference_mode():
        base_logits = forward_model(config, model, tokens_tensor)[0, :-1].float()
        abl_logits = forward_model(config, model, tokens_tensor, interventions=interventions)[0, :-1].float()
    targets = tokens_tensor[0, 1:]
    base_lp = torch.log_softmax(base_logits[from_position:], dim=-1)
    abl_lp = torch.log_softmax(abl_logits[from_position:], dim=-1)
    eval_targets = targets[from_position:]

    base_d = base_lp.double()
    abl_d = abl_lp.double()
    kld = (base_d.exp() * (base_d - abl_d)).sum(dim=-1).clamp(min=0.0)
    top1_agreement = (abl_lp.argmax(dim=-1) == base_lp.argmax(dim=-1)).double().mean().item()

    base_losses = torch.nn.functional.nll_loss(base_lp, eval_targets, reduction="none").double()
    abl_losses = torch.nn.functional.nll_loss(abl_lp, eval_targets, reduction="none").double()
    base_ppl = math.exp(base_losses.mean().item())
    abl_ppl = math.exp(abl_losses.mean().item())
    ppl_delta = abl_ppl - base_ppl
    median, p95, p99 = torch.quantile(kld, torch.tensor([0.50, 0.95, 0.99], dtype=torch.float64)).tolist()
    return {
        "kld": {
            "mean": float(kld.mean().item()),
            "median": float(median),
            "p95": float(p95),
            "p99": float(p99),
            "max": float(kld.max().item()),
        },
        "top1_agreement": float(top1_agreement),
        "baseline_perplexity": base_ppl,
        "perplexity": abl_ppl,
        "perplexity_delta": ppl_delta,
        "perplexity_delta_pct": (ppl_delta / base_ppl) * 100.0,
    }


@pytest.mark.parametrize("from_position", [0, 5, 7])
@pytest.mark.parametrize(
    "interventions",
    [
        pytest.param(Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"), id="kv_p1_to_p23_all"),
        pytest.param(Interventions(bypass_message_gates=frozenset({"attn", "k", "v", "mlp"})), id="bypass_gate_all"),
        pytest.param(Interventions(loop_block_residual="latest_only"), id="block_res_latest_only"),
        pytest.param(Interventions(loop_top_k=(3, 1, 1)), id="topk_3_1_1"),
        pytest.param(Interventions(route_reuse_source=((1, 0), (2, 0))), id="route_p1_to_p23"),
    ],
)
def test_chunked_streaming_matches_brute_force_one_shot(model, tmp_path, from_position, interventions):
    tokens_tensor = prompt()
    token_ids = tokens_tensor[0].tolist()
    scratch_path = tmp_path / f"base_pos_{from_position}.bin"

    baseline = measure_baseline(
        CONFIG, model, token_ids, scratch_path, from_position=from_position, collect_telemetry=False
    )
    measured = evaluate_intervention(
        CONFIG, model, token_ids, baseline, interventions, block_size=4, n_resamples=100, seed=0
    )
    expected = _brute_force_metrics(CONFIG, model, tokens_tensor, interventions, from_position)

    for metric in ("mean", "median", "p95", "p99", "max"):
        assert measured["kld"][metric] == pytest.approx(expected["kld"][metric], abs=1e-5, rel=1e-4)
    assert measured["top1_agreement"] == pytest.approx(expected["top1_agreement"], abs=1e-12)
    assert measured["baseline_perplexity"] == pytest.approx(expected["baseline_perplexity"], rel=1e-5)
    assert measured["perplexity"] == pytest.approx(expected["perplexity"], rel=1e-5)
    assert measured["perplexity_delta"] == pytest.approx(expected["perplexity_delta"], abs=1e-3, rel=1e-4)
    assert measured["perplexity_delta_pct"] == pytest.approx(expected["perplexity_delta_pct"], abs=1e-2, rel=1e-4)


def test_multi_sub_slice_within_single_chunk_matches_brute_force(model, tmp_path):
    long_config = engine_config(prefill_chunk_size=80)
    gen = torch.Generator().manual_seed(123)
    tokens_tensor = torch.randint(0, long_config.unpadded_vocab_size, (1, 70), generator=gen)
    token_ids = tokens_tensor[0].tolist()
    interventions = Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all")

    baseline = measure_baseline(
        long_config, model, token_ids, tmp_path / "long_base.bin", from_position=0, collect_telemetry=False
    )
    measured = evaluate_intervention(
        long_config, model, token_ids, baseline, interventions, block_size=16, n_resamples=100, seed=0
    )
    expected = _brute_force_metrics(long_config, model, tokens_tensor, interventions, 0)

    assert measured["predicted_tokens"] == 69
    for metric in ("mean", "median", "p95", "p99", "max"):
        assert measured["kld"][metric] == pytest.approx(expected["kld"][metric], abs=1e-5, rel=1e-4)
    assert measured["top1_agreement"] == pytest.approx(expected["top1_agreement"], abs=1e-12)
    assert measured["perplexity"] == pytest.approx(expected["perplexity"], rel=1e-5)
    assert measured["perplexity_delta"] == pytest.approx(expected["perplexity_delta"], abs=1e-4)


def test_non_finite_logits_propagate_immediately_and_clean_up_baseline_scratch(model, tmp_path):
    token_ids = list(range(12))
    scratch_ok = tmp_path / "clean.bin"
    baseline = measure_baseline(CONFIG, model, token_ids, scratch_ok, from_position=5, collect_telemetry=False)

    nan_unembedding = model.unembedding.clone()
    nan_unembedding[0, 0] = float("nan")
    broken_unembed_model = dataclasses.replace(model, unembedding=nan_unembedding)

    failed_scratch = tmp_path / "failed_unembed.bin"
    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        measure_baseline(CONFIG, broken_unembed_model, token_ids, failed_scratch, from_position=5)
    assert not failed_scratch.exists()

    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        evaluate_intervention(
            CONFIG,
            broken_unembed_model,
            token_ids,
            baseline,
            Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"),
        )

    # NaN only in chunk 0 (position 0 < from_position=5) must still fail fast before eval positions.
    nan_embedding = model.embedding.clone()
    nan_embedding[token_ids[0]] = float("nan")
    broken_early_model = dataclasses.replace(model, embedding=nan_embedding)

    failed_early = tmp_path / "failed_early.bin"
    for collect_telemetry in (False, True):
        with pytest.raises(NonFiniteLogitsError, match="not all finite"):
            measure_baseline(
                CONFIG, broken_early_model, token_ids, failed_early, from_position=5, collect_telemetry=collect_telemetry
            )
        assert not failed_early.exists()

    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        evaluate_intervention(CONFIG, broken_early_model, token_ids, baseline, Interventions())


def test_aggregate_tier_a_computes_macro_and_token_weighted_summaries():
    passage_results = {
        "perplexity_short": {
            "tokens": 11,
            "predicted_tokens": 10,
            "kld": {"mean": 0.10, "max": 0.40},
            "top1_agreement": 0.90,
            "perplexity_delta": 1.0,
            "perplexity_delta_pct": 10.0,
        },
        "code": {
            "tokens": 31,
            "predicted_tokens": 30,
            "kld": {"mean": 0.50, "max": 1.20},
            "top1_agreement": 0.70,
            "perplexity_delta": 3.0,
            "perplexity_delta_pct": 30.0,
        },
    }

    agg = aggregate_tier_a(passage_results)

    assert agg["passages"] == ["perplexity_short", "code"]
    assert agg["tokens"] == 42
    assert agg["predicted_tokens"] == 40
    assert agg["max_kld"] == 1.20
    assert agg["macro"] == {
        "mean_kld": pytest.approx(0.30),
        "top1_agreement": pytest.approx(0.80),
        "perplexity_delta": pytest.approx(2.0),
        "perplexity_delta_pct": pytest.approx(20.0),
    }
    assert agg["token_weighted"] == {
        "mean_kld": pytest.approx((10 * 0.10 + 30 * 0.50) / 40),
        "top1_agreement": pytest.approx((10 * 0.90 + 30 * 0.70) / 40),
        "perplexity_delta": pytest.approx((10 * 1.0 + 30 * 3.0) / 40),
        "perplexity_delta_pct": pytest.approx((10 * 10.0 + 30 * 30.0) / 40),
    }

    with pytest.raises(ValueError, match="empty"):
        aggregate_tier_a({})
    with pytest.raises(ValueError, match="predicted_tokens"):
        aggregate_tier_a(
            {
                "zero": {
                    "tokens": 1,
                    "predicted_tokens": 0,
                    "kld": {"mean": 0.0, "max": 0.0},
                    "top1_agreement": 1.0,
                    "perplexity_delta": 0.0,
                    "perplexity_delta_pct": 0.0,
                }
            }
        )

