"""Tests for Ticket #40 self-speculative decoding spike measurements and study wiring."""

import ast
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_gpu_run_command import PASSED, FakeKaggle
from tiny import Chat, engine_config, prompt, save_quantized_checkpoint

from gpu_run import __main__ as cli
from gpu_run import ablations as ablations_module
from gpu_run import bootstrap
from gpu_run import job as job_module
from gpu_run import self_draft as self_draft_module
from gpu_run.local import GPURunError, Options, run_settings, start_gpu_run
from gpu_run.self_draft import (
    accepted_run_lengths,
    aggregate_self_draft,
    cache_footprint,
    distinct_experts_for_windows,
    expected_speedup,
    measure_passage_self_draft,
    model_byte_profile,
)
from scratchference import layer as layer_module
from scratchference.config import Config
from scratchference.loading import Placement, load_model
from scratchference.model import NonFiniteLogitsError, forward_model


def test_accepted_run_lengths_handles_all_true_clustered_alternating_and_short_sequences():
    # All agreements: every verify step accepts all k drafted tokens and emits k + 1 tokens.
    all_true = accepted_run_lengths([True] * 10, k=4)
    assert all_true["k"] == 4
    assert all_true["positions"] == 10
    assert all_true["agreement_rate"] == pytest.approx(1.0)
    assert all_true["rounds"] == 2
    assert all_true["expected_accepted"] == pytest.approx(4.0)
    assert all_true["tokens_per_round"] == pytest.approx(5.0)
    assert all_true["iid_expected_accepted"] == pytest.approx(4.0)
    assert all_true["acceptance_histogram"] == {"0": 0, "1": 0, "2": 0, "3": 0, "4": 2}

    # Clustered agreements/disagreements: 10 T, 10 F, 4 T -> 13 verify rounds, 12 accepted draft tokens.
    # Because F positions stall 1 token at a time while T runs jump by k+1, actual < i.i.d.
    clustered_seq = [True] * 10 + [False] * 10 + [True] * 4
    clustered = accepted_run_lengths(clustered_seq, k=4)
    p = 14 / 24
    expected_iid = sum(p**j for j in range(1, 5))
    assert clustered["agreement_rate"] == pytest.approx(p)
    assert clustered["rounds"] == 13
    assert clustered["expected_accepted"] == pytest.approx(12 / 13)
    assert clustered["tokens_per_round"] == pytest.approx(25 / 13)
    assert clustered["iid_expected_accepted"] == pytest.approx(expected_iid)
    assert clustered["expected_accepted"] < clustered["iid_expected_accepted"]
    assert clustered["acceptance_histogram"] == {"0": 10, "1": 0, "2": 0, "3": 0, "4": 3}

    # Alternating T/F starting at T: renewal steps align on T every round (r=1), exceeding i.i.d.
    alternating = accepted_run_lengths(torch.tensor([True, False] * 10), k=4)
    assert alternating["agreement_rate"] == pytest.approx(0.5)
    assert alternating["rounds"] == 9
    assert alternating["expected_accepted"] == pytest.approx(1.0)
    assert alternating["tokens_per_round"] == pytest.approx(2.0)
    assert alternating["iid_expected_accepted"] == pytest.approx(0.9375)
    assert alternating["acceptance_histogram"] == {"0": 0, "1": 9, "2": 0, "3": 0, "4": 0}

    # Sequence shorter than horizon k cannot complete a full k-token draft round.
    too_short = accepted_run_lengths([True, True, False], k=4)
    assert too_short["rounds"] == 0
    assert too_short["expected_accepted"] is None
    assert too_short["tokens_per_round"] is None
    assert too_short["agreement_rate"] == pytest.approx(2 / 3)

    with pytest.raises(ValueError, match="empty"):
        accepted_run_lengths([], k=2)
    with pytest.raises(ValueError, match="k"):
        accepted_run_lengths([True, False], k=0)


def test_distinct_experts_for_windows_matches_exact_window_unions():
    # App 0: positions 0..3 choose [0,1], [1,2], [0,2], [0,3].
    # Windows of size 3:
    #   [0:3] -> {0, 1, 2} (3)
    #   [1:4] -> {0, 1, 2, 3} (4) -> mean = 3.5
    app0 = torch.tensor([[0, 1], [1, 2], [0, 2], [0, 3]], dtype=torch.int64)
    # App 1: constant routing [4, 5] at every position -> always 2 distinct experts.
    app1 = torch.tensor([[4, 5], [4, 5], [4, 5], [4, 5]], dtype=torch.int64)

    measured = distinct_experts_for_windows([app0, app1], window=3, num_experts=8)

    assert measured["window"] == 3
    assert measured["windows_per_app"] == 2
    assert measured["per_app_mean"] == [pytest.approx(3.5), pytest.approx(2.0)]
    assert measured["mean_distinct_per_app"] == pytest.approx(2.75)
    assert measured["max_distinct"] == 4

    # Cross-check against a randomized 20-token x 3-app tensor and brute-force unique().
    gen = torch.Generator().manual_seed(11)
    apps = [torch.stack([torch.randperm(10, generator=gen)[:3] for _ in range(20)]) for _ in range(3)]
    window = 5
    randomized = distinct_experts_for_windows(apps, window=window, num_experts=10)
    expected_per_app = [
        sum(int(app[i : i + window].unique().numel()) for i in range(20 - window + 1)) / (20 - window + 1)
        for app in apps
    ]
    assert randomized["per_app_mean"] == [pytest.approx(v) for v in expected_per_app]
    assert randomized["mean_distinct_per_app"] == pytest.approx(sum(expected_per_app) / 3)

    with pytest.raises(ValueError, match="window"):
        distinct_experts_for_windows([app0], window=0, num_experts=8)
    with pytest.raises(ValueError, match="at least"):
        distinct_experts_for_windows([app0], window=5, num_experts=8)
    with pytest.raises(ValueError, match="empty"):
        distinct_experts_for_windows([], window=3, num_experts=8)


def test_model_byte_profile_cache_footprint_and_speedup_with_quantized_experts(checkpoint, tmp_path):
    # Tiny config with moe_intermediate_size=32 so save_quantized_checkpoint packs layers 0..5 NVFP4 and 6..7 MXFP8.
    from tiny import reference_model, save_checkpoint

    quant_dir = tmp_path / "quant"
    quant_dir.mkdir()
    ref = reference_model(moe_intermediate_size=32)
    raw_ckpt = save_checkpoint(ref, tmp_path / "raw")
    quant_ckpt = save_quantized_checkpoint(raw_ckpt, quant_dir, first_mxfp8_layer=6)
    cfg = engine_config()
    q_model = load_model(quant_ckpt, cfg, Placement(compute_dtype=torch.float16))

    profile = model_byte_profile(cfg, q_model)
    by_p = profile["by_passes"]
    # Tiny config: prelude 2 + loop 4*passes + coda 2 -> 8, 12, 16 layer applications.
    assert [by_p[str(p)]["layer_applications"] for p in (1, 2, 3)] == [8, 12, 16]
    assert len(profile["per_app_3pass"]) == 16
    assert {app["expert_format"] for app in profile["per_app_3pass"][:-2]} == {"nvfp4"}
    assert {app["expert_format"] for app in profile["per_app_3pass"][-2:]} == {"mxfp8"}
    assert by_p["1"]["dense_bytes"] < by_p["2"]["dense_bytes"] < by_p["3"]["dense_bytes"]
    assert by_p["1"]["layer_bytes_ratio_vs_3pass"] < by_p["2"]["layer_bytes_ratio_vs_3pass"] < 1.0
    assert by_p["1"]["total_bytes_ratio_vs_3pass"] > by_p["1"]["layer_bytes_ratio_vs_3pass"]

    # Real Inkling 2 Mini cache footprint at 32k context in FP16 split at layer 13:
    # 3-pass has 48 apps (24 + 24 at split 13; 4 global apps on GPU 0 and 4 global apps on GPU 1).
    real_cfg = Config()
    real_placement = Placement("cuda:0", "cuda:1", split=13, compute_dtype=torch.float16)
    footprint = cache_footprint(real_cfg, real_placement, sconv_taps=4)
    assert footprint["baseline_3pass"]["entries"] == 48
    assert footprint["baseline_3pass"]["gpu0_bytes"] / 2**30 == pytest.approx(0.60, abs=0.02)
    assert footprint["baseline_3pass"]["gpu1_bytes"] / 2**30 == pytest.approx(0.57, abs=0.02)
    assert footprint["draft_1pass"]["separate"]["extra_entries"] == 24
    assert footprint["draft_1pass"]["shared_prelude_coda"]["extra_entries"] == 12
    assert footprint["draft_2pass"]["separate"]["extra_entries"] == 36
    assert footprint["draft_2pass"]["shared_prelude_coda"]["extra_entries"] == 24
    # Sharing prelude (layers 0..5) and coda (layers 18..23) halves the 1-pass draft KV cache overhead.
    assert footprint["draft_1pass"]["shared_prelude_coda"]["extra_bytes"] * 2 == pytest.approx(
        footprint["draft_1pass"]["separate"]["extra_bytes"], rel=0.01
    )

    # Speedup math check against exact hand calculation on the tiny quantized profile:
    # If verify reads the exact 1-token expert count (top_k=3) and 1 token per round is emitted for k=2,
    # round_bytes = 2 * draft + baseline, so speedup = baseline / (2 * draft + baseline).
    baseline_bytes = by_p["3"]["total_bytes_per_token"]
    draft1_bytes = by_p["1"]["total_bytes_per_token"]
    verify_1tok = [float(cfg.num_experts_per_tok)] * len(profile["per_app_3pass"])
    sp = expected_speedup(profile, draft_passes=1, verify_mean_distinct_per_app=verify_1tok, tokens_per_round=1.0, k=2)
    expected_ratio = baseline_bytes / (2 * draft1_bytes + baseline_bytes)
    assert sp["speedup_total_bytes"] == pytest.approx(expected_ratio)
    assert sp["verify_step_bytes"] == baseline_bytes
    assert sp["break_even_accepted_total"] == pytest.approx((2 * draft1_bytes + baseline_bytes) / baseline_bytes - 1.0)


def test_measure_passage_self_draft_matches_brute_force_and_captures_all_layer_apps(checkpoint):
    config = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, config)
    tokens = prompt()[0].tolist()  # 12 tokens: long enough for k=2, 4, 8 (window 9 <= 12)

    measured = measure_passage_self_draft(
        config, model, tokens, passage="tiny_prompt", from_position=6, horizons=(2, 4, 8), draft_passes=(1, 2)
    )
    assert measured["passage"] == "tiny_prompt"
    assert measured["tokens"] == 12
    assert measured["from_position"] == 6
    assert measured["layer_applications"] == 16

    # Independent one-shot brute-force check of 1-pass and 2-pass argmax vs 3-pass argmax.
    tokens_t = torch.tensor([tokens], dtype=torch.long)
    with torch.inference_mode():
        top1_3 = forward_model(config, model, tokens_t)[0].argmax(dim=-1)
        top1_2 = forward_model(dataclasses.replace(config, loop_num_passes=2), model, tokens_t)[0].argmax(dim=-1)
        top1_1 = forward_model(dataclasses.replace(config, loop_num_passes=1), model, tokens_t)[0].argmax(dim=-1)

    for passes, top1_draft in ((1, top1_1), (2, top1_2)):
        agreed = (top1_draft == top1_3).tolist()
        draft_entry = measured["drafts"][str(passes)]
        assert draft_entry["agreement_rate"] == pytest.approx(sum(agreed) / len(agreed))
        for k in (2, 4, 8):
            expected_runs = accepted_run_lengths(agreed, k)
            got_runs = draft_entry["horizons"][str(k)]
            assert got_runs["expected_accepted"] == pytest.approx(expected_runs["expected_accepted"])
            assert got_runs["rounds"] == expected_runs["rounds"]

    # Verify cost covers all 16 layer applications (prelude 2, loop 12, coda 2).
    for k in (2, 4, 8):
        v = measured["verify"][str(k)]
        assert v["window"] == k + 1
        assert len(v["per_app_mean"]) == 16
        assert set(v["by_role"]) == {"prelude", "loop", "coda"}
        assert config.num_experts_per_tok <= v["mean_distinct_per_app"] <= min(6, config.num_experts_per_tok * (k + 1))

    # from_position slice (tokens 6..11, length 6): k=2 and k=4 have rounds, k=8 has 0 rounds.
    assert measured["from_position_slice"]["tokens"] == 6
    assert measured["from_position_slice"]["drafts"]["1"]["agreement_rate"] == pytest.approx(
        ((top1_1 == top1_3)[6:]).float().mean().item()
    )
    assert measured["from_position_slice"]["drafts"]["1"]["horizons"]["8"]["rounds"] == 0

    # NonFiniteLogitsError propagates cleanly and restores layer_module.moe without leaking wrapper.
    orig_moe = layer_module.moe
    nan_unembed = model.unembedding.clone()
    nan_unembed[0, 0] = float("nan")
    broken_model = dataclasses.replace(model, unembedding=nan_unembed)
    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        measure_passage_self_draft(config, broken_model, tokens, passage="broken")
    assert layer_module.moe is orig_moe


def test_aggregate_self_draft_pools_tier_a_and_all_passages(checkpoint):
    config = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, config)
    profile = model_byte_profile(config, model)
    tokens_a = prompt()[0].tolist()
    tokens_b = list(reversed(tokens_a)) + tokens_a[:4]  # 16 tokens

    res_a = measure_passage_self_draft(config, model, tokens_a, passage="perplexity_short")
    res_b = measure_passage_self_draft(config, model, tokens_b, passage="code")
    res_long = measure_passage_self_draft(config, model, tokens_b, passage="perplexity_long", from_position=6)

    agg = aggregate_self_draft(
        {"perplexity_short": res_a, "code": res_b, "perplexity_long": res_long},
        profile,
        tier_a_passages=("perplexity_short", "code"),
        tier_b_passage="perplexity_long",
    )

    assert set(agg) == {"tier_a", "all_passages", "long_from_position"}
    # Token-weighted agreement rate across perplexity_short (12 tokens) and code (16 tokens).
    exp_agree_1 = (12 * res_a["drafts"]["1"]["agreement_rate"] + 16 * res_b["drafts"]["1"]["agreement_rate"]) / 28
    assert agg["tier_a"]["drafts"]["1"]["agreement_rate"] == pytest.approx(exp_agree_1)
    # Pooled expected accepted is round-weighted across passages.
    r_a = res_a["drafts"]["1"]["horizons"]["2"]
    r_b = res_b["drafts"]["1"]["horizons"]["2"]
    exp_acc = (r_a["rounds"] * r_a["expected_accepted"] + r_b["rounds"] * r_b["expected_accepted"]) / (
        r_a["rounds"] + r_b["rounds"]
    )
    assert agg["tier_a"]["drafts"]["1"]["horizons"]["2"]["expected_accepted"] == pytest.approx(exp_acc)
    assert agg["long_from_position"]["tokens"] == 10


def _make_git_repo(root: Path) -> Path:
    root.mkdir(exist_ok=True)
    (root / "tracked.py").write_text("hello\n")
    subprocess.run(["git", "-C", str(root), "init", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
        capture_output=True,
    )
    return root


def _pushed_settings(kaggle: FakeKaggle) -> dict:
    text = (kaggle.directory / "pushed" / "job.py").read_text()
    line = next(entry for entry in text.splitlines() if entry.startswith("SETTINGS: dict = "))
    return ast.literal_eval(line.removeprefix("SETTINGS: dict = "))


def test_selfdraft_cli_options_quota_and_job_wiring(monkeypatch, tmp_path):
    options = Options(root=tmp_path, study="selfdraft")
    assert options.study == "selfdraft"

    parsed = cli.parse_args(["--cpu", "--study", "selfdraft"])
    assert parsed.cpu is True and parsed.study == "selfdraft"

    repo = _make_git_repo(tmp_path / "repo")
    assert run_settings(Options(root=repo, study="selfdraft"))["study"] == "selfdraft"

    low_kaggle = FakeKaggle(tmp_path / "kaggle_low", gpu_hours="0.99h", report=PASSED)
    with pytest.raises(GPURunError, match="1.0 h"):
        start_gpu_run(Options(root=repo, kaggle=low_kaggle.command, poll_seconds=0, study="selfdraft"))

    ok_kaggle = FakeKaggle(tmp_path / "kaggle_ok", gpu_hours="1.00h", report=PASSED)
    results = start_gpu_run(Options(root=repo, kaggle=ok_kaggle.command, poll_seconds=0, study="selfdraft"))
    assert json.loads(results.read_text())["status"] == "passed"
    assert _pushed_settings(ok_kaggle)["study"] == "selfdraft"

    assert bootstrap.job_command({"device": "cuda", "study": "selfdraft"}, tmp_path / "r.json", tmp_path)[-2:] == [
        "--study",
        "selfdraft",
    ]

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(total=100_000_000_000, used=75_000_000_000, free=25_000_000_000)
    )
    cpu_job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json", study="selfdraft")
    assert cpu_job.sizes == job_module.SELFDRAFT_REHEARSAL
    assert [name for name, _ in cpu_job.stages()] == ["preflights", "download", "self-draft sweep", "summary"]
    cpu_job.preflights({})  # 25 GB free satisfies 22 GB required (no 8.3 GB log-probs cache).

    gpu_job = job_module.Job(tmp_path, "cuda", tmp_path / "r.json", study="selfdraft")
    assert gpu_job.sizes == job_module.Sizes()

    captured = {}
    monkeypatch.setattr(
        job_module,
        "run_stages",
        lambda stages, res: captured.update(names=[n for n, _ in stages], results=res) or True,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gpu_run.job",
            "--results",
            str(tmp_path / "r.json"),
            "--scratch",
            str(tmp_path),
            "--device",
            "cpu",
            "--study",
            "selfdraft",
        ],
    )
    job_module.main()
    assert captured["names"] == ["preflights", "download", "self-draft sweep", "summary"]


def test_selfdraft_end_to_end_sweep_summary_html_and_fail_fast(checkpoint, monkeypatch, tmp_path):
    # Use a 12-token chat so all horizons k in (2, 4, 8) run cleanly on CPU rehearsal.
    config = engine_config(prefill_chunk_size=5)
    results_path = tmp_path / "results.json"
    results_path.write_text(
        json.dumps({"run_id": "r-sd", "commit": "abc1234", "device": "cpu", "study": "selfdraft", "stages": []})
    )
    job = job_module.Job(tmp_path, "cpu", results_path, study="selfdraft")
    job.engine = config, load_model(checkpoint, config)
    job.chat = Chat()

    snapshots: list[int] = []
    real_write = job_module.write_report

    def spy_write(report: dict, path: Path) -> None:
        sd = report.get("study")
        if isinstance(sd, dict):
            snapshots.append(len(sd.get("passages", {})))
        real_write(report, path)

    monkeypatch.setattr(job_module, "write_report", spy_write)

    stages = [stage for stage in job.stages() if stage[0] in ("self-draft sweep", "summary")]
    assert job_module.run_stages(stages, results_path), results_path.read_text()

    report = json.loads(results_path.read_text())
    study = report["study"]
    assert study["name"] == "selfdraft"
    expected_passages = (*ablations_module.TIER_A_PASSAGES, ablations_module.TIER_B_PASSAGE)
    assert list(study["passages"]) == list(expected_passages)
    assert all(count in snapshots for count in range(1, len(expected_passages) + 1))
    assert study["recommendation"]["decision"] in ("go", "no_go")
    assert "cache_footprint" in study and "byte_profile" in study
    assert "all_passages" in study["aggregate"] and "tier_a" in study["aggregate"]

    summary_md = tmp_path / "summary.md"
    summary_html = tmp_path / "self_draft.html"
    assert summary_md.is_file() and summary_html.is_file()
    md_text = summary_md.read_text(encoding="utf-8")
    html_text = summary_html.read_text(encoding="utf-8")
    for token in ("selfdraft", "1-pass", "2-pass", "perplexity_short", "perplexity_long", "shared_prelude_coda"):
        assert token in md_text or token in html_text
    assert "<html" in html_text and "</table>" in html_text and "<svg" in html_text

    # Markdown table integrity check.
    md_lines = md_text.splitlines()
    for idx, line in enumerate(md_lines[:-1]):
        if line.startswith("|") and md_lines[idx + 1].startswith("|---"):
            cols = len(line.strip("|").split("|"))
            for row in md_lines[idx + 1 :]:
                if not row.startswith("|"):
                    break
                assert len(row.strip("|").split("|")) == cols

    cli_text = cli.summary(report)
    assert "selfdraft" in cli_text
    assert "summary.md" in cli_text

    # Non-finite logits mid-sweep preserve finished passages and fail the sweep stage.
    fail_dir = tmp_path / "fail_mid"
    fail_dir.mkdir()
    fail_results = fail_dir / "results.json"
    fail_job = job_module.Job(fail_dir, "cpu", fail_results, study="selfdraft")
    fail_job.engine = config, load_model(checkpoint, config)
    fail_job.chat = Chat()
    real_measure = self_draft_module.measure_passage_self_draft

    def poison_second(*args, **kwargs):
        if kwargs.get("passage") == "code":
            fail_job.engine[1].unembedding.fill_(float("nan"))
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(self_draft_module, "measure_passage_self_draft", poison_second)
    assert not job_module.run_stages([s for s in fail_job.stages() if s[0] == "self-draft sweep"], fail_results)
    fail_report = json.loads(fail_results.read_text())
    assert fail_report["failed_stage"] == "self-draft sweep"
    assert "NonFiniteLogitsError" in fail_report["message"]
    assert list(fail_report["study"]["passages"]) == ["perplexity_short"]

