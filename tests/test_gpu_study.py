"""Unit and tiny-config tests for Track 1 + Track 3 study wiring in `gpu_run`."""

import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from test_gpu_run_command import PASSED, FakeKaggle
from tiny import (
    GLOBAL_LAYERS,
    HEADS,
    KV_HEADS,
    SHARED,
    Chat,
    _randomize_constant_weights,
    engine_config,
    save_checkpoint,
)
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from gpu_run import __main__ as cli
from gpu_run import ablations as ablations_module
from gpu_run import bootstrap
from gpu_run import job as job_module
from gpu_run.local import GPURunError, Options, run_settings, start_gpu_run
from scratchference.loading import load_model


def _make_git_repo(root):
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


def test_options_study_validation(tmp_path):
    for valid in (None, "loop", "moe", "all"):
        options = Options(root=tmp_path, study=valid)
        assert options.study == valid

    with pytest.raises(ValueError, match="study"):
        Options(root=tmp_path, study="invalid")


def test_run_settings_includes_study_only_when_set(tmp_path):
    repo = _make_git_repo(tmp_path / "repo")

    default_settings = run_settings(Options(root=repo))
    assert "study" not in default_settings
    assert default_settings["device"] == "cuda"

    for study in ("loop", "moe", "all"):
        study_settings = run_settings(Options(root=repo, study=study))
        assert study_settings["study"] == study


@pytest.mark.parametrize(
    ("study", "too_low", "enough", "expected_min"),
    [
        ("loop", "2.49h", "2.50h", "2.5 h"),
        ("moe", "1.99h", "2.00h", "2.0 h"),
        ("all", "3.99h", "4.00h", "4.0 h"),
    ],
)
def test_study_gpu_quota_minimums_and_settings_push(tmp_path, study, too_low, enough, expected_min):
    repo = _make_git_repo(tmp_path / f"repo_{study}")

    low_kaggle = FakeKaggle(tmp_path / f"kaggle_low_{study}", gpu_hours=too_low, report=PASSED)
    with pytest.raises(GPURunError, match=expected_min):
        start_gpu_run(Options(root=repo, kaggle=low_kaggle.command, poll_seconds=0, study=study))
    assert not [call for call in low_kaggle.calls() if call[0] in ("datasets", "kernels")]

    ok_kaggle = FakeKaggle(tmp_path / f"kaggle_ok_{study}", gpu_hours=enough, report=PASSED)
    results = start_gpu_run(Options(root=repo, kaggle=ok_kaggle.command, poll_seconds=0, study=study))
    assert json.loads(results.read_text())["status"] == "passed"
    assert _pushed_settings(ok_kaggle)["study"] == study


def test_cpu_study_rehearsal_skips_quota_and_accelerator(tmp_path):
    repo = _make_git_repo(tmp_path / "repo_cpu")
    kaggle = FakeKaggle(tmp_path / "kaggle_cpu", gpu_hours="0.00h", report=PASSED)

    results = start_gpu_run(
        Options(root=repo, device="cpu", kaggle=kaggle.command, poll_seconds=0, study="all")
    )

    assert json.loads(results.read_text())["status"] == "passed"
    metadata = json.loads((kaggle.directory / "pushed" / "kernel-metadata.json").read_text())
    assert metadata["enable_gpu"] is False
    assert all("--accelerator" not in call for call in kaggle.calls())
    assert _pushed_settings(kaggle)["study"] == "all"


def test_bootstrap_job_command_propagates_study_only_when_set(tmp_path):
    results = tmp_path / "results.json"
    temp = tmp_path / "temp"

    assert bootstrap.job_command({"device": "cuda"}, results, temp) == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "gpu_run.job",
        "--results",
        str(results),
        "--scratch",
        str(temp),
        "--device",
        "cuda",
    ]
    assert bootstrap.job_command({"device": "cpu", "study": "all"}, results, temp) == [
        "run",
        "--no-sync",
        "python",
        "-m",
        "gpu_run.job",
        "--results",
        str(results),
        "--scratch",
        str(temp),
        "--device",
        "cpu",
        "--study",
        "all",
    ]
    assert Path(bootstrap.__file__).read_text().count("\nSETTINGS: dict = {}\n") == 1


@pytest.mark.parametrize("study", [None, "loop"])
def test_bootstrap_main_invokes_job_with_or_without_study(monkeypatch, tmp_path, study):
    inputs = tmp_path / "input"
    results = tmp_path / "working"
    temp = tmp_path / "temp"
    project = tmp_path / "project"
    project.mkdir()

    monkeypatch.setattr(bootstrap, "INPUTS", inputs)
    monkeypatch.setattr(bootstrap, "RESULTS", results)
    monkeypatch.setattr(bootstrap, "TEMP", temp)
    monkeypatch.setattr(bootstrap, "check_free_disk", lambda directory, required_gb: 100.0)
    monkeypatch.setattr(bootstrap, "check_internet", lambda urls: None)
    monkeypatch.setattr(bootstrap, "unpack_working_copy", lambda inp, proj, run_id: project)

    recorded_commands = []

    def fake_run_logged(command, log, **kwargs):
        recorded_commands.append(command)
        if "gpu_run.job" in command:
            report = json.loads((results / "results.json").read_text())
            report["status"] = "passed"
            (results / "results.json").write_text(json.dumps(report))
        return 0

    monkeypatch.setattr(bootstrap, "run_logged", fake_run_logged)

    settings = {"run_id": "r-boot", "device": "cpu"}
    if study is not None:
        settings["study"] = study
    bootstrap.main(settings)

    job_calls = [cmd for cmd in recorded_commands if "gpu_run.job" in cmd]
    assert len(job_calls) == 1
    job_cmd = job_calls[0]
    if study is None:
        assert "--study" not in job_cmd
    else:
        assert job_cmd[-2:] == ["--study", study]


def test_cli_parse_args_study_flag():
    default = cli.parse_args([])
    assert default.cpu is False
    assert default.study is None

    for study in ("loop", "moe", "all"):
        parsed = cli.parse_args(["--study", study])
        assert parsed.cpu is False
        assert parsed.study == study

    rehearsal = cli.parse_args(["--cpu", "--study", "all"])
    assert rehearsal.cpu is True
    assert rehearsal.study == "all"

    with pytest.raises(SystemExit):
        cli.parse_args(["--study", "bad"])


def test_cli_main_passes_study_to_options(monkeypatch, tmp_path):
    captured = {}
    report_path = tmp_path / "results.json"
    report_path.write_text(json.dumps({"stages": [{"name": "summary", "status": "passed", "seconds": 0.1}]}))

    def fake_start(options: Options) -> Path:
        captured["options"] = options
        return report_path

    monkeypatch.setattr(cli, "start_gpu_run", fake_start)
    cli.main(["--cpu", "--study", "moe"])

    options = captured["options"]
    assert options.device == "cpu"
    assert options.timeout_hours == 5.0
    assert options.study == "moe"


def test_study_rehearsal_and_job_stages_and_validation(tmp_path):
    assert job_module.REHEARSAL == job_module.Sizes(
        short_passage=64, long_passage=96, long_context_from=64, context=128, max_new_tokens=4
    )
    assert job_module.STUDY_REHEARSAL == job_module.Sizes(short_passage=6, long_passage=10, long_context_from=5)
    assert job_module.STUDY_REQUIRED_FREE_GB == 32

    with pytest.raises(ValueError, match="study"):
        job_module.Job(tmp_path, "cpu", tmp_path / "r.json", study="bad")

    default_job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json")
    assert default_job.sizes == job_module.REHEARSAL
    assert [name for name, _ in default_job.stages()] == [
        "preflights",
        "download",
        "layer parity",
        "perplexity",
        "context cap",
        "transcript",
    ]

    cpu_study_job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json", study="loop")
    assert cpu_study_job.scratch == tmp_path
    assert cpu_study_job.study == "loop"
    assert cpu_study_job.sizes == job_module.STUDY_REHEARSAL
    assert [name for name, _ in cpu_study_job.stages()] == [
        "preflights",
        "download",
        "baseline & telemetry",
        "ablation sweep",
        "summary",
    ]

    gpu_study_job = job_module.Job(tmp_path, "cuda", tmp_path / "r.json", study="moe")
    assert gpu_study_job.sizes == job_module.Sizes()


def test_study_preflights_requires_32_gb_free(monkeypatch, tmp_path):
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(total=100_000_000_000, used=75_000_000_000, free=25_000_000_000)
    )
    default_job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json")
    default_job.preflights({})

    study_job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json", study="loop")
    with pytest.raises(job_module.StageFailed, match="32 GB"):
        study_job.preflights({})

    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(total=100_000_000_000, used=67_000_000_000, free=33_000_000_000)
    )
    study_job.preflights({})


@pytest.mark.parametrize("study", ["loop", "moe", "all"])
def test_job_main_accepts_study_flag(monkeypatch, tmp_path, study):
    captured = {}

    def fake_run_stages(stages, results):
        captured["stage_names"] = [name for name, _ in stages]
        captured["results"] = results
        return True

    monkeypatch.setattr(job_module, "run_stages", fake_run_stages)
    results = tmp_path / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["gpu_run.job", "--results", str(results), "--scratch", str(tmp_path), "--device", "cpu", "--study", study],
    )

    job_module.main()

    assert captured["results"] == results
    assert captured["stage_names"] == [
        "preflights",
        "download",
        "baseline & telemetry",
        "ablation sweep",
        "summary",
    ]


@pytest.fixture(scope="module")
def study_config():
    return engine_config(num_experts_per_tok=8, prefill_chunk_size=5)


@pytest.fixture(scope="module")
def study_checkpoint(tmp_path_factory):
    shared = SHARED | {"num_experts_per_tok": 8, "moe_intermediate_size": 16}
    config = Inkling2LoopTextConfig(
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        swa_num_attention_heads=HEADS,
        swa_num_key_value_heads=KV_HEADS,
        swa_head_dim=shared["head_dim"],
        layer_types=["hybrid" if i in GLOBAL_LAYERS else "hybrid_sliding" for i in range(shared["num_hidden_layers"])],
        vocab_size=64,
        rel_extent=6,
        n_routed_experts=10,
        loop_gate_rank=4,
        initializer_range=0.2,
        **shared,
    )
    torch.manual_seed(0)
    ref_model = Inkling2LoopForCausalLM(config).eval()
    _randomize_constant_weights(ref_model)
    return save_checkpoint(ref_model, tmp_path_factory.mktemp("study_tiny"))


def _tiny_study_job(study_checkpoint, study_config, directory: Path, study: str = "all") -> job_module.Job:
    job = job_module.Job(directory, "cpu", directory / "results.json", study=study)
    job.engine = study_config, load_model(study_checkpoint, study_config)
    job.chat = Chat()
    return job


def test_study_baseline_and_ablations_end_to_end_and_incremental_writes(
    study_checkpoint, study_config, monkeypatch, tmp_path
):
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps({"run_id": "r-boot", "device": "cpu", "study": "all", "stages": []}))
    job = _tiny_study_job(study_checkpoint, study_config, tmp_path, study="all")

    write_snapshots = []
    real_write_report = job_module.write_report

    def spy_write_report(report: dict, path: Path) -> None:
        study_data = report.get("study")
        if isinstance(study_data, dict):
            write_snapshots.append((len(study_data.get("baseline", {})), len(study_data.get("conditions", {}))))
        real_write_report(report, path)

    monkeypatch.setattr(job_module, "write_report", spy_write_report)

    stages = [stage for stage in job.stages() if stage[0] in ("baseline & telemetry", "ablation sweep")]
    assert job_module.run_stages(stages, results_path), results_path.read_text()

    all_passages = (*ablations_module.TIER_A_PASSAGES, ablations_module.TIER_B_PASSAGE)
    for name in all_passages:
        assert (tmp_path / "baseline_log_probs" / f"{name}.f32").is_file()

    report = json.loads(results_path.read_text())
    study_report = report["study"]
    assert study_report["name"] == "all"
    assert set(study_report["baseline"]) == set(all_passages)
    assert set(study_report["telemetry"]) == set(all_passages)
    for name in ablations_module.TIER_A_PASSAGES:
        assert study_report["baseline"][name]["from_position"] == 0
        assert study_report["baseline"][name]["predicted_tokens"] == 5
    assert study_report["baseline"][ablations_module.TIER_B_PASSAGE]["from_position"] == 5
    assert study_report["baseline"][ablations_module.TIER_B_PASSAGE]["predicted_tokens"] == 4

    expected_specs = ablations_module.conditions_for_study("all")
    assert list(study_report["conditions"]) == [spec.name for spec in expected_specs]
    for spec in expected_specs:
        entry = study_report["conditions"][spec.name]
        assert entry["track"] == spec.track
        assert entry["category"] == spec.category
        assert entry["savings_note"] == spec.savings_note
        assert entry["tier_b"] is spec.tier_b
        assert isinstance(entry["interventions"]["bypass_message_gates"], list)
        expected_passages = list(ablations_module.TIER_A_PASSAGES) + (
            [ablations_module.TIER_B_PASSAGE] if spec.tier_b else []
        )
        assert set(entry["passages"]) == set(expected_passages)
        assert entry["tier_a_aggregate"]["passages"] == list(ablations_module.TIER_A_PASSAGES)

    baseline_counts = [b for b, c in write_snapshots if c == 0]
    condition_counts = [c for _, c in write_snapshots if c > 0]
    for expected_b in range(1, 6):
        assert expected_b in baseline_counts
    for expected_c in range(1, len(expected_specs) + 1):
        assert expected_c in condition_counts


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, RuntimeError])
def test_study_ablations_mid_sweep_interruption_preserves_completed_conditions(
    study_checkpoint, study_config, monkeypatch, tmp_path, exc_type
):
    results_path = tmp_path / "results.json"
    job = _tiny_study_job(study_checkpoint, study_config, tmp_path, study="moe")
    real_eval = ablations_module.evaluate_intervention

    def interrupting_eval(*args, **kwargs):
        interventions = args[4]
        if interventions.loop_top_k == (4, 6, 6):
            raise exc_type("interrupted mid-sweep")
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(ablations_module, "evaluate_intervention", interrupting_eval)
    stages = [stage for stage in job.stages() if stage[0] in ("baseline & telemetry", "ablation sweep")]

    if exc_type is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            job_module.run_stages(stages, results_path)
    else:
        assert not job_module.run_stages(stages, results_path)

    report = json.loads(results_path.read_text())
    conditions = report["study"]["conditions"]
    assert list(conditions) == ["topk_8_4_4", "topk_4_4_8"]
    assert all("tier_a_aggregate" in entry for entry in conditions.values())
    if exc_type is RuntimeError:
        assert report["status"] == "failed"
        assert report["failed_stage"] == "ablation sweep"


def test_study_non_finite_logits_fail_fast(study_checkpoint, study_config, monkeypatch, tmp_path):
    base_dir = tmp_path / "fail_baseline"
    base_dir.mkdir()
    base_job = _tiny_study_job(study_checkpoint, study_config, base_dir, study="moe")
    base_job.engine[1].unembedding = torch.full_like(base_job.engine[1].unembedding, float("inf"))

    assert not job_module.run_stages(
        [stage for stage in base_job.stages() if stage[0] == "baseline & telemetry"],
        base_dir / "results.json",
    )
    base_report = json.loads((base_dir / "results.json").read_text())
    assert base_report["failed_stage"] == "baseline & telemetry"
    assert "NonFiniteLogitsError" in base_report["message"]

    abl_dir = tmp_path / "fail_ablation"
    abl_dir.mkdir()
    abl_job = _tiny_study_job(study_checkpoint, study_config, abl_dir, study="moe")
    real_eval = ablations_module.evaluate_intervention

    def poison_second_condition(*args, **kwargs):
        interventions = args[4]
        if interventions.loop_top_k == (4, 4, 8):
            abl_job.engine[1].unembedding.fill_(float("inf"))
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(ablations_module, "evaluate_intervention", poison_second_condition)
    stages = [stage for stage in abl_job.stages() if stage[0] in ("baseline & telemetry", "ablation sweep")]
    assert not job_module.run_stages(stages, abl_dir / "results.json")

    abl_report = json.loads((abl_dir / "results.json").read_text())
    assert abl_report["failed_stage"] == "ablation sweep"
    assert "NonFiniteLogitsError" in abl_report["message"]
    assert list(abl_report["study"]["conditions"]) == ["topk_8_4_4"]


def test_interrupted_report_replace_preserves_previous_checkpoint(tmp_path, monkeypatch):
    results = tmp_path / "results.json"
    previous = {"conditions": {"first": {"status": "passed"}}}
    job_module.write_report(previous, results)

    def fail_replace(source, target):
        raise OSError("interrupted before replace")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="interrupted"):
        job_module.write_report({"conditions": {}}, results)
    assert json.loads(results.read_text()) == previous


def test_study_summary_markdown_cleanup_and_cli_summary(study_checkpoint, study_config, tmp_path):
    results_path = tmp_path / "results.json"
    results_path.write_text(
        json.dumps({"run_id": "r-summary", "commit": "abc1234", "device": "cpu", "study": "all", "stages": []})
    )
    job = _tiny_study_job(study_checkpoint, study_config, tmp_path, study="all")
    stages = [
        stage for stage in job.stages() if stage[0] in ("baseline & telemetry", "ablation sweep", "summary")
    ]
    assert job_module.run_stages(stages, results_path), results_path.read_text()

    summary_path = tmp_path / "summary.md"
    assert summary_path.is_file()
    assert not (tmp_path / "baseline_log_probs").exists()

    report = json.loads(results_path.read_text())
    md_text = summary_path.read_text(encoding="utf-8")

    # Verify every Markdown table has consistent column counts across header, separator, and data rows.
    lines = md_text.splitlines()
    idx = 0
    while idx < len(lines):
        if lines[idx].startswith("|") and idx + 1 < len(lines) and lines[idx + 1].startswith("|---"):
            header_cols = len(lines[idx].strip("|").split("|"))
            row_idx = idx + 1
            while row_idx < len(lines) and lines[row_idx].startswith("|"):
                assert len(lines[row_idx].strip("|").split("|")) == header_cols, lines[row_idx]
                row_idx += 1
            idx = row_idx
        else:
            idx += 1

    # Extract ranked condition names from the Condition Ranking table.
    ranking_start = lines.index("## Condition Ranking (Tier A & Tier B)")
    table_lines = []
    in_table = False
    for line in lines[ranking_start + 1 :]:
        if line.startswith("|"):
            in_table = True
            table_lines.append(line)
        elif in_table:
            break
    ranked_rows = table_lines[2:]  # skip header and separator
    ranked_names = [row.strip("|").split("|")[1].strip().strip("`") for row in ranked_rows]
    expected_ranked = [
        name
        for name, _ in sorted(
            report["study"]["conditions"].items(),
            key=lambda item: (item[1]["tier_a_aggregate"]["token_weighted"]["mean_kld"], item[0]),
        )
    ]
    assert ranked_names == expected_ranked
    assert "Tier A KLD (95% CI)" not in md_text
    assert "mean KLD [95% CI]" in md_text

    for expected in (
        "loop",
        "moe",
        "kv_sharing",
        "message_gate",
        "block_residual",
        "moe_top_k",
        "route_reuse",
        "-67% loop KV / -50% global KV",
        "-50% loop MoE FLOPs (12/24 slots)",
        "perplexity_short",
        "code",
        "mathematics",
        "non_english",
        "perplexity_long",
        "Jaccard",
        "Recall",
        "Union Size",
        "abs(forget)",
        "abs(gain)",
        "K Cosine",
        "V Cosine",
        "local",
        "global",
        "block_0",
        "Partial",
    ):
        assert expected in md_text, expected
    bypass_row = next(row for row in ranked_rows if "`bypass_gate_attn`" in row)
    assert "| — |" in bypass_row

    cli_text = cli.summary(report)
    for expected in (
        "baseline & telemetry",
        "ablation sweep",
        "summary",
        "study: all",
        "summary.md",
        "perplexity_short",
        "perplexity_long",
        "topk_8_4_4",
        "kv_p1_to_p23_all",
    ):
        assert expected in cli_text, expected


def test_cli_summary_handles_pre_baseline_string_study():
    report = {
        "study": "loop",
        "stages": [{"name": "preflights", "status": "failed", "seconds": 0.2}],
    }
    text = cli.summary(report)
    assert "study: loop" in text
    assert "preflights" in text
