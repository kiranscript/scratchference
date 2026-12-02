"""Unit and tiny-config tests for `--study decode` wiring and `bench.decode` helpers."""

import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from test_gpu_run_command import PASSED, FakeKaggle
from tiny import Chat, engine_config

from gpu_run import __main__ as cli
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


def test_decode_study_cli_quota_and_stage_wiring(monkeypatch, tmp_path):
    parsed = cli.parse_args(["--study", "decode"])
    assert parsed.study == "decode"
    assert Options(root=tmp_path, study="decode").study == "decode"

    repo = _make_git_repo(tmp_path / "repo")
    assert run_settings(Options(root=repo, study="decode"))["study"] == "decode"

    low_kaggle = FakeKaggle(tmp_path / "kaggle_low", gpu_hours="0.49h", report=PASSED)
    with pytest.raises(GPURunError, match="0.5 h"):
        start_gpu_run(Options(root=repo, kaggle=low_kaggle.command, poll_seconds=0, study="decode"))

    ok_kaggle = FakeKaggle(tmp_path / "kaggle_ok", gpu_hours="0.50h", report=PASSED)
    results = start_gpu_run(Options(root=repo, kaggle=ok_kaggle.command, poll_seconds=0, study="decode"))
    assert json.loads(results.read_text())["status"] == "passed"
    assert bootstrap.job_command({"device": "cuda", "study": "decode"}, tmp_path / "r.json", tmp_path / "t")[-2:] == [
        "--study",
        "decode",
    ]

    job = job_module.Job(tmp_path, "cpu", tmp_path / "r.json", study="decode")
    assert [name for name, _ in job.stages()] == ["preflights", "download", "decode"]

    # Decode study does not cache baseline log-probs, so it needs 22 GB free, not 32 GB.
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(total=100_000_000_000, used=75_000_000_000, free=25_000_000_000)
    )
    job.preflights({})

    captured = {}
    monkeypatch.setattr(
        job_module,
        "run_stages",
        lambda stages, res: captured.update(stages=[n for n, _ in stages]) or True,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["gpu_run.job", "--results", str(tmp_path / "r.json"), "--scratch", str(tmp_path), "--device", "cpu", "--study", "decode"],
    )
    job_module.main()
    assert captured["stages"] == ["preflights", "download", "decode"]


def test_summarize_profiler_events_counts_cuda_kernels_syncs_and_d2h():
    from gpu_run.decode import PROFILE_SCOPE, summarize_profiler_events

    cuda = torch.autograd.DeviceType.CUDA
    cpu = torch.autograd.DeviceType.CPU
    def ev(name: str, device_type, busy: float, start: float, end: float):
        return SimpleNamespace(
            name=name, device_type=device_type, device_time_total=busy, time_range=SimpleNamespace(start=start, end=end)
        )

    events = [
        ev(PROFILE_SCOPE, cpu, 400.0, 10.0, 100.0),
        # torch.profiler also emits a CUDA-side correlation event for record_function; it must not double-count.
        ev(PROFILE_SCOPE, cuda, 400.0, 30.0, 130.0),
        ev("aten::mm", cpu, 500.0, 20.0, 40.0),
        ev("ampere_fp16_s1688gemm", cuda, 250.0, 30.0, 80.0),
        # Async CUDA kernel finishing after CPU scope returns is still counted.
        ev("elementwise_kernel", cuda, 150.0, 90.0, 130.0),
        ev("cudaLaunchKernel", cpu, 0.0, 22.0, 24.0),
        ev("cudaGraphLaunch", cpu, 0.0, 25.0, 27.0),
        ev("cudaStreamSynchronize", cpu, 0.0, 50.0, 60.0),
        ev("Memcpy DtoH (Device -> Pinned)", cpu, 0.0, 65.0, 70.0),
        ev("aten::item", cpu, 0.0, 75.0, 80.0),
        # Trailing profiler/harness sync outside the target scope is excluded.
        ev("cudaDeviceSynchronize", cpu, 0.0, 105.0, 140.0),
    ]

    summary = summarize_profiler_events(events)

    assert summary == {
        "gpu_kernels": 2,
        "host_launches": 2,
        "host_syncs": 1,
        "d2h_reads": 2,
        "gpu_busy_ms": pytest.approx(0.4),
    }


def test_decode_stage_records_prompt_speeds_and_step_profile_on_tiny_config(checkpoint, tmp_path):
    results_path = tmp_path / "results.json"
    job = job_module.Job(tmp_path, "cpu", results_path, study="decode")
    config = engine_config(prefill_chunk_size=5)
    job.engine = config, load_model(checkpoint, config)
    job.chat = Chat()

    stages = [stage for stage in job.stages() if stage[0] == "decode"]
    assert job_module.run_stages(stages, results_path), results_path.read_text()

    report = json.loads(results_path.read_text())
    decode = report["decode"]
    assert [p["prompt_tokens"] for p in decode["prompts"]] == [8, 16]
    for prompt_entry in decode["prompts"]:
        assert prompt_entry["new_tokens"] == 4
        assert len(prompt_entry["token_ids"]) == 4
        assert prompt_entry["prefill_tokens_per_second"] > 0
        assert prompt_entry["decode_tokens_per_second"] > 0
        assert prompt_entry["gpu_memory"] is None
    assert decode["decode_tokens_per_second"] > 0
    assert report["tokens_per_second"]["decode"] == decode["decode_tokens_per_second"]

    step = decode["step_profile"]
    assert step["wall_ms"] > 0
    assert step["gpu_busy_ms"] == 0.0
    assert step["gpu_kernels"] == 0
    assert step["host_launches"] == 0
    assert step["host_syncs"] == 0
    assert step["d2h_reads"] == 0

    cli_text = cli.summary(report)
    assert "decode" in cli_text
    assert "kernels" in cli_text and "syncs" in cli_text


def test_decode_stage_fails_on_non_finite_logits(checkpoint, tmp_path):
    results_path = tmp_path / "results.json"
    job = job_module.Job(tmp_path, "cpu", results_path, study="decode")
    config = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, config)
    model.unembedding = torch.full_like(model.unembedding, float("inf"))
    job.engine = config, model
    job.chat = Chat()

    stages = [stage for stage in job.stages() if stage[0] == "decode"]
    assert not job_module.run_stages(stages, results_path)
    report = json.loads(results_path.read_text())
    assert report["failed_stage"] == "decode"
    assert "NonFiniteLogitsError" in report["message"]


def test_bench_decode_parts_and_cli_work_on_cpu(tmp_path, monkeypatch):
    import bench.decode as decode_bench
    from bench.decode import benchmark_dense_layers, benchmark_moe, benchmark_step, benchmark_unembed

    moe_res = benchmark_moe("cpu", torch.float32, hidden=32, intermediate=32, num_experts=8, top_k=2, iters=1)
    assert set(moe_res) >= {"nvfp4", "mxfp8"}
    assert moe_res["nvfp4"]["wall_ms"] > 0
    assert moe_res["mxfp8"]["wall_ms"] > 0

    dense_cfg = engine_config(prefill_chunk_size=4)
    dense_res = benchmark_dense_layers(
        "cpu", torch.float32, config=dense_cfg, local_index=1, global_index=3, cache_tokens=6, rel_extent=6, iters=1
    )
    assert set(dense_res) == {"local", "global"}
    assert dense_res["local"]["wall_ms"] > 0 and dense_res["global"]["wall_ms"] > 0

    seen_unembed_dtypes = []
    orig_unembed = decode_bench.unembed
    monkeypatch.setattr(
        decode_bench,
        "unembed",
        lambda cfg, mdl, x: (seen_unembed_dtypes.append(mdl.unembedding.dtype), orig_unembed(cfg, mdl, x))[1],
    )
    unembed_res = benchmark_unembed("cpu", torch.float32, hidden=32, vocab_size=64, iters=1)
    assert unembed_res["wall_ms"] > 0
    assert seen_unembed_dtypes == [torch.float32] * 2

    step_res = benchmark_step(
        "cpu", torch.float32, prefill_tokens=6, iters=1, gen_steps=2, num_experts=10, hidden=32, intermediate=32
    )
    assert step_res["step"]["wall_ms"] > 0
    assert step_res["generate_decode_ms"] > 0

    help_proc = subprocess.run(
        [sys.executable, "bench/decode.py", "--help"], capture_output=True, text=True, check=True
    )
    assert "--json" in help_proc.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bench_decode_records_cuda_kernels_and_syncs():
    from bench.decode import benchmark_dense_layers, benchmark_moe, benchmark_step, benchmark_unembed

    moe_res = benchmark_moe("cuda", torch.float16, hidden=64, intermediate=32, num_experts=16, top_k=4, iters=2)
    assert moe_res["nvfp4"]["gpu_kernels"] > 0 and moe_res["nvfp4"]["gpu_busy_ms"] > 0
    assert moe_res["mxfp8"]["gpu_kernels"] > 0 and moe_res["mxfp8"]["gpu_busy_ms"] > 0
    assert moe_res["packed_read"]["host_syncs"] == 0

    dense_cfg = engine_config(prefill_chunk_size=4)
    dense_res = benchmark_dense_layers(
        "cuda", torch.float16, config=dense_cfg, local_index=1, global_index=3, cache_tokens=6, rel_extent=6, iters=2
    )
    assert dense_res["local"]["gpu_kernels"] > 0 and dense_res["global"]["gpu_kernels"] > 0

    unembed_res = benchmark_unembed("cuda", torch.float16, hidden=64, vocab_size=128, iters=2)
    assert unembed_res["gpu_kernels"] > 0 and unembed_res["host_syncs"] == 1
    assert unembed_res["gpu_busy_ms"] <= unembed_res["wall_ms"] + 1.0

    step_res = benchmark_step(
        "cuda", torch.float16, prefill_tokens=6, iters=1, gen_steps=2, num_experts=10, hidden=32, intermediate=32
    )
    assert step_res["step"]["gpu_kernels"] > 0
    assert step_res["step"]["host_syncs"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_measure_decode_runs_on_cuda_tiny_config(checkpoint, tmp_path):
    from gpu_run.decode import measure_decode
    from scratchference.loading import Placement

    config = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    measured = measure_decode(config, model, Chat(), "unused", prompt_lengths=(6, 12), max_new_tokens=4)

    assert measured["device"] == "cuda"
    assert [p["prompt_tokens"] for p in measured["prompts"]] == [6, 12]
    assert all(p["gpu_memory"] and p["gpu_memory"][0]["allocated_peak"] > 0 for p in measured["prompts"])
    assert measured["step_profile"]["gpu_kernels"] > 0
    assert measured["step_profile"]["host_syncs"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sampled_decode_step_has_at_most_one_host_sync_on_cuda(checkpoint):
    from gpu_run.decode import profile_call
    from scratchference.cache import Cache
    from scratchference.generation import Sampling, decode_step
    from scratchference.loading import Placement
    from scratchference.model import prefill

    config = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    cache = Cache(config)
    prefill(config, model, torch.tensor([[0, 1, 2, 3]], device="cuda"), cache)
    token_buf = torch.empty((1, 1), dtype=torch.long, device="cuda")
    sampling = Sampling(temperature=1.0, top_k=4, top_p=0.9)
    generator = torch.Generator().manual_seed(0)

    profiled = profile_call(
        lambda: decode_step(config, model, cache, token_buf, 1, sampling, generator),
        "cuda",
        warmup=1,
        iters=3,
    )
    assert profiled["host_syncs"] == 1, profiled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_float_weights_with_device_indices_has_zero_host_syncs():
    from bench.decode import _make_mxfp8, _make_nvfp4
    from gpu_run.decode import profile_call
    from scratchference.experts import Experts, PlainWeight

    idx = torch.tensor([3, 1, 7, 2], device="cuda")
    for w13, w2 in (
        (_make_nvfp4(8, 32, 64, "cuda"), _make_nvfp4(8, 64, 16, "cuda")),
        (_make_mxfp8(8, 32, 64, "cuda"), _make_mxfp8(8, 64, 32, "cuda")),
        (PlainWeight(torch.randn(8, 32, 64, device="cuda")), PlainWeight(torch.randn(8, 64, 16, device="cuda"))),
    ):
        experts = Experts(w13, w2, torch.float16)
        profiled = profile_call(lambda: experts.float_weights(idx), "cuda", warmup=1, iters=2)
        assert profiled["host_syncs"] == 0, profiled


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_forward_layer_has_zero_host_syncs_for_single_token_and_prechecked_positions():
    from bench.decode import _bypass_moe, _random_dense_layer
    from gpu_run.decode import profile_call
    from scratchference import layer as layer_mod
    from scratchference.cache import Cache

    cfg = engine_config()
    with _bypass_moe():
        layer = _random_dense_layer(cfg, 1, False, "cuda", torch.float16, rel_extent=6, taps=4)
        cache = Cache(cfg)
        x = torch.randn(1, 1, cfg.hidden_size, device="cuda")
        blocks = torch.randn(1, 1, 1, cfg.hidden_size, device="cuda")
        pos1 = torch.arange(1, device="cuda")
        pos4 = torch.arange(4, device="cuda")
        x4 = torch.randn(1, 4, cfg.hidden_size, device="cuda")
        blocks4 = torch.randn(1, 4, 1, cfg.hidden_size, device="cuda")

        one_tok = profile_call(
            lambda: layer_mod.forward_layer(cfg, layer, x, blocks, pos1, pass_index=0, cache=cache),
            "cuda",
            warmup=1,
            iters=2,
        )
        assert one_tok["host_syncs"] == 0, one_tok

        prechecked = profile_call(
            lambda: layer_mod.forward_layer(cfg, layer, x4, blocks4, pos4, pass_index=0, check_positions=False),
            "cuda",
            warmup=1,
            iters=2,
        )
        assert prechecked["host_syncs"] == 0, prechecked


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_decode_on_cuda_has_zero_host_syncs():
    import dataclasses
    from bench.decode import _make_mxfp8, _make_nvfp4
    from gpu_run.decode import profile_call
    from scratchference import layer as layer_mod
    from scratchference.config import Config
    from scratchference.experts import Experts

    cfg = dataclasses.replace(Config(), hidden_size=64, num_experts_per_tok=4)
    gate_w = (torch.randn(16, 64, device="cuda") * 0.02).to(torch.float32)
    gate_b = torch.zeros(16, device="cuda", dtype=torch.float32)
    for w13, w2 in (
        (_make_nvfp4(16, 64, 64, "cuda"), _make_nvfp4(16, 64, 32, "cuda")),
        (_make_mxfp8(16, 64, 64, "cuda"), _make_mxfp8(16, 64, 32, "cuda")),
    ):
        layer = SimpleNamespace(
            index=0,
            compute_dtype=torch.float16,
            experts=Experts(w13, w2, torch.float16),
            weights={"mlp.gate.weight": gate_w, "mlp.gate.bias": gate_b},
        )
        for batch in (1, 2):
            x = torch.randn(1, batch, 64, device="cuda")
            profiled = profile_call(lambda x=x, layer=layer: layer_mod.moe(cfg, layer, x), "cuda", warmup=1, iters=2)
            assert profiled["host_syncs"] == 0, (batch, profiled)
            expected = layer_mod.moe(cfg, layer, x, batched=False)
            actual = layer_mod.moe(cfg, layer, x)
            assert (actual - expected).abs().max().item() < 1e-3
