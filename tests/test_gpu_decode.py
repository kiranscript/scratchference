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
        ev("cuLaunchKernelEx", cpu, 0.0, 24.0, 25.0),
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
        "host_launches": 3,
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_decode_matches_eager_for_64_greedy_steps_on_tiny_config(checkpoint):
    import dataclasses
    from tiny import prompt

    from scratchference.generation import Sampling, generate
    from scratchference.loading import Placement

    config = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=256), eos_token_id=-1)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    prompt_ids = prompt()[0].tolist()
    greedy = Sampling(temperature=0)

    eager = generate(config, model, prompt_ids, max_new_tokens=65, sampling=greedy, use_cuda_graph=False)
    graph = generate(config, model, prompt_ids, max_new_tokens=65, sampling=greedy, use_cuda_graph=True)

    assert len(eager.token_ids) == 65
    assert graph.token_ids == eager.token_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_sampled_non_finite_and_eager_fallback_on_cuda(checkpoint):
    import dataclasses
    from tiny import prompt

    from scratchference.cache import Cache
    from scratchference.generation import Sampling, decode_step, generate
    from scratchference.interventions import Interventions
    from scratchference.loading import Placement
    from scratchference.model import NonFiniteLogitsError, prefill

    config = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=128), eos_token_id=-1)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    prompt_ids = prompt()[0].tolist()
    sampled = Sampling(temperature=1.0, top_k=4, top_p=0.9)

    eager = generate(
        config, model, prompt_ids, max_new_tokens=16, sampling=sampled,
        generator=torch.Generator().manual_seed(7), use_cuda_graph=False,
    )
    graph = generate(
        config, model, prompt_ids, max_new_tokens=16, sampling=sampled,
        generator=torch.Generator().manual_seed(7), use_cuda_graph=True,
    )
    assert graph.token_ids == eager.token_ids

    # Interventions and probes fall back to eager without attaching a CUDA graph.
    probe_events = []

    class RecordingProbe:
        def on_attention_residual(self, layer_index, pass_index, name, weights):
            probe_events.append((layer_index, pass_index, name))

        def on_message_gate(self, layer_index, pass_index, channel, x, message, forget, gain):
            pass

        def on_kv(self, layer_index, pass_index, k, v):
            pass

        def on_moe_routing(self, layer_index, pass_index, chosen, weights, num_experts):
            pass

    cache = Cache(config)
    prefill(config, model, torch.tensor([prompt_ids], device="cuda"), cache)
    token_buf = torch.empty((1, 1), dtype=torch.long, device="cuda")
    decode_step(
        config, model, cache, token_buf, prompt_ids[-1], Sampling(temperature=0),
        interventions=Interventions(loop_top_k=(1, 1, 1)), probe=RecordingProbe(), use_cuda_graph=True,
    )
    assert len(probe_events) > 0
    assert not hasattr(cache, "_decode_graph")

    # NonFiniteLogitsError still triggers under CUDA graph decode (including on replay of an already-captured graph).
    bad_model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    bad_cache = Cache(config)
    prefill(config, bad_model, torch.tensor([prompt_ids], device="cuda"), bad_cache)
    decode_step(config, bad_model, bad_cache, token_buf, prompt_ids[-1], Sampling(temperature=0), use_cuda_graph=True)
    bad_model.unembedding[3] = float("inf")
    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        decode_step(config, bad_model, bad_cache, token_buf, prompt_ids[-1], Sampling(temperature=0), use_cuda_graph=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_decode_has_one_graph_launch_and_handles_simulated_split(checkpoint):
    import dataclasses
    from tiny import prompt

    from gpu_run.decode import profile_model_decode_step
    from scratchference.cache import Cache
    from scratchference.cuda_graph import CudaGraphDecoder
    from scratchference.generation import Sampling, generate, sample
    from scratchference.loading import Placement
    from scratchference.model import prefill

    config = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=256), eos_token_id=-1)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    prompt_ids = prompt()[0].tolist()

    step_profile = profile_model_decode_step(config, model, prompt_ids, "cuda", iters=3)
    assert step_profile["host_syncs"] == 1
    assert step_profile["host_launches"] <= 5, step_profile

    # Simulate the two-GPU split inside the loop (split=4 on the 8-layer tiny config -> 6 segments on one GPU).
    eager = generate(config, model, prompt_ids, max_new_tokens=65, sampling=Sampling(temperature=0), use_cuda_graph=False)
    cache = Cache(config)
    first_logits = prefill(config, model, torch.tensor([prompt_ids], device="cuda"), cache)
    tokens = [sample(first_logits[0, -1], Sampling(temperature=0))]
    decoder = CudaGraphDecoder(config, model, split_layer=4)
    assert len(decoder._segments) == 6
    while len(tokens) < 65:
        logits, finite, greedy_pair = decoder.step(cache, tokens[-1])
        tok, is_finite = greedy_pair.tolist()
        assert is_finite
        tokens.append(tok)
    assert tokens == eager.token_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_reuses_captures_across_generates_and_matches_eager(checkpoint, monkeypatch):
    import dataclasses
    from tiny import prompt

    from scratchference.cuda_graph import CudaGraphDecoder
    from scratchference.generation import Sampling, generate
    from scratchference.loading import Placement

    config = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=128), eos_token_id=-1)
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=torch.float16))
    prompt_a = prompt()[0].tolist()
    prompt_b = list(reversed(prompt_a))
    greedy = Sampling(temperature=0)

    captures = []
    orig_capture = CudaGraphDecoder._capture_bucket

    def counting_capture(self, cache, bucket_len, pos_val, token_id):
        captures.append(bucket_len)
        return orig_capture(self, cache, bucket_len, pos_val, token_id)

    monkeypatch.setattr(CudaGraphDecoder, "_capture_bucket", counting_capture)

    eager_a = generate(config, model, prompt_a, max_new_tokens=16, sampling=greedy, use_cuda_graph=False)
    eager_b = generate(config, model, prompt_b, max_new_tokens=16, sampling=greedy, use_cuda_graph=False)
    assert eager_a.token_ids != eager_b.token_ids

    graph_a = generate(config, model, prompt_a, max_new_tokens=16, sampling=greedy, use_cuda_graph=True)
    assert graph_a.token_ids == eager_a.token_ids
    assert len(captures) == 1
    first_captures = len(captures)

    # Second generate() on a different prompt reuses the captured bucket without re-capturing.
    graph_b = generate(config, model, prompt_b, max_new_tokens=16, sampling=greedy, use_cuda_graph=True)
    assert len(captures) == first_captures
    assert graph_b.token_ids == eager_b.token_ids

    # Returning to prompt_a (still different cache contents from prompt_b) also reuses and matches eager.
    graph_a2 = generate(config, model, prompt_a, max_new_tokens=16, sampling=greedy, use_cuda_graph=True)
    assert len(captures) == first_captures
    assert graph_a2.token_ids == eager_a.token_ids

    # Switching from graph decode back to eager forward_model on the same Cache flushes graph state cleanly.
    from scratchference.cache import Cache
    from scratchference.generation import decode_step, sample
    from scratchference.model import forward_model, prefill

    eager_cache = Cache(config)
    mixed_cache = Cache(config)
    prompt_t = torch.tensor([prompt_a], device="cuda")
    tok_e = sample(prefill(config, model, prompt_t, eager_cache)[0, -1], greedy)
    tok_m = sample(prefill(config, model, prompt_t, mixed_cache)[0, -1], greedy)
    token_buf = torch.empty((1, 1), dtype=torch.long, device="cuda")
    for _ in range(3):
        tok_e = decode_step(config, model, eager_cache, token_buf, tok_e, greedy, use_cuda_graph=False)
        tok_m = decode_step(config, model, mixed_cache, token_buf, tok_m, greedy, use_cuda_graph=True)
        assert tok_m == tok_e
    eager_next = forward_model(config, model, torch.tensor([[tok_e]], device="cuda"), eager_cache)
    mixed_next = forward_model(config, model, torch.tensor([[tok_m]], device="cuda"), mixed_cache)
    assert torch.equal(mixed_next.argmax(dim=-1), eager_next.argmax(dim=-1))

    # measure_scratchference_headline warms every needed bucket before timing, so timed prompts trigger zero captures.
    from gpu_run.headline import measure_scratchference_headline

    captures.clear()
    headline_cfg = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=256), eos_token_id=-1)
    headline_model = load_model(checkpoint, headline_cfg, Placement("cuda", "cuda", compute_dtype=torch.float16))
    p50 = (prompt_a * 5)[:50]
    p70 = (prompt_b * 6)[:70]
    timed_captures = []
    orig_gen = __import__("gpu_run.headline", fromlist=["generate"]).generate

    def spy_gen(*args, **kwargs):
        before = len(captures)
        res = orig_gen(*args, **kwargs)
        timed_captures.append(len(captures) - before)
        return res

    with monkeypatch.context() as m:
        m.setattr("gpu_run.headline.generate", spy_gen)
        hl = measure_scratchference_headline(headline_cfg, headline_model, {50: p50, 70: p70}, max_new_tokens=20)
    assert [p["prompt_tokens"] for p in hl["prompts"]] == [50, 70]
    assert timed_captures[0] >= 1  # untimed warmup generate captured bucket 64
    assert timed_captures[1:] == [0, 0]  # both timed generate()s hit zero captures (64 and 128 already warmed)


def test_build_segments_handles_empty_prelude_when_loop_starts_at_zero():
    from scratchference.cuda_graph import _build_segments

    cfg = engine_config()
    object.__setattr__(cfg, "loop_layer_index_start", 0)
    fake_layers = [SimpleNamespace(index=i, device=torch.device("cpu")) for i in range(cfg.num_hidden_layers)]
    fake_model = SimpleNamespace(
        embedding=torch.empty(0),
        output_query=torch.empty(0),
        layers=fake_layers,
    )

    unsplit = _build_segments(cfg, fake_model, split_layer=None)
    assert len(unsplit) == 1
    assert "after_prelude" not in unsplit[0].reads

    split_in_loop = _build_segments(cfg, fake_model, split_layer=2)
    assert "after_prelude" in split_in_loop[0].live_outs
    pass1_first_seg = next(
        seg for seg in split_in_loop if any(op[0] == "layer" and op[2] == 1 and op[3] for op in seg.ops)
    )
    assert pass1_first_seg.sources["after_prelude"] == 0

    split_at_zero = _build_segments(cfg, fake_model, split_layer=0)
    assert "after_prelude" in split_at_zero[0].live_outs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_graph_decode_matches_eager_with_empty_prelude_on_cuda(checkpoint):
    import dataclasses
    from tiny import prompt

    from scratchference.cache import Cache
    from scratchference.cuda_graph import CudaGraphDecoder
    from scratchference.generation import Sampling, sample
    from scratchference.model import forward_model, prefill
    from scratchference.loading import Placement

    cfg = dataclasses.replace(engine_config(prefill_chunk_size=5, max_context_length=64), eos_token_id=-1)
    model = load_model(checkpoint, cfg, Placement("cuda", "cuda", compute_dtype=torch.float16))
    # Give layers 0..1 loop message weights so loop_layer_index_start=0 can execute end-to-end.
    for idx in range(cfg.loop_layer_index_start):
        donor = model.layers[cfg.loop_layer_index_start + idx]
        model.layers[idx].message_queries = donor.message_queries
        for name, weight in donor.weights.items():
            if name.startswith("controllers."):
                model.layers[idx].weights[name] = weight
    object.__setattr__(cfg, "loop_layer_index_start", 0)

    prompt_t = prompt().to("cuda")
    greedy = Sampling(temperature=0)

    eager_cache = Cache(cfg)
    tok_e = sample(prefill(cfg, model, prompt_t, eager_cache)[0, -1], greedy)
    eager_tokens = [tok_e]
    for _ in range(4):
        tok_e = sample(
            forward_model(cfg, model, torch.tensor([[tok_e]], device="cuda"), eager_cache)[0, -1],
            greedy,
        )
        eager_tokens.append(tok_e)

    graph_cache = Cache(cfg)
    tok_g = sample(prefill(cfg, model, prompt_t, graph_cache)[0, -1], greedy)
    graph_tokens = [tok_g]
    decoder = CudaGraphDecoder(cfg, model, split_layer=2)
    for _ in range(4):
        _, _, greedy_pair = decoder.step(graph_cache, tok_g)
        tok_g = int(greedy_pair[0].item())
        graph_tokens.append(tok_g)

    assert graph_tokens == eager_tokens



