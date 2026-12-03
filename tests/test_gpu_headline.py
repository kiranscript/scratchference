"""Tests for Ticket #39 `--study headline`: scratchference vs llama.cpp on the same token ids."""

import json

import pytest


def test_llamacpp_argument_builders_and_output_parsers():
    from gpu_run.headline import (
        llama_bench_args,
        llama_completion_payload,
        llama_server_args,
        parse_llama_bench_output,
        parse_llama_completion_response,
        parse_nvidia_smi_csv,
    )

    # llama-bench requires `-ts 1/3` on 2xT4 (comma separates sweep points in llama-bench.cpp).
    gpu_bench = llama_bench_args(
        "/opt/llama/llama-bench",
        "/tmp/Inkling-2-Mini-NVFP4.gguf",
        prompt_len=128,
        gen_len=32,
        reps=3,
        on_gpu=True,
    )
    assert gpu_bench == [
        "/opt/llama/llama-bench",
        "-m",
        "/tmp/Inkling-2-Mini-NVFP4.gguf",
        "-p",
        "128",
        "-n",
        "32",
        "-r",
        "3",
        "-ngl",
        "99",
        "-sm",
        "layer",
        "-ts",
        "1/3",
        "-o",
        "json",
    ]

    cpu_bench = llama_bench_args(
        "/opt/llama/llama-bench",
        "/tmp/Inkling-2-Mini-NVFP4.gguf",
        prompt_len=16,
        gen_len=4,
        reps=1,
        on_gpu=False,
    )
    assert "-ngl" in cpu_bench and cpu_bench[cpu_bench.index("-ngl") + 1] == "0"
    assert "-ts" not in cpu_bench and "-sm" not in cpu_bench

    # llama-server uses `-ngl 99 -sm layer -ts 1,3` on 2xT4.
    gpu_srv = llama_server_args(
        "/opt/llama/llama-server",
        "/tmp/Inkling-2-Mini-IQ4_NL.gguf",
        ctx_size=4096,
        port=18089,
        on_gpu=True,
    )
    assert gpu_srv == [
        "/opt/llama/llama-server",
        "-m",
        "/tmp/Inkling-2-Mini-IQ4_NL.gguf",
        "-c",
        "4096",
        "-np",
        "1",
        "-ngl",
        "99",
        "-sm",
        "layer",
        "-ts",
        "1,3",
        "--host",
        "127.0.0.1",
        "--port",
        "18089",
    ]

    cpu_srv = llama_server_args(
        "/opt/llama/llama-server",
        "/tmp/Inkling-2-Mini-IQ4_NL.gguf",
        ctx_size=256,
        port=18090,
        on_gpu=False,
    )
    assert cpu_srv[cpu_srv.index("-ngl") + 1] == "0"
    assert "-ts" not in cpu_srv and "-sm" not in cpu_srv

    # /completion payload passes raw token ids directly with no BOS and greedy deterministic settings.
    payload = llama_completion_payload([200002, 200004, 15], max_new_tokens=128)
    assert payload == {
        "prompt": [200002, 200004, 15],
        "n_predict": 128,
        "temperature": 0.0,
        "top_k": 1,
        "ignore_eos": True,
        "cache_prompt": False,
        "return_tokens": True,
    }

    # Parse llama-bench JSON output matching ggml-org/llama.cpp b12887 schema.
    bench_json = json.dumps(
        [
            {
                "model_filename": "/tmp/Inkling-2-Mini-NVFP4.gguf",
                "n_prompt": 128,
                "n_gen": 0,
                "avg_ns": 722347630,
                "stddev_ns": 1200000,
                "avg_ts": 177.2,
                "stddev_ts": 0.3,
                "samples_ts": [176.9, 177.2, 177.5],
            },
            {
                "model_filename": "/tmp/Inkling-2-Mini-NVFP4.gguf",
                "n_prompt": 0,
                "n_gen": 32,
                "avg_ns": 1415929203,
                "stddev_ns": 2500000,
                "avg_ts": 22.6,
                "stddev_ts": 0.04,
                "samples_ts": [22.56, 22.6, 22.64],
            },
        ]
    )
    parsed_bench = parse_llama_bench_output(bench_json)
    assert parsed_bench["pp"]["n_tokens"] == 128
    assert parsed_bench["pp"]["tokens_per_second"] == pytest.approx(177.2)
    assert parsed_bench["pp"]["stddev_ts"] == pytest.approx(0.3)
    assert parsed_bench["tg"]["n_tokens"] == 32
    assert parsed_bench["tg"]["tokens_per_second"] == pytest.approx(22.6)
    assert parsed_bench["tg"]["samples_ts"] == [22.56, 22.6, 22.64]

    # Parse /completion JSON response and reject unexpected BOS injection or wrong token counts.
    completion_resp = {
        "tokens_evaluated": 64,
        "tokens_predicted": 128,
        "tokens": list(range(100, 228)),
        "stop_type": "limit",
        "timings": {
            "cache_n": 0,
            "prompt_n": 64,
            "prompt_ms": 320.0,
            "prompt_per_second": 200.0,
            "predicted_n": 128,
            "predicted_ms": 5080.0,
            "predicted_per_second": 25.0,
        },
    }
    parsed_comp = parse_llama_completion_response(completion_resp, expected_prompt_tokens=64, expected_new_tokens=128)
    assert parsed_comp["prompt_tokens"] == 64
    assert parsed_comp["new_tokens"] == 128
    assert parsed_comp["prefill_seconds"] == pytest.approx(0.32)
    assert parsed_comp["decode_seconds"] == pytest.approx(5.08)
    assert parsed_comp["prefill_tokens_per_second"] == pytest.approx(200.0)
    assert parsed_comp["decode_tokens_per_second"] == pytest.approx(25.0)
    assert parsed_comp["token_ids"] == list(range(100, 228))

    # Reject extra BOS token (e.g. tokens_evaluated == 65 instead of 64).
    bos_resp = {**completion_resp, "tokens_evaluated": 65}
    with pytest.raises(ValueError, match="tokens_evaluated"):
        parse_llama_completion_response(bos_resp, expected_prompt_tokens=64, expected_new_tokens=128)

    # Parse nvidia-smi CSV output.
    vram = parse_nvidia_smi_csv("0, 8217\n1, 10065\n")
    assert vram == {0: 8217, 1: 10065}


def test_code_size_summary_and_html_rendering_from_sample_report(tmp_path):
    from pathlib import Path

    from gpu_run.headline import build_headline_data, measure_code_size, render_headline_html

    # Code size matches `wc -l src/scratchference/*.py` exactly.
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src" / "scratchference"
    expected_files = {p.name: p.read_bytes().count(b"\n") for p in sorted(src_dir.glob("*.py"))}
    code_size = measure_code_size(src_dir)
    assert code_size["total_lines"] == sum(expected_files.values())
    assert code_size["files"] == expected_files
    assert code_size["total_lines"] > 0

    engines = {
        "scratchference_fp16": {
            "label": "scratchference (FP16)",
            "prompts": [
                {
                    "prompt_tokens": 64,
                    "new_tokens": 128,
                    "prefill_seconds": 0.25,
                    "decode_seconds": 5.0,
                    "prefill_tokens_per_second": 256.0,
                    "decode_tokens_per_second": 25.4,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 9100, "vram_gib": 8.887, "allocated_peak_gib": 8.6, "reserved_peak_gib": 9.0},
                        {"gpu": 1, "vram_mib": 9800, "vram_gib": 9.57, "allocated_peak_gib": 9.2, "reserved_peak_gib": 9.7},
                    ],
                    "token_ids": [10, 20, 30, 40],
                },
                {
                    "prompt_tokens": 2048,
                    "new_tokens": 128,
                    "prefill_seconds": 4.0,
                    "decode_seconds": 6.0,
                    "prefill_tokens_per_second": 512.0,
                    "decode_tokens_per_second": 127 / 6.0,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 9400, "vram_gib": 9.18, "allocated_peak_gib": 8.9, "reserved_peak_gib": 9.5},
                        {"gpu": 1, "vram_mib": 10200, "vram_gib": 9.961, "allocated_peak_gib": 9.6, "reserved_peak_gib": 10.2},
                    ],
                    "token_ids": [10, 20, 30, 40],
                },
            ],
        },
        "llamacpp_nvfp4": {
            "label": "llama.cpp (NVFP4)",
            "prompts": [
                {
                    "prompt_tokens": 64,
                    "new_tokens": 128,
                    "prefill_seconds": 0.32,
                    "decode_seconds": 5.5,
                    "prefill_tokens_per_second": 200.0,
                    "decode_tokens_per_second": 127 / 5.5,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 8217, "vram_gib": 8.024},
                        {"gpu": 1, "vram_mib": 10065, "vram_gib": 9.829},
                    ],
                    "token_ids": [10, 20, 31, 40],
                },
                {
                    "prompt_tokens": 2048,
                    "new_tokens": 128,
                    "prefill_seconds": 10.0,
                    "decode_seconds": 6.2,
                    "prefill_tokens_per_second": 204.8,
                    "decode_tokens_per_second": 127 / 6.2,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 8300, "vram_gib": 8.105},
                        {"gpu": 1, "vram_mib": 10300, "vram_gib": 10.059},
                    ],
                    "token_ids": [10, 20, 30, 41],
                },
            ],
            "bench": {
                "pp": {"n_tokens": 128, "tokens_per_second": 177.2, "stddev_ts": 0.5, "samples_ts": [177.2]},
                "tg": {"n_tokens": 32, "tokens_per_second": 22.6, "stddev_ts": 0.1, "samples_ts": [22.6]},
                "gpu_memory": [
                    {"gpu": 0, "vram_mib": 8217, "vram_gib": 8.024},
                    {"gpu": 1, "vram_mib": 10065, "vram_gib": 9.829},
                ],
            },
        },
        "llamacpp_iq4_nl": {
            "label": "llama.cpp (IQ4_NL)",
            "prompts": [
                {
                    "prompt_tokens": 64,
                    "new_tokens": 128,
                    "prefill_seconds": 0.22,
                    "decode_seconds": 5.4,
                    "prefill_tokens_per_second": 64 / 0.22,
                    "decode_tokens_per_second": 127 / 5.4,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 8217, "vram_gib": 8.024},
                        {"gpu": 1, "vram_mib": 10065, "vram_gib": 9.829},
                    ],
                    "token_ids": [10, 21, 30, 40],
                },
                {
                    "prompt_tokens": 2048,
                    "new_tokens": 128,
                    "prefill_seconds": 7.5,
                    "decode_seconds": 6.1,
                    "prefill_tokens_per_second": 2048 / 7.5,
                    "decode_tokens_per_second": 127 / 6.1,
                    "gpu_memory": [
                        {"gpu": 0, "vram_mib": 8300, "vram_gib": 8.105},
                        {"gpu": 1, "vram_mib": 10300, "vram_gib": 10.059},
                    ],
                    "token_ids": [10, 20, 30, 40],
                },
            ],
            "bench": {
                "pp": {"n_tokens": 128, "tokens_per_second": 273.5, "stddev_ts": 0.7, "samples_ts": [273.5]},
                "tg": {"n_tokens": 32, "tokens_per_second": 22.9, "stddev_ts": 0.1, "samples_ts": [22.9]},
                "gpu_memory": [
                    {"gpu": 0, "vram_mib": 8217, "vram_gib": 8.024},
                    {"gpu": 1, "vram_mib": 10065, "vram_gib": 9.829},
                ],
            },
        },
    }

    headline = build_headline_data(
        engines=engines,
        prompt_ids_by_length={64: list(range(64)), 2048: list(range(2048))},
        code_size=code_size,
        sample_pending=False,
    )
    # Pooled scratchference decode = (127 + 127) / (5.0 + 6.0) = 23.0909...
    # Pooled NVFP4 decode = (127 + 127) / (5.5 + 6.2) = 21.7094...
    # llama-bench tg32 = 22.6 -> both goals met!
    assert headline["summary"]["scratchference_decode_tps"] == pytest.approx(254 / 11.0)
    assert headline["summary"]["llamacpp_nvfp4_decode_tps"] == pytest.approx(254 / 11.7)
    assert headline["summary"]["goal_met_vs_nvfp4_prompt"] is True
    assert headline["summary"]["goal_met_vs_nvfp4_bench"] is True
    assert headline["summary"]["goal_met"] is True
    assert headline["summary"]["best_single_prompt"]["prompt_tokens"] == 64
    assert headline["summary"]["best_single_prompt"]["scratchference_decode_tps"] == pytest.approx(25.4)
    assert headline["summary"]["code_size_lines"] == code_size["total_lines"]

    report = {
        "run_id": "20261202-150000-abcd",
        "commit": "ff3dfa4",
        "device": "cuda",
        "environment": {
            "python": "3.12.3",
            "torch": "2.14.1+cu126",
            "cuda": "12.6",
            "triton": "3.8.0",
            "gpus": ["Tesla T4", "Tesla T4"],
        },
        "checkpoint": {
            "repo": "thinkingmachines/Inkling-2-Mini",
            "revision": "c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
            "file": "model-00001-of-00001.safetensors",
        },
        "headline": headline,
    }
    html_out = render_headline_html(report)
    assert "<html" in html_out
    assert "<svg" in html_out
    assert "</table>" in html_out
    assert "GOAL MET" in html_out
    assert "64" in html_out and "2,048" in html_out
    assert f"{code_size['total_lines']:,}" in html_out
    assert "b12887" in html_out and "0bdc580" in html_out
    assert "20261202-150000-abcd" in html_out
    assert "SAMPLE / PENDING" not in html_out

    # Sample/pending variant prominently labels itself so layout previews aren't mistaken for real runs.
    pending_headline = build_headline_data(
        engines=engines,
        prompt_ids_by_length={64: list(range(64)), 2048: list(range(2048))},
        code_size=code_size,
        sample_pending=True,
    )
    pending_html = render_headline_html({**report, "headline": pending_headline})
    assert "SAMPLE / PENDING" in pending_html


def test_headline_runners_with_tiny_config_and_fake_llamacpp(checkpoint, tmp_path):
    from tiny import Chat, engine_config

    from gpu_run.headline import (
        GpuMemoryMonitor,
        build_headline_data,
        build_prompt_ids,
        measure_code_size,
        measure_scratchference_headline,
        run_llamacpp_headline,
    )
    from scratchference.loading import load_model

    # 1. Identical prompt token ids built once and reused across engines.
    chat = Chat()
    prompts = build_prompt_ids(chat, "unused text", (8, 16))
    assert list(prompts) == [8, 16]
    assert len(prompts[8]) == 8 and len(prompts[16]) == 16
    assert prompts[16][:8] == prompts[8]

    # 2. GpuMemoryMonitor tracks per-GPU peaks across reset_peaks() windows.
    current = {0: 100, 1: 200}
    with GpuMemoryMonitor(enabled=True, sample_fn=lambda: dict(current), interval_s=60.0) as mon:
        current.update({0: 450, 1: 300})
        mon.sample_once()
        first_peak = mon.peak_list()
        current.update({0: 250, 1: 500})
        mon.reset_peaks()
        second_peak = mon.peak_list()
    assert first_peak == [
        {"gpu": 0, "vram_mib": 450, "vram_gib": round(450 / 1024, 3)},
        {"gpu": 1, "vram_mib": 300, "vram_gib": round(300 / 1024, 3)},
    ]
    assert second_peak == [
        {"gpu": 0, "vram_mib": 250, "vram_gib": round(250 / 1024, 3)},
        {"gpu": 1, "vram_mib": 500, "vram_gib": round(500 / 1024, 3)},
    ]

    # 3. Scratchference headline measurement on tiny config (CPU FP32).
    cfg = engine_config(prefill_chunk_size=5)
    model = load_model(checkpoint, cfg)
    sf_result = measure_scratchference_headline(cfg, model, prompts, max_new_tokens=4)
    assert [p["prompt_tokens"] for p in sf_result["prompts"]] == [8, 16]
    assert all(p["new_tokens"] == 4 and len(p["token_ids"]) == 4 for p in sf_result["prompts"])
    assert sf_result["decode_tokens_per_second"] > 0

    # 4. Fake llama.cpp runner receives the exact same token ids and returns bench + completion results.
    seen_calls: list[tuple] = []

    class FakeLlamacppRunner:
        def run_bench(self, model_path, *, prompt_len, gen_len, reps, on_gpu):
            seen_calls.append(("bench", model_path.name, prompt_len, gen_len, reps, on_gpu))
            base = 20.0 if "NVFP4" in model_path.name else 22.0
            return (
                {
                    "pp": {"n_tokens": prompt_len, "tokens_per_second": base * 5, "stddev_ts": 0.0, "samples_ts": [base * 5]},
                    "tg": {"n_tokens": gen_len, "tokens_per_second": base, "stddev_ts": 0.0, "samples_ts": [base]},
                },
                None,
            )

        def run_completions(self, model_path, prompts_by_length, *, max_new_tokens, ctx_size, on_gpu):
            seen_calls.append(("comp", model_path.name, dict(prompts_by_length), max_new_tokens, ctx_size, on_gpu))
            out = []
            for p_len, ids in prompts_by_length.items():
                assert ids == prompts[p_len]
                out.append(
                    {
                        "prompt_tokens": len(ids),
                        "new_tokens": max_new_tokens,
                        "prefill_seconds": 0.05,
                        "decode_seconds": 0.25,
                        "prefill_tokens_per_second": len(ids) / 0.05,
                        "decode_tokens_per_second": (max_new_tokens - 1) / 0.25,
                        "gpu_memory": None,
                        "token_ids": sf_result["prompts"][0]["token_ids"],
                    }
                )
            return out

    fake_ggufs = {}
    for _, fname in (("llamacpp_nvfp4", "Inkling-2-Mini-NVFP4.gguf"), ("llamacpp_iq4_nl", "Inkling-2-Mini-IQ4_NL.gguf")):
        p = tmp_path / fname
        p.write_bytes(b"GGUF")
        fake_ggufs[fname] = p

    snapshots = []
    lcpp_results = run_llamacpp_headline(
        prompts,
        max_new_tokens=4,
        on_gpu=False,
        bench_prompt_len=16,
        bench_gen_len=4,
        bench_reps=1,
        runner=FakeLlamacppRunner(),
        gguf_resolver=lambda fname: fake_ggufs[fname],
        record=lambda partial: snapshots.append(sorted(partial)),
    )
    assert set(lcpp_results) == {"llamacpp_nvfp4", "llamacpp_iq4_nl"}
    assert snapshots == [["llamacpp_nvfp4"], ["llamacpp_iq4_nl", "llamacpp_nvfp4"]]
    assert ("bench", "Inkling-2-Mini-NVFP4.gguf", 16, 4, 1, False) in seen_calls
    assert ("comp", "Inkling-2-Mini-IQ4_NL.gguf", prompts, 4, 256, False) in seen_calls

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "a.py").write_text("x = 1\ny = 2\n")
    headline = build_headline_data(
        engines={"scratchference_fp16": sf_result, **lcpp_results},
        prompt_ids_by_length=prompts,
        code_size=measure_code_size(src_dir),
    )
    assert headline["summary"]["code_size_lines"] == 2
    assert headline["summary"]["goal_met"] is not None


def test_headline_cli_quota_job_stages_and_cpu_rehearsal(checkpoint, monkeypatch, tmp_path):
    import shutil
    import subprocess
    import sys
    from types import SimpleNamespace

    from test_gpu_run_command import FakeKaggle
    from tiny import Chat, engine_config

    from gpu_run import __main__ as cli
    from gpu_run import bootstrap
    from gpu_run import job as job_module
    from gpu_run.headline import SubprocessLlamacppRunner, build_headline_data, measure_code_size
    from gpu_run.local import GPURunError, Options, run_settings, start_gpu_run
    from scratchference.loading import load_model

    # CLI + Options + bootstrap wiring.
    parsed = cli.parse_args(["--cpu", "--study", "headline"])
    assert parsed.cpu is True and parsed.study == "headline"
    assert Options(root=tmp_path, study="headline").study == "headline"

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tracked.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
        capture_output=True,
    )
    assert run_settings(Options(root=repo, study="headline"))["study"] == "headline"
    assert bootstrap.job_command({"device": "cuda", "study": "headline"}, tmp_path / "r.json", tmp_path / "t")[-2:] == [
        "--study",
        "headline",
    ]

    # Quota gate (0.5 h minimum) & GPU run writing docs/headline/report.json and docs/headline/index.html.
    low_kaggle = FakeKaggle(tmp_path / "kaggle_low", gpu_hours="0.49h", report={"status": "passed", "stages": []})
    with pytest.raises(GPURunError, match="0.5 h"):
        start_gpu_run(Options(root=repo, kaggle=low_kaggle.command, poll_seconds=0, study="headline"))

    sample_hl = build_headline_data(
        engines={
            "scratchference_fp16": {
                "label": "scratchference (FP16)",
                "prompts": [
                    {
                        "prompt_tokens": 8,
                        "new_tokens": 4,
                        "prefill_seconds": 0.1,
                        "decode_seconds": 0.1,
                        "prefill_tokens_per_second": 80.0,
                        "decode_tokens_per_second": 30.0,
                        "gpu_memory": None,
                        "token_ids": [1, 2, 3, 4],
                    }
                ],
            },
            "llamacpp_nvfp4": {
                "label": "llama.cpp (NVFP4)",
                "prompts": [
                    {
                        "prompt_tokens": 8,
                        "new_tokens": 4,
                        "prefill_seconds": 0.1,
                        "decode_seconds": 0.15,
                        "prefill_tokens_per_second": 80.0,
                        "decode_tokens_per_second": 20.0,
                        "gpu_memory": None,
                        "token_ids": [1, 2, 3, 4],
                    }
                ],
                "bench": {
                    "pp": {"n_tokens": 128, "tokens_per_second": 180.0, "stddev_ts": 0.0, "samples_ts": [180.0]},
                    "tg": {"n_tokens": 32, "tokens_per_second": 22.5, "stddev_ts": 0.0, "samples_ts": [22.5]},
                },
            },
        },
        prompt_ids_by_length={8: list(range(8))},
        code_size={"total_lines": 100, "files": {"a.py": 100}},
    )
    ok_kaggle = FakeKaggle(
        tmp_path / "kaggle_ok",
        gpu_hours="0.50h",
        report={"status": "passed", "stages": [], "headline": sample_hl},
    )
    results = start_gpu_run(Options(root=repo, kaggle=ok_kaggle.command, poll_seconds=0, study="headline"))
    assert json.loads(results.read_text())["status"] == "passed"
    assert (repo / "docs" / "headline" / "report.json").is_file()
    assert (repo / "docs" / "headline" / "index.html").is_file()
    assert "GOAL MET" in (repo / "docs" / "headline" / "index.html").read_text(encoding="utf-8")

    # CPU rehearsal does NOT overwrite docs/headline/.
    cpu_repo = tmp_path / "cpu_repo"
    cpu_repo.mkdir()
    (cpu_repo / "tracked.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(cpu_repo), "init", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(cpu_repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(cpu_repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
        capture_output=True,
    )
    cpu_kaggle = FakeKaggle(
        tmp_path / "kaggle_cpu",
        gpu_hours="0.00h",
        report={"status": "passed", "stages": [], "headline": sample_hl},
    )
    start_gpu_run(Options(root=cpu_repo, device="cpu", kaggle=cpu_kaggle.command, poll_seconds=0, study="headline"))
    assert not (cpu_repo / "docs" / "headline").exists()

    # Job stages and disk preflight (requires 60 GB for headline).
    job = job_module.Job(tmp_path / "job_stage_check", "cpu", tmp_path / "r_check.json", study="headline")
    assert [name for name, _ in job.stages()] == [
        "preflights",
        "download",
        "scratchference decode",
        "llama.cpp headline",
        "headline report",
        # #42 wants parity and perplexity from the same session as the speeds.
        "layer parity",
        "perplexity",
    ]
    assert job.sizes == job_module.HEADLINE_REHEARSAL
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(total=100_000_000_000, used=50_000_000_000, free=50_000_000_000)
    )
    with pytest.raises(job_module.StageFailed, match="60 GB"):
        job.preflights({})

    # SubprocessLlamacppRunner tested against tiny fake Python scripts (real subprocess + HTTP /health & /completion).
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    bench_script = fake_bin / "llama-bench"
    bench_script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "p = int(args[args.index('-p') + 1])\n"
        "n = int(args[args.index('-n') + 1])\n"
        "print(json.dumps([\n"
        "  {'n_prompt': p, 'n_gen': 0, 'avg_ts': 100.0, 'stddev_ts': 0.5, 'avg_ns': 1000, 'samples_ts': [100.0]},\n"
        "  {'n_prompt': 0, 'n_gen': n, 'avg_ts': 25.0, 'stddev_ts': 0.2, 'avg_ns': 4000, 'samples_ts': [25.0]},\n"
        "]))\n"
    )
    bench_script.chmod(0o755)
    server_script = fake_bin / "llama-server"
    server_script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "port = int(args[args.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "        self.wfile.write(b'{\"status\":\"ok\"}')\n"
        "    def do_POST(self):\n"
        "        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
        "        n_p = len(body['prompt']); n_g = int(body['n_predict'])\n"
        "        resp = {\n"
        "            'tokens_evaluated': n_p, 'tokens_predicted': n_g, 'tokens': list(range(n_g)),\n"
        "            'timings': {'prompt_n': n_p, 'prompt_ms': 20.0, 'prompt_per_second': n_p / 0.02,\n"
        "                        'predicted_n': n_g, 'predicted_ms': 40.0, 'predicted_per_second': (n_g - 1) / 0.04 if n_g > 1 else 0.0}\n"
        "        }\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "        self.wfile.write(json.dumps(resp).encode())\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    server_script.chmod(0o755)

    # Full Job CPU rehearsal with tiny config and SubprocessLlamacppRunner against fake binaries.
    run_dir = tmp_path / "cpu_rehearsal"
    run_dir.mkdir()
    results_path = run_dir / "results.json"
    results_path.write_text(json.dumps({"run_id": "r-hl", "commit": "ff3dfa4", "device": "cpu", "study": "headline", "stages": []}))
    rehearsal_job = job_module.Job(run_dir, "cpu", results_path, study="headline")
    cfg = engine_config(prefill_chunk_size=5)
    rehearsal_job.engine = cfg, load_model(checkpoint, cfg)
    rehearsal_job.chat = Chat()
    rehearsal_job._llamacpp_runner = SubprocessLlamacppRunner(bench_script, server_script, {}, run_dir / "logs")
    gguf_dir = run_dir / "ggufs"
    gguf_dir.mkdir()
    rehearsal_job._gguf_resolver = lambda fname: (gguf_dir / fname).write_bytes(b"GGUF") and (gguf_dir / fname)

    stages = [s for s in rehearsal_job.stages() if s[0] in ("scratchference decode", "llama.cpp headline", "headline report")]
    assert job_module.run_stages(stages, results_path), results_path.read_text()

    report = json.loads(results_path.read_text())
    hl = report["headline"]
    assert set(hl["engines"]) == {"scratchference_fp16", "llamacpp_nvfp4", "llamacpp_iq4_nl"}
    assert [p["prompt_tokens"] for p in hl["engines"]["llamacpp_nvfp4"]["prompts"]] == [8, 16]
    assert hl["engines"]["llamacpp_nvfp4"]["bench"]["tg"]["tokens_per_second"] == pytest.approx(25.0)
    assert (run_dir / "headline.html").is_file()
    assert (run_dir / "headline.json").is_file()

    cli_text = cli.summary(report)
    assert "headline" in cli_text
    assert "headline.html" in cli_text
    assert "code size" in cli_text.lower()


def test_headline_error_paths_non_finite_early_exit_and_sha256_mismatch(checkpoint, monkeypatch, tmp_path):
    import hashlib
    import io
    import sys
    import tarfile

    import torch
    from tiny import Chat, engine_config

    from gpu_run import headline as headline_mod
    from gpu_run import job as job_module
    from gpu_run.headline import SubprocessLlamacppRunner, ensure_llamacpp_binaries
    from scratchference.loading import load_model

    # 1. NonFiniteLogitsError fails the scratchference decode stage.
    fail_dir = tmp_path / "nonfinite"
    fail_dir.mkdir()
    fail_results = fail_dir / "results.json"
    fail_job = job_module.Job(fail_dir, "cpu", fail_results, study="headline")
    cfg = engine_config(prefill_chunk_size=5)
    bad_model = load_model(checkpoint, cfg)
    bad_model.unembedding = torch.full_like(bad_model.unembedding, float("inf"))
    fail_job.engine = cfg, bad_model
    fail_job.chat = Chat()
    assert not job_module.run_stages([s for s in fail_job.stages() if s[0] == "scratchference decode"], fail_results)
    fail_report = json.loads(fail_results.read_text())
    assert fail_report["failed_stage"] == "scratchference decode"
    assert "NonFiniteLogitsError" in fail_report["message"]

    # 2. SubprocessLlamacppRunner surfaces server early exit with its stderr/stdout tail.
    fake_bin = tmp_path / "bad_bin"
    fake_bin.mkdir()
    (fake_bin / "llama-bench").write_text(f"#!{sys.executable}\nimport sys; sys.exit(1)\n")
    (fake_bin / "llama-bench").chmod(0o755)
    (fake_bin / "llama-server").write_text(
        f"#!{sys.executable}\nimport sys; print('cudaMalloc failed: out of memory', file=sys.stderr); sys.exit(1)\n"
    )
    (fake_bin / "llama-server").chmod(0o755)
    runner = SubprocessLlamacppRunner(fake_bin / "llama-bench", fake_bin / "llama-server", {}, tmp_path / "bad_logs")
    with pytest.raises(RuntimeError, match="out of memory"):
        runner.run_completions(tmp_path / "m.gguf", {8: [1] * 8}, max_new_tokens=4, ctx_size=256, on_gpu=False)

    # 3. ensure_llamacpp_binaries verifies SHA256 digests and extracts executables cleanly from local tarballs.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for exe in ("llama-bench", "llama-server"):
            data = b"#!/bin/sh\n"
            info = tarfile.TarInfo(f"llama-b12887/{exe}")
            info.size = len(data)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(data))
    tar_bytes = buf.getvalue()
    good_sha = hashlib.sha256(tar_bytes).hexdigest()

    tar_url = (tmp_path / "good.tar.gz")
    tar_url.write_bytes(tar_bytes)
    monkeypatch.setattr(headline_mod, "LLAMACPP_CPU_ASSETS", (("good.tar.gz", tar_url.as_uri(), "0" * 64),))
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        ensure_llamacpp_binaries(tmp_path / "bad_sha", on_gpu=False)

    monkeypatch.setattr(headline_mod, "LLAMACPP_CPU_ASSETS", (("good.tar.gz", tar_url.as_uri(), good_sha),))
    b_path, s_path, env = ensure_llamacpp_binaries(tmp_path / "good_sha", on_gpu=False)
    assert b_path.name == "llama-bench" and s_path.name == "llama-server"
    assert "LD_LIBRARY_PATH" in env


def test_committed_headline_docs_stay_in_sync():
    from pathlib import Path

    from gpu_run.headline import measure_code_size, render_headline_html

    root = Path(__file__).resolve().parent.parent
    report_path = root / "docs" / "headline" / "report.json"
    html_path = root / "docs" / "headline" / "index.html"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    html_text = html_path.read_text(encoding="utf-8")
    assert html_text == render_headline_html(report)
    # A recorded run keeps the code size it measured. Only the placeholder has to follow the working copy's.
    if report["headline"]["sample_pending"]:
        assert report["headline"]["code_size"] == measure_code_size(root / "src" / "scratchference")
        assert "SAMPLE / PENDING" in html_text


def test_run_scratchference_cli_entrypoint_on_tiny_config(checkpoint, monkeypatch, tmp_path):
    from tiny import engine_config

    from gpu_run import headline as headline_mod
    from scratchference.loading import load_model

    cfg = engine_config(prefill_chunk_size=5)
    monkeypatch.setattr(headline_mod, "Config", lambda: cfg)
    monkeypatch.setattr(headline_mod, "load_model", lambda path, config, placement: load_model(checkpoint, cfg))

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps({"8": list(range(8)), "16": list(range(16))}))
    out_path = tmp_path / "sf_out.json"
    headline_mod._cli_main(
        [
            "--run-scratchference",
            "--checkpoint",
            str(checkpoint),
            "--prompts-json",
            str(prompts_path),
            "--max-new-tokens",
            "4",
            "--out",
            str(out_path),
        ]
    )
    data = json.loads(out_path.read_text())
    assert [p["prompt_tokens"] for p in data["prompts"]] == [8, 16]
    assert data["decode_tokens_per_second"] > 0


def test_headline_module_main_runs_after_all_definitions(checkpoint, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    prompts_path = tmp_path / "prompts.json"
    prompts_path.write_text(json.dumps({"8": list(range(8))}))
    out_path = tmp_path / "out.json"
    tests_dir = Path(__file__).resolve().parent
    script = (
        "import runpy, sys, tiny, scratchference.config\n"
        "cfg = tiny.engine_config(prefill_chunk_size=5)\n"
        "scratchference.config.Config = lambda: cfg\n"
        "sys.argv = [\n"
        "    'gpu_run.headline', '--run-scratchference',\n"
        f"    '--checkpoint', {str(checkpoint)!r},\n"
        f"    '--prompts-json', {str(prompts_path)!r},\n"
        "    '--max-new-tokens', '3',\n"
        f"    '--out', {str(out_path)!r},\n"
        "]\n"
        "runpy.run_module('gpu_run.headline', run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": f"{tests_dir}:{tests_dir.parent}:{tests_dir.parent / 'src'}"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_path.read_text())
    assert [p["prompt_tokens"] for p in data["prompts"]] == [8]
    assert data["decode_tokens_per_second"] > 0


def test_headline_subprocess_passes_job_placement_and_drops_tokenizer_dir(checkpoint, monkeypatch, tmp_path):
    import torch
    from tiny import Chat, engine_config

    from gpu_run import headline as headline_mod
    from gpu_run import job as job_module
    from scratchference.loading import Placement, load_model

    cfg = engine_config(prefill_chunk_size=5)
    single_gpu_placement = Placement("cuda:0", "cuda:0", split=4, compute_dtype=torch.float16)
    seen_placements = []

    monkeypatch.setattr(headline_mod, "Config", lambda: cfg)
    monkeypatch.setattr(
        headline_mod,
        "load_model",
        lambda path, config, placement: (seen_placements.append(placement), load_model(checkpoint, cfg))[1],
    )

    def fake_subprocess_run(cmd, check=False, **kwargs):
        assert "--tokenizer-dir" not in cmd
        idx = cmd.index("gpu_run.headline")
        headline_mod._cli_main(cmd[idx + 1 :])

    monkeypatch.setattr(headline_mod.subprocess, "run", fake_subprocess_run)

    run_dir = tmp_path / "one_gpu_job"
    run_dir.mkdir()
    results_path = run_dir / "results.json"
    job = job_module.Job(run_dir, "cuda", results_path, study="headline")
    job.chat = Chat()
    job.sizes = job_module.HEADLINE_REHEARSAL
    job.placement = single_gpu_placement

    report = {}
    job.headline_scratchference(report)

    assert seen_placements == [single_gpu_placement]
    assert report["headline"]["engines"]["scratchference_fp16"]["decode_tokens_per_second"] > 0

    with pytest.raises(SystemExit):
        headline_mod._cli_main(
            [
                "--run-scratchference",
                "--checkpoint",
                str(checkpoint),
                "--tokenizer-dir",
                str(checkpoint.parent),
                "--prompts-json",
                str(tmp_path / "p.json"),
                "--max-new-tokens",
                "4",
                "--out",
                str(tmp_path / "o.json"),
            ]
        )


def test_llamacpp_runner_keeps_polling_on_health_503_and_fails_on_500(tmp_path):
    import sys

    from gpu_run.headline import SubprocessLlamacppRunner

    fake_bin = tmp_path / "bin_503"
    fake_bin.mkdir()
    bench = fake_bin / "llama-bench"
    bench.write_text(f"#!{sys.executable}\nimport sys; sys.exit(0)\n")
    bench.chmod(0o755)
    server = fake_bin / "llama-server"
    server.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "port = int(args[args.index('--port') + 1])\n"
        "health_calls = [0]\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        health_calls[0] += 1\n"
        "        if health_calls[0] <= 3:\n"
        "            self.send_response(503); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "            self.wfile.write(b'{\"error\":{\"message\":\"Loading model\"}}')\n"
        "            return\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "        self.wfile.write(b'{\"status\":\"ok\"}')\n"
        "    def do_POST(self):\n"
        "        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))\n"
        "        n_p = len(body['prompt']); n_g = int(body['n_predict'])\n"
        "        resp = {\n"
        "            'tokens_evaluated': n_p, 'tokens_predicted': n_g, 'tokens': list(range(n_g)),\n"
        "            'timings': {'prompt_n': n_p, 'prompt_ms': 10.0, 'prompt_per_second': n_p / 0.01,\n"
        "                        'predicted_n': n_g, 'predicted_ms': 20.0, 'predicted_per_second': (n_g - 1) / 0.02 if n_g > 1 else 0.0}\n"
        "        }\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "        self.wfile.write(json.dumps(resp).encode())\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    server.chmod(0o755)

    runner = SubprocessLlamacppRunner(bench, server, {}, tmp_path / "logs")
    entries = runner.run_completions(tmp_path / "m.gguf", {8: [1] * 8}, max_new_tokens=4, ctx_size=256, on_gpu=False)
    assert len(entries) == 1
    assert entries[0]["new_tokens"] == 4

    server_500 = fake_bin / "llama-server-500"
    server_500.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "args = sys.argv[1:]\n"
        "port = int(args[args.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, *a): pass\n"
        "    def do_GET(self):\n"
        "        self.send_response(500); self.send_header('Content-Type', 'application/json'); self.end_headers()\n"
        "        self.wfile.write(b'{\"error\":\"fatal\"}')\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    server_500.chmod(0o755)
    runner_500 = SubprocessLlamacppRunner(bench, server_500, {}, tmp_path / "logs")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        runner_500.run_completions(tmp_path / "m.gguf", {8: [1] * 8}, max_new_tokens=4, ctx_size=256, on_gpu=False)











@pytest.mark.parametrize(
    "scratchference_tps, goal_met, status",
    [(23.0, True, "met"), (20.0, False, "partial"), (17.0, False, "not met")],
)
def test_goal_is_decided_by_tg32_and_pooled_milestone_makes_it_partial(scratchference_tps, goal_met, status):
    from gpu_run.headline import build_headline_data

    def prompts(decode_tps):
        return [
            {
                "prompt_tokens": 64,
                "decode_seconds": 127 / decode_tps,
                "new_tokens": 128,
                "prefill_seconds": 1.0,
                "token_ids": [1],
            }
        ]

    engines = {
        "scratchference_fp16": {"prompts": prompts(scratchference_tps)},
        # Pooled NVFP4 decode is 18.4 tok/s, but its llama-bench tg32 is 22.8.
        "llamacpp_nvfp4": {"prompts": prompts(18.4), "bench": {"tg": {"tokens_per_second": 22.8}}},
    }
    summary = build_headline_data(engines, {64: list(range(64))}, {"total_lines": 1})["summary"]

    assert summary["goal_met"] is goal_met
    assert summary["goal_status"] == status
    assert summary["goal_met_vs_nvfp4_prompt"] is (scratchference_tps >= 18.4)


def test_goal_is_unknown_without_a_tg32_measurement():
    from gpu_run.headline import build_headline_data

    prompt = [{"prompt_tokens": 64, "decode_seconds": 5.0, "new_tokens": 128, "prefill_seconds": 1.0, "token_ids": [1]}]
    engines = {"scratchference_fp16": {"prompts": prompt}, "llamacpp_nvfp4": {"prompts": prompt}}
    summary = build_headline_data(engines, {64: list(range(64))}, {"total_lines": 1})["summary"]

    assert summary["goal_met"] is None and summary["goal_status"] is None
