"""The decode speed work (#42) must not change what the model outputs: each rewrite is held against the plain form."""

import pytest
import torch
from tolerances import RMS_NORM_CUDA_MAX_RELATIVE_DIFF

from scratchference.layer import rms_norm


def test_rms_norm_matches_the_plain_formula_bit_for_bit_on_cpu():
    x = torch.randn(3, 5, 64) * torch.tensor([0.01, 1.0, 300.0, 1e-3, 5.0]).view(1, 5, 1)
    weight = torch.randn(64)
    plain = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    assert torch.equal(rms_norm(x, 1e-6), plain)
    assert torch.equal(rms_norm(x, 1e-6, weight), plain * weight)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_rms_norm_on_cuda_is_within_an_fp32_ulp_of_the_plain_formula():
    x = (torch.randn(1, 1, 2304) * 7).cuda()
    weight = torch.randn(2304).cuda()
    plain = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight

    assert (rms_norm(x, 1e-6, weight) - plain).abs().max() <= plain.abs().max() * RMS_NORM_CUDA_MAX_RELATIVE_DIFF


@pytest.mark.parametrize("inference", [False, True], ids=["grad-mode", "inference-mode"])
def test_weights_that_share_an_input_load_back_to_back_so_that_one_matmul_needs_no_copy(checkpoint, inference):
    from tiny import engine_config

    from scratchference.loading import JOINED_WEIGHTS, joined_rows, load_model

    config = engine_config()
    with torch.inference_mode(inference):
        layer = load_model(checkpoint, config).layers[config.loop_layer_index_start]  # it has message gates too

    for names in JOINED_WEIGHTS:
        parts = [layer.weights[name] for name in names]
        joined = joined_rows(parts)
        assert torch.equal(joined, torch.cat(parts))
        assert joined.data_ptr() == parts[0].data_ptr()
        # A loop layer with messages joins only the rows that follow its keys' and values'.
        assert torch.equal(joined_rows(parts[1:]), torch.cat(parts[1:]))
    # A weight that was replaced is no longer beside the others.
    names = JOINED_WEIGHTS[0]
    layer.weights[names[1]] = layer.weights[names[1]].clone()
    assert joined_rows([layer.weights[name] for name in names]) is None


def _graph_and_eager_logits(tmp_path, prompt_length, steps, compute_dtype=torch.float16, window=1024, split_unembed=None):
    """Teacher-forced decode of fixed continuation tokens, by eager `forward_model` and by `CudaGraphDecoder`."""
    import dataclasses

    from tiny import engine_config, reference_model, save_checkpoint, save_quantized_checkpoint

    from scratchference.cache import Cache
    from scratchference.cuda_graph import CudaGraphDecoder
    from scratchference.loading import Placement, load_model
    from scratchference.model import forward_model, prefill

    # Quantized experts, so that the decode runs the Triton expert kernel.
    reference = reference_model(sliding_window_size=window, moe_intermediate_size=32)
    (tmp_path / "plain").mkdir()
    (tmp_path / "quantized").mkdir()
    plain = save_checkpoint(reference, tmp_path / "plain")
    checkpoint = save_quantized_checkpoint(plain, tmp_path / "quantized", first_mxfp8_layer=6)
    config = dataclasses.replace(
        engine_config(sliding_window_size=window, max_context_length=1280, prefill_chunk_size=256), eos_token_id=-1
    )
    model = load_model(checkpoint, config, Placement("cuda", "cuda", compute_dtype=compute_dtype))
    generator = torch.Generator().manual_seed(5)
    tokens = torch.randint(0, config.unpadded_vocab_size, (1, prompt_length + steps), generator=generator).cuda()

    eager_cache, graph_cache = Cache(config), Cache(config)
    prefill(config, model, tokens[:, :prompt_length], eager_cache)
    prefill(config, model, tokens[:, :prompt_length], graph_cache)
    decoder = CudaGraphDecoder(config, model, split_unembed=split_unembed)
    pairs = []
    for position in range(prompt_length, prompt_length + steps):
        token = tokens[:, position : position + 1]
        eager = forward_model(config, model, token, eager_cache)[0, -1]
        graph = decoder.step(graph_cache, token.item())[0][0, -1].clone()  # a buffer that the next step reuses
        pairs.append((eager, graph))
    return pairs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "compute_dtype, prompt_length, steps, tol_name, split_unembed",
    [
        (torch.float32, 56, 24, "MODEL_PARITY_MAX_ABS_DIFF", None),
        (torch.float32, 1000, 40, "MODEL_PARITY_MAX_ABS_DIFF", None),
        (torch.float16, 56, 24, "SAME_PRECISION_MODEL_MAX_ABS_DIFF", None),
        (torch.float16, 1020, 10, "SAME_PRECISION_MODEL_MAX_ABS_DIFF", None),
        (torch.float32, 56, 24, "MODEL_PARITY_MAX_ABS_DIFF", True),
        (torch.float16, 1020, 10, "SAME_PRECISION_MODEL_MAX_ABS_DIFF", True),
    ],
    ids=[
        "fp32-global-buckets-64-to-128",
        "fp32-ring-wrap-1000-to-1040",
        "fp16-global-buckets-64-to-128",
        "fp16-ring-wrap-1020-to-1030",
        "fp32-split-unembed",
        "fp16-split-unembed-ring-wrap",
    ],
)
def test_graph_decode_matches_eager_over_fixed_tokens_across_bucket_changes_and_the_ring_wrap(
    tmp_path, compute_dtype, prompt_length, steps, tol_name, split_unembed
):
    import tolerances

    limit = getattr(tolerances, tol_name)
    for eager, graph in _graph_and_eager_logits(
        tmp_path, prompt_length, steps, compute_dtype=compute_dtype, split_unembed=split_unembed
    ):
        assert (graph - eager).abs().max().item() <= limit
        assert graph.argmax() == eager.argmax()


def test_profile_study_cli_wiring_and_cpu_job(tmp_path):
    import json
    import subprocess
    from test_gpu_run_command import PASSED, FakeKaggle

    from gpu_run import __main__ as cli
    from gpu_run import bootstrap
    from gpu_run import job as job_module
    from gpu_run.local import GPURunError, Options, run_settings, start_gpu_run

    parsed = cli.parse_args(["--study", "profile"])
    assert parsed.study == "profile"

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tracked.py").write_text("hello\n")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"],
        check=True,
        capture_output=True,
    )
    assert run_settings(Options(root=repo, study="profile"))["study"] == "profile"

    low_kaggle = FakeKaggle(tmp_path / "kaggle_low", gpu_hours="0.24h", report=PASSED)
    with pytest.raises(GPURunError, match="0.25 h"):
        start_gpu_run(Options(root=repo, kaggle=low_kaggle.command, poll_seconds=0, study="profile"))

    ok_kaggle = FakeKaggle(tmp_path / "kaggle_ok", gpu_hours="0.30h", report=PASSED)
    results = start_gpu_run(Options(root=repo, kaggle=ok_kaggle.command, poll_seconds=0, study="profile"))
    assert json.loads(results.read_text())["status"] == "passed"
    assert bootstrap.job_command({"device": "cuda", "study": "profile"}, tmp_path / "r.json", tmp_path / "t")[-2:] == [
        "--study",
        "profile",
    ]

    results_path = tmp_path / "job_results.json"
    job = job_module.Job(tmp_path, "cpu", results_path, study="profile")
    assert [name for name, _ in job.stages()] == ["preflights", "t4 profile"]
    assert job_module.run_stages(job.stages(), results_path), results_path.read_text()
    report = json.loads(results_path.read_text())
    assert "tiny_graph_nodes" in report["profile"]
    assert "t4 profile" in cli.summary(report)
