"""Triton expert kernel seam: lazy import, automatic selection with test override, sm_75 safety, and parity."""

import subprocess
import sys

import pytest
import torch
from tolerances import EXPERT_KERNEL_MAX_REL_L2, SAME_PRECISION_MODEL_MAX_ABS_DIFF

from scratchference import expert_kernel, layer as layer_mod
from scratchference.experts import E2M1_VALUES, Experts, MXFP8Weight, NVFP4Weight, PlainWeight
from scratchference.precision import linear


def _reference_moe(experts: Experts, tokens: torch.Tensor, chosen: torch.Tensor, mix: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    output = torch.zeros_like(tokens, dtype=torch.float32)
    for expert in chosen.unique().tolist():
        token, slot = torch.where(chosen == expert)
        gate_w, up_w, down_w = (w[0] for w in experts.float_weights([expert]))
        gate = linear(tokens[token], gate_w)
        up = linear(tokens[token], up_w)
        activated = torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * torch.tanh(up / up_cap) * up_cap
        output.index_add_(0, token, linear(activated, down_w) * mix[token, slot, None])
    return output


def _make_nvfp4_experts(num_experts: int, hidden: int, intermediate: int, dtype: torch.dtype, seed: int) -> Experts:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def make(rows: int, cols: int) -> NVFP4Weight:
        return NVFP4Weight(
            torch.randint(0, 256, (num_experts, rows, cols // 2), dtype=torch.uint8, device="cuda", generator=gen),
            (0.5 + torch.rand(num_experts, rows, cols // 16, device="cuda", generator=gen)).to(torch.float8_e4m3fn),
            100 + 200 * torch.rand(num_experts, device="cuda", generator=gen),
            torch.tensor([2688.0], device="cuda"),
        )

    return Experts(make(2 * intermediate, hidden), make(hidden, intermediate), dtype)


def _make_mxfp8_experts(num_experts: int, hidden: int, intermediate: int, dtype: torch.dtype, seed: int) -> Experts:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def make(rows: int, cols: int) -> MXFP8Weight:
        return MXFP8Weight(
            (torch.randn(num_experts, rows, cols, device="cuda", generator=gen) * 0.5).to(torch.float8_e4m3fn),
            torch.randint(118, 126, (num_experts, rows, cols // 32), dtype=torch.uint8, device="cuda", generator=gen),
        )

    return Experts(make(2 * intermediate, hidden), make(hidden, intermediate), dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize(
    "num_experts,hidden,intermediate,top_k",
    [(6, 32, 32, 3), (16, 64, 32, 1), (128, 2304, 1152, 8)],
    ids=["tiny", "top1", "real"],
)
def test_fused_moe_matches_float_weights(fmt, num_experts, hidden, intermediate, top_k):
    make = _make_nvfp4_experts if fmt == "nvfp4" else _make_mxfp8_experts
    experts = make(num_experts, hidden, intermediate, torch.float16, seed=10)
    gen = torch.Generator(device="cuda").manual_seed(11)
    for trial in range(3):
        x = torch.randn(1, hidden, device="cuda", dtype=torch.float32, generator=gen)
        chosen = torch.randperm(num_experts, device="cuda", generator=gen)[:top_k].unsqueeze(0)
        if trial == 2 and top_k >= 3:
            chosen[0, 1] = chosen[0, 0]
        mix = torch.softmax(torch.randn(1, top_k, device="cuda", generator=gen), dim=-1) * 8.0

        actual = expert_kernel.fused_moe(experts, x, chosen, mix, 4.0, 25.0)
        expected = _reference_moe(experts, x, chosen, mix, 4.0, 25.0)

        rel_l2 = ((actual - expected).norm() / expected.norm()).item()
        assert rel_l2 <= EXPERT_KERNEL_MAX_REL_L2, f"fmt={fmt} trial={trial}: rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_e4m3_and_e2m1_decoders_and_sm75_ptx():
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget

    decode_e4m3, decode_e2m1, gemv_kernel = expert_kernel._load_kernels()
    decode_e2m1_lut64, u64_kernel = expert_kernel._load_nvfp4_u64_kernel()

    @triton.jit
    def decode_all(in_ptr, e4m3_out, e2m1_out, lut_out):
        idx = tl.arange(0, 256)
        b = tl.load(in_ptr + idx)
        tl.store(e4m3_out + idx, decode_e4m3(b))
        tl.store(e2m1_out + idx, decode_e2m1(b & 0xF), mask=idx < 16)
        tl.store(lut_out + idx, decode_e2m1_lut64((b & 0xF).to(tl.uint32)), mask=idx < 16)

    bytes_in = torch.arange(256, dtype=torch.uint8, device="cuda")
    e4m3_out = torch.empty(256, dtype=torch.float32, device="cuda")
    e2m1_out = torch.empty(16, dtype=torch.float32, device="cuda")
    lut_out = torch.empty(16, dtype=torch.float32, device="cuda")
    decode_all[(1,)](bytes_in, e4m3_out, e2m1_out, lut_out)

    expected_e4m3 = bytes_in.view(torch.float8_e4m3fn).float()
    assert torch.equal(e4m3_out.isnan(), expected_e4m3.isnan())
    finite = ~expected_e4m3.isnan()
    assert torch.equal(e4m3_out[finite], expected_e4m3[finite])
    expected_e2m1 = torch.tensor(E2M1_VALUES, device="cuda", dtype=torch.float32)
    assert torch.equal(e2m1_out, expected_e2m1)
    assert torch.equal(lut_out, expected_e2m1)

    # Every variant used on T4 (sm_75) must compile without sm_80+/sm_89+ instructions.
    for is_nvfp4 in (True, False):
        for epilogue_act, apply_mix in ((True, False), (False, True)):
            sig = {
                "x_ptr": "*fp16",
                "w_ptr": "*u8",
                "s_ptr": "*u8",
                "amax_ptr": "*fp32" if is_nvfp4 else "*fp16",
                "denom_ptr": "*fp32" if is_nvfp4 else "*fp16",
                "chosen_ptr": "*i64",
                "mix_ptr": "*fp32",
                "out_ptr": "*fp32" if apply_mix else "*fp16",
                **{k: "i32" for k in ("rows", "cols", "cols_packed", "cols_scales")},
                **{k: "i32" for k in ("stride_we", "stride_wr", "stride_se", "stride_sr", "stride_x_slot", "stride_out_slot")},
                "gate_cap": "fp32",
                "up_cap": "fp32",
            }
            block_m, block_k, num_warps = expert_kernel.TILES["nvfp4_fallback" if is_nvfp4 else "mxfp8"]
            consts = {
                "IS_NVFP4": is_nvfp4,
                "EPILOGUE_ACT": epilogue_act,
                "APPLY_MIX": apply_mix,
                "ROUND_FP16": True,
                "BLOCK_M": block_m,
                "BLOCK_K": block_k,
            }
            compiled = triton.compile(
                triton.compiler.ASTSource(fn=gemv_kernel, signature=sig, constexprs=consts),
                target=GPUTarget("cuda", 75, 32),
                options={"num_warps": num_warps},
            )
            ptx = compiled.asm["ptx"]
            for forbidden in ("e4m3", "e5m2", "bf16", "mma.", "wgmma"):
                assert forbidden not in ptx, f"sm_75 PTX contained {forbidden!r}"

    for epilogue_act, apply_mix in ((True, False), (False, True)):
        u64_sig = {
            "x_u64_ptr": "*u64",
            "w_u64_ptr": "*u64",
            "s_ptr": "*u8",
            "amax_ptr": "*fp32",
            "denom_ptr": "*fp32",
            "chosen_ptr": "*i64",
            "mix_ptr": "*fp32",
            "out_ptr": "*fp32" if apply_mix else "*fp16",
            **{k: "i32" for k in ("rows", "cols_scales", "stride_we", "stride_wr", "stride_se", "stride_sr", "stride_x_slot_u64", "stride_out_slot")},
            "gate_cap": "fp32",
            "up_cap": "fp32",
        }
        block_m, block_k, num_warps = expert_kernel.TILES["nvfp4"]
        compiled = triton.compile(
            triton.compiler.ASTSource(
                fn=u64_kernel,
                signature=u64_sig,
                constexprs={"EPILOGUE_ACT": epilogue_act, "APPLY_MIX": apply_mix, "BLOCK_M": block_m, "BLOCK_K": block_k},
            ),
            target=GPUTarget("cuda", 75, 32),
            options={"num_warps": num_warps},
        )
        ptx = compiled.asm["ptx"]
        for forbidden in ("e4m3", "e5m2", "bf16", "mma.", "wgmma"):
            assert forbidden not in ptx, f"sm_75 u64 PTX contained {forbidden!r}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_u64_nvfp4_kernel_decodes_every_code_under_every_scale_byte_as_the_byte_kernel_does():
    # Enough factors that a change in the order of the decode's products shows.
    experts, codes, scale_bytes = 2048, 16, 256
    _, _, byte_kernel = expert_kernel._load_kernels()
    _, u64_kernel = expert_kernel._load_nvfp4_u64_kernel()
    # Row r has scale byte r, and column c has code c.
    pairs = torch.arange(codes, dtype=torch.uint8).view(-1, 2)
    scales = torch.arange(scale_bytes, dtype=torch.uint8).view(1, -1, 1).repeat(experts, 1, 1)
    weight = NVFP4Weight(
        (pairs[:, 0] | pairs[:, 1] << 4).repeat(experts, scale_bytes, 1).cuda(),
        scales.view(torch.float8_e4m3fn).cuda(),
        (50 + 400 * torch.rand(experts, generator=torch.Generator().manual_seed(0))).cuda(),
        torch.tensor([2688.0], device="cuda"),
    )
    # One slot per column, so that each output is one decoded weight, rounded.
    one_hot = torch.eye(codes, dtype=torch.float16, device="cuda")
    mix = torch.ones(codes, device="cuda")

    def decoded(u64: object, expert: int) -> torch.Tensor:
        out = torch.empty((codes, scale_bytes), dtype=torch.float16, device="cuda")
        chosen = torch.full((codes,), expert, device="cuda")
        expert_kernel._launch_gemv(
            byte_kernel, u64, weight, one_hot, chosen, mix, out, 1.0, 1.0,
            epilogue_act=False, apply_mix=False, round_fp16=True, stride_x=codes,
        )
        return out.view(torch.int16)

    differing = sum(int((decoded(u64_kernel, e) != decoded(None, e)).sum()) for e in range(experts))
    assert differing == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_moe_uses_triton_kernel_and_respects_fallback_override_on_cuda(fmt, monkeypatch):
    import dataclasses
    from types import SimpleNamespace

    from gpu_run.decode import profile_call
    from scratchference.config import Config

    cfg = dataclasses.replace(Config(), hidden_size=64, num_experts_per_tok=4)
    make = _make_nvfp4_experts if fmt == "nvfp4" else _make_mxfp8_experts
    experts = make(16, 64, 32, torch.float16, seed=21)
    gen = torch.Generator(device="cuda").manual_seed(22)
    layer = SimpleNamespace(
        index=0,
        compute_dtype=torch.float16,
        experts=experts,
        weights={
            "mlp.gate.weight": (torch.randn(16, 64, device="cuda", generator=gen) * 0.02).to(torch.float32),
            "mlp.gate.bias": torch.zeros(16, device="cuda", dtype=torch.float32),
        },
    )
    x = torch.randn(1, 1, 64, device="cuda", dtype=torch.float32, generator=gen).to(torch.float16).float()

    with monkeypatch.context() as m:
        m.setattr(expert_kernel, "USE_KERNEL", False)
        calls = []
        orig_fw = experts.float_weights
        m.setattr(experts, "float_weights", lambda idx: (calls.append(idx), orig_fw(idx))[1])
        expected = layer_mod.moe(cfg, layer, x)
        assert len(calls) == 1

    with monkeypatch.context() as m:
        m.setattr(expert_kernel, "USE_KERNEL", True)
        m.setattr(experts, "float_weights", lambda _idx: (_ for _ in ()).throw(AssertionError("fallback called")))
        actual = layer_mod.moe(cfg, layer, x)
        prof = profile_call(lambda: layer_mod.moe(cfg, layer, x), "cuda", warmup=1, iters=3)
        assert prof["host_syncs"] == 0 and prof["d2h_reads"] == 0, prof

    rel_l2 = ((actual - expected).norm() / expected.norm()).item()
    assert rel_l2 <= EXPERT_KERNEL_MAX_REL_L2, f"{fmt}: rel_l2={rel_l2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_prefill_keeps_loop_fallback_on_cuda(monkeypatch):
    import dataclasses
    from types import SimpleNamespace

    from scratchference.config import Config

    cfg = dataclasses.replace(Config(), hidden_size=64, num_experts_per_tok=4)
    experts = _make_nvfp4_experts(16, 64, 32, torch.float16, seed=31)
    gen = torch.Generator(device="cuda").manual_seed(32)
    layer = SimpleNamespace(
        index=0,
        compute_dtype=torch.float16,
        experts=experts,
        weights={
            "mlp.gate.weight": (torch.randn(16, 64, device="cuda", generator=gen) * 0.02).to(torch.float32),
            "mlp.gate.bias": torch.zeros(16, device="cuda", dtype=torch.float32),
        },
    )
    x_prefill = torch.randn(1, 4, 64, device="cuda", dtype=torch.float32, generator=gen)
    calls = []
    orig_fw = experts.float_weights
    monkeypatch.setattr(experts, "float_weights", lambda idx: (calls.append(idx), orig_fw(idx))[1])
    layer_mod.moe(cfg, layer, x_prefill)
    assert len(calls) > 0 and all(isinstance(c, list) for c in calls)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tiny_quantized_decode_with_kernel_matches_fallback_on_cuda(tmp_path, monkeypatch):
    from tiny import engine_config, prompt, reference_model, save_checkpoint, save_quantized_checkpoint

    from scratchference.cache import Cache
    from scratchference.loading import Placement, load_model
    from scratchference.model import forward_model, prefill

    cfg = engine_config(prefill_chunk_size=5)
    ref = reference_model(moe_intermediate_size=32)
    plain = save_checkpoint(ref, tmp_path / "plain")
    (tmp_path / "quant").mkdir()
    ckpt = save_quantized_checkpoint(plain, tmp_path / "quant")
    model = load_model(ckpt, cfg, Placement("cuda", "cuda", compute_dtype=torch.float16))
    tokens = prompt().to("cuda")

    def decode_run(use_kernel: bool) -> torch.Tensor:
        cache = Cache(cfg)
        with monkeypatch.context() as m:
            m.setattr(expert_kernel, "USE_KERNEL", use_kernel)
            first = prefill(cfg, model, tokens[:, :8], cache)
            rest = [forward_model(cfg, model, tok, cache) for tok in tokens[:, 8:].split(1, dim=1)]
            return torch.cat([first, *rest], dim=1)

    expected = decode_run(False)
    actual = decode_run(True)
    max_abs = (actual - expected).abs().max().item()
    assert max_abs <= SAME_PRECISION_MODEL_MAX_ABS_DIFF, f"decode max_abs={max_abs}"


def test_importing_expert_kernel_does_not_import_triton():
    program = (
        "import sys, scratchference.expert_kernel\n"
        "assert 'triton' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", program], check=True)


def test_kernel_selection_falls_back_on_cpu_and_plain_weights(monkeypatch):
    x_cpu = torch.randn(1, 32)
    plain = Experts(PlainWeight(torch.zeros(2, 64, 32)), PlainWeight(torch.zeros(2, 32, 32)), torch.float16)
    nvfp4 = Experts(
        NVFP4Weight(
            torch.zeros(2, 64, 16, dtype=torch.uint8),
            torch.zeros(2, 64, 2, dtype=torch.float8_e4m3fn),
            torch.ones(2),
            torch.tensor([2688.0]),
        ),
        NVFP4Weight(
            torch.zeros(2, 32, 16, dtype=torch.uint8),
            torch.zeros(2, 32, 2, dtype=torch.float8_e4m3fn),
            torch.ones(2),
            torch.tensor([2688.0]),
        ),
        torch.float16,
    )

    assert not expert_kernel.should_use_kernel(plain, x_cpu)
    assert not expert_kernel.should_use_kernel(nvfp4, x_cpu)

    monkeypatch.setattr(expert_kernel, "USE_KERNEL", False)
    assert not expert_kernel.should_use_kernel(nvfp4, x_cpu)

    monkeypatch.setattr(expert_kernel, "USE_KERNEL", True)
    with pytest.raises(RuntimeError):
        expert_kernel.should_use_kernel(nvfp4, x_cpu)


def test_triton_availability_probes_libdevice_once(monkeypatch):
    import importlib.util
    import types

    calls = []
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (calls.append(name), object())[1] if name == "triton" else None,
    )
    fake_triton = types.ModuleType("triton")
    fake_lang = types.ModuleType("triton.language")
    fake_extra = types.ModuleType("triton.language.extra")
    fake_triton.language = fake_lang
    fake_lang.extra = fake_extra
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.language", fake_lang)
    monkeypatch.setitem(sys.modules, "triton.language.extra", fake_extra)
    sys.modules.pop("triton.language.extra.libdevice", None)

    if hasattr(expert_kernel._triton_available, "cache_clear"):
        expert_kernel._triton_available.cache_clear()
    try:
        assert not expert_kernel._triton_available()
        assert not expert_kernel._triton_available()
        assert calls == ["triton"]
    finally:
        if hasattr(expert_kernel._triton_available, "cache_clear"):
            expert_kernel._triton_available.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_falls_back_to_pytorch_on_kernel_failure_and_remembers_it(monkeypatch):
    import dataclasses
    from types import SimpleNamespace

    from scratchference.config import Config

    cfg = dataclasses.replace(Config(), hidden_size=64, num_experts_per_tok=4)
    experts = _make_nvfp4_experts(16, 64, 32, torch.float16, seed=41)
    gen = torch.Generator(device="cuda").manual_seed(42)
    layer = SimpleNamespace(
        index=0,
        compute_dtype=torch.float16,
        experts=experts,
        weights={
            "mlp.gate.weight": (torch.randn(16, 64, device="cuda", generator=gen) * 0.02).to(torch.float32),
            "mlp.gate.bias": torch.zeros(16, device="cuda", dtype=torch.float32),
        },
    )
    x = torch.randn(1, 1, 64, device="cuda", dtype=torch.float32, generator=gen).to(torch.float16).float()

    with monkeypatch.context() as m:
        m.setattr(expert_kernel, "USE_KERNEL", False)
        expected = layer_mod.moe(cfg, layer, x)

    load_calls = []

    def broken_loader():
        load_calls.append(1)
        raise RuntimeError("simulated Triton compile/libdevice failure")

    with monkeypatch.context() as m:
        m.setattr(expert_kernel, "USE_KERNEL", None)
        m.setattr(expert_kernel, "_kernel_failed", False, raising=False)
        m.setattr(expert_kernel, "_load_kernels", broken_loader)
        first = layer_mod.moe(cfg, layer, x)
        second = layer_mod.moe(cfg, layer, x)

    assert torch.equal(first, expected)
    assert torch.equal(second, expected)
    assert len(load_calls) == 1

    # Explicit USE_KERNEL=True still surfaces loader/compile errors instead of silently falling back.
    with monkeypatch.context() as m:
        m.setattr(expert_kernel, "USE_KERNEL", True)
        m.setattr(expert_kernel, "_load_kernels", broken_loader)
        with pytest.raises(RuntimeError, match="simulated Triton"):
            layer_mod.moe(cfg, layer, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_fused_moe_launches_on_tensor_cuda_device(fmt, monkeypatch):
    experts = _make_nvfp4_experts(6, 32, 32, torch.float16, seed=7) if fmt == "nvfp4" else _make_mxfp8_experts(6, 32, 32, torch.float32, seed=7)
    x = torch.randn(1, 32, device="cuda")
    chosen = torch.tensor([[0, 2, 5]], device="cuda", dtype=torch.int64)
    mix = torch.tensor([[0.5, 0.3, 0.2]], device="cuda")

    real_enter = torch.cuda.device.__enter__
    entered: list[int] = []

    def tracked_enter(self):
        entered.append(self.idx)
        return real_enter(self)

    monkeypatch.setattr(torch.cuda.device, "__enter__", tracked_enter)
    expert_kernel.fused_moe(experts, x, chosen, mix, 7.0, 7.0)
    assert entered == [0, 0]


