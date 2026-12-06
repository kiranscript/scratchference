"""Tests for Triton single-token decode glue kernels, pure-PyTorch fallback, and sm_75 PTX safety."""

from __future__ import annotations

import math

import pytest
import torch
from tolerances import DECODE_KERNEL_FP16_TOLERANCE as FP16
from tolerances import DECODE_KERNEL_FP32_TOLERANCE as FP32
from tolerances import DECODE_KERNEL_ROUNDED_TOLERANCE as EXACT

from scratchference import decode_kernels, layer as layer_mod
from scratchference.precision import rounded


def _plain_rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    return torch.nn.functional.rms_norm(x, x.shape[-1:], weight, eps)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_decode_kernels_match_plain_pytorch_and_their_fallbacks(device, monkeypatch):
    gen = torch.Generator(device=device).manual_seed(42)
    h = 96
    x = torch.randn((1, 1, h), device=device, generator=gen)
    m = torch.randn((1, 1, h), device=device, generator=gen)
    w = torch.randn((h,), device=device, generator=gen)
    fg = torch.randn((1, 1, 2 * h), device=device, generator=gen)
    bs = torch.randn((1, 1, 5, h), device=device, generator=gen)
    q = torch.randn((3, h), device=device, generator=gen)
    conv_w = torch.randn((h, 1, 4), device=device, generator=gen)
    buf = torch.randn((1, 3, h), device=device, generator=gen)
    sc_x = torch.randn((1, 1, 4, 24), device=device, generator=gen)
    sc_s = torch.randn((4, 24), device=device, generator=gen)
    scores = torch.sigmoid(torch.randn((1, 16), device=device, generator=gen))
    chosen = torch.tensor([[0, 3, 7, 12]], device=device, dtype=torch.int64)

    for override in (None, False) if device == "cuda" else (None,):
        monkeypatch.setattr(decode_kernels, "USE_KERNEL", override)

        got_rms = decode_kernels.rms_norm(x, 1e-5, w, round_dtype=torch.float16)
        assert torch.allclose(got_rms, rounded(_plain_rms_norm(x, 1e-5, w), torch.float16), atol=EXACT, rtol=EXACT)

        got_rms_f16 = decode_kernels.rms_norm(x, 1e-5, w, out_dtype=torch.float16)
        assert got_rms_f16.dtype == torch.float16
        assert torch.equal(got_rms_f16, _plain_rms_norm(x, 1e-5, w).to(torch.float16))

        got_pair = decode_kernels.rms_norm_pair(x, m, 1e-5, out_dtype=torch.float16)
        exp_pair = torch.cat([_plain_rms_norm(x, 1e-5), _plain_rms_norm(m, 1e-5)], dim=-1).to(torch.float16)
        assert torch.allclose(got_pair.float(), exp_pair.float(), atol=FP16, rtol=FP16)

        got_mix = decode_kernels.message_gate_mix(x, m, fg)
        f, g = fg.chunk(2, dim=-1)
        assert torch.allclose(got_mix, (1 - torch.tanh(f)) * x + torch.tanh(g) * m, atol=FP32, rtol=FP32)

        got_clip = decode_kernels.scale_l2_clip(sc_x, 0.8, sc_s, round_dtype=torch.float16)
        assert torch.allclose(got_clip, rounded(layer_mod.l2_clip(sc_x * sc_s, 0.8), torch.float16), atol=EXACT, rtol=EXACT)

        buf_k = buf.clone()
        buf_ref = buf.clone()
        got_conv = decode_kernels.short_conv_1tok(x, buf_k, conv_w, round_dtype=torch.float16)
        ext = torch.cat([buf_ref, x], dim=1)
        buf_ref.copy_(ext[:, 1:])
        exp_conv = rounded(
            (torch.nn.functional.conv1d(ext.transpose(1, 2), conv_w, groups=h).transpose(1, 2) + x) / math.sqrt(5),
            torch.float16,
        )
        if device == "cuda" and override is None:
            assert got_conv is not None
            assert torch.allclose(got_conv, exp_conv, atol=FP32, rtol=FP32)
            assert torch.allclose(buf_k, buf_ref, atol=EXACT, rtol=EXACT)
        else:
            assert got_conv is None

        got_ars = decode_kernels.attention_residuals_1tok(q, bs, x, layer_mod.ATTENTION_RESIDUAL_EPS)
        exp_ars = layer_mod.attention_residuals(q, bs, x)
        if device == "cuda" and override is None:
            assert got_ars is not None
            assert torch.allclose(got_ars, exp_ars, atol=FP32, rtol=FP32)
        else:
            assert got_ars is None

        got_sig = decode_kernels.sigmoid_mul(x, m, out_dtype=torch.float16)
        assert torch.allclose(got_sig.float(), (x * torch.sigmoid(m)).to(torch.float16).float(), atol=FP16, rtol=FP16)

        got_add = decode_kernels.add_rounded(x, m, torch.float16)
        assert torch.equal(got_add, rounded(x + m, torch.float16))

        got_rmix = decode_kernels.route_mix(scores, chosen, 2.5)
        raw_mix = scores.gather(1, chosen)
        exp_rmix = raw_mix / (raw_mix.sum(-1, keepdim=True) + 1e-20) * 2.5
        assert torch.allclose(got_rmix, exp_rmix, atol=EXACT, rtol=EXACT)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decode_kernels_compile_for_sm75():
    import triton
    from triton.backends.compiler import GPUTarget

    kerns = decode_kernels._load_kernels()
    cases = [
        (kerns.rms_norm, {"x_ptr": "*fp32", "w_ptr": "*fp32", "out_ptr": "*fp16", "cols": "i32", "eps": "fp32"}, {"HAS_WEIGHT": True, "ROUND_FP16": True, "OUT_FP16": True, "BLOCK_C": 2048}, 4),
        (kerns.rms_norm_pair, {"x_ptr": "*fp32", "m_ptr": "*fp32", "out_ptr": "*fp16", "cols": "i32", "eps": "fp32"}, {"OUT_FP16": True, "BLOCK_C": 2048}, 4),
        (kerns.message_gate_mix, {"x_ptr": "*fp32", "m_ptr": "*fp32", "fg_ptr": "*fp32", "out_ptr": "*fp32", "cols": "i32"}, {"BLOCK_C": 256}, 2),
        (kerns.scale_l2_clip, {"x_ptr": "*fp32", "s_ptr": "*fp32", "out_ptr": "*fp16", "cols": "i32", "scale_rows": "i32", "threshold": "fp32"}, {"HAS_SCALE": True, "ROUND_FP16": True, "OUT_FP16": True, "BLOCK_C": 128}, 2),
        (kerns.short_conv_1tok, {"x_ptr": "*fp32", "buf_ptr": "*fp32", "w_ptr": "*fp32", "out_ptr": "*fp32", "cols": "i32", "stride_wc": "i32", "stride_wt": "i32", "inv_scale": "fp32"}, {"TAPS": 4, "ROUND_FP16": True, "BLOCK_C": 256}, 2),
        (kerns.attn_res_1tok, {"q_ptr": "*fp32", "bs_ptr": "*fp32", "partial_ptr": "*fp32", "out_ptr": "*fp32", "n_block_states": "i32", "hidden": "i32", "eps": "fp32", "inv_sqrt_h": "fp32"}, {"N_QUERIES": 3, "N_POW2": 4, "MAX_S": 16, "BLOCK_H": 512}, 4),
        (kerns.sigmoid_mul, {"x_ptr": "*fp32", "gate_ptr": "*fp32", "out_ptr": "*fp16", "n": "i32"}, {"OUT_FP16": True, "BLOCK_C": 256}, 2),
        (kerns.add_rounded, {"a_ptr": "*fp32", "b_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32"}, {"ROUND_FP16": True, "BLOCK_C": 256}, 2),
        (kerns.route_mix, {"scores_ptr": "*fp32", "chosen_ptr": "*i64", "mix_ptr": "*fp32", "n_experts": "i32", "k": "i32", "route_scale": "fp32"}, {"BLOCK_K": 8}, 1),
    ]
    for fn, sig, consts, nw in cases:
        ptx = triton.compile(
            triton.compiler.ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=GPUTarget("cuda", 75, 32),
            options={"num_warps": nw},
        ).asm["ptx"]
        for forbidden in ("e4m3", "e5m2", "bf16", "mma.", "wgmma"):
            assert forbidden not in ptx, f"sm_75 PTX contained {forbidden!r}"


def test_use_kernel_true_requires_cuda(monkeypatch):
    monkeypatch.setattr(decode_kernels, "USE_KERNEL", True)
    with pytest.raises(RuntimeError, match="require CUDA"):
        decode_kernels.should_use_kernels(torch.zeros(4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decode_kernels_launch_on_tensor_cuda_device(monkeypatch):
    device = torch.device("cuda", 1 if torch.cuda.device_count() >= 2 else 0)
    if torch.cuda.device_count() >= 2:
        torch.cuda.set_device(0)
    h = 96
    x = torch.randn((1, 1, h), device=device)
    m = torch.randn((1, 1, h), device=device)
    w = torch.randn((h,), device=device)
    fg = torch.randn((1, 1, 2 * h), device=device)
    bs = torch.randn((1, 1, 5, h), device=device)
    q = torch.randn((3, h), device=device)
    conv_w = torch.randn((h, 1, 4), device=device)
    buf = torch.randn((1, 3, h), device=device)
    sc_x = torch.randn((1, 1, 4, 24), device=device)
    sc_s = torch.randn((4, 24), device=device)
    scores = torch.sigmoid(torch.randn((1, 16), device=device))
    chosen = torch.tensor([[0, 3, 7, 12]], device=device, dtype=torch.int64)

    real_enter = torch.cuda.device.__enter__
    entered: list[int] = []

    def tracked_enter(self):
        entered.append(self.idx)
        return real_enter(self)

    monkeypatch.setattr(torch.cuda.device, "__enter__", tracked_enter)
    decode_kernels.rms_norm(x, 1e-5, w, out_dtype=torch.float16)
    decode_kernels.rms_norm_pair(x, m, 1e-5, out_dtype=torch.float16)
    decode_kernels.message_gate_mix(x, m, fg)
    decode_kernels.scale_l2_clip(sc_x, 0.8, sc_s, out_dtype=torch.float16)
    assert decode_kernels.short_conv_1tok(x, buf, conv_w, round_dtype=torch.float16) is not None
    assert decode_kernels.attention_residuals_1tok(q, bs, x, layer_mod.ATTENTION_RESIDUAL_EPS) is not None
    decode_kernels.sigmoid_mul(x, m, out_dtype=torch.float16)
    decode_kernels.add_rounded(x, m, torch.float16)
    decode_kernels.route_mix(scores, chosen, 2.5)
    assert entered == [device.index] * 9
