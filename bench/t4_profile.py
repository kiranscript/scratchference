"""Step 1 T4 decode profile (#42): graph-node cost, real-size MoE kernels/tiles, dense GEMV, P2P hops, clocks."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _extra in (ROOT, ROOT / "tests"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import torch

from scratchference import decode_kernels, expert_kernel
from scratchference.experts import E2M1_VALUES, Experts, MXFP8Weight, NVFP4Weight
from scratchference.precision import linear

# Candidate tiles (BLOCK_M, BLOCK_K, num_warps) tested for each expert format.
NVFP4_TILES: tuple[tuple[int, int, int], ...] = (
    (16, 128, 4),
    (8, 128, 4),
    (32, 128, 4),
    (16, 256, 4),
    (8, 256, 4),
    (16, 128, 2),
    (32, 128, 8),
)
MXFP8_TILES: tuple[tuple[int, int, int], ...] = (
    (8, 128, 4),
    (16, 128, 4),
    (4, 128, 4),
    (8, 256, 4),
    (16, 256, 4),
    (8, 128, 2),
    (4, 256, 2),
)
DENSE_SHAPES: tuple[tuple[str, int, int], ...] = (
    ("wq_du_or_gate_2304_3072", 2304, 3072),
    ("wk_or_wv_2304_1024", 2304, 1024),
    ("wr_du_2304_384", 2304, 384),
    ("wo_ud_3072_2304", 3072, 2304),
    ("grouped_qrsg_2304_6552", 2304, 6552),
    ("grouped_local_qkvrsg_2304_8600", 2304, 8600),
    ("unembed_half_2304_100029", 2304, 100029),
    ("unembed_2304_200058", 2304, 200058),
)


def _sync_all() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def _query_nvidia_smi() -> list[dict[str, Any]] | None:
    if not torch.cuda.is_available() or shutil.which("nvidia-smi") is None:
        return None
    fields = [
        "index",
        "name",
        "clocks.gr",
        "clocks.mem",
        "clocks.max.gr",
        "clocks.max.mem",
        "temperature.gpu",
        "power.draw",
    ]
    for reason_field in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join([*fields, reason_field])}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            rows = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < len(fields) + 1:
                    continue
                rows.append({
                    "gpu": int(parts[0]),
                    "name": parts[1],
                    "clock_gr_mhz": parts[2],
                    "clock_mem_mhz": parts[3],
                    "clock_max_gr_mhz": parts[4],
                    "clock_max_mem_mhz": parts[5],
                    "temp_c": parts[6],
                    "power_w": parts[7],
                    "throttle_reasons": ", ".join(parts[8:]),
                })
            return rows
    return None


def _time_cuda_events(fn, *, warmup: int = 8, trials: int = 32) -> dict[str, float]:
    for i in range(warmup):
        fn(i)
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(trials)]
    for i in range(trials):
        starts[i].record()
        fn(i)
        ends[i].record()
    batch_start = torch.cuda.Event(enable_timing=True)
    batch_end = torch.cuda.Event(enable_timing=True)
    batch_start.record()
    for i in range(trials):
        fn(i)
    batch_end.record()
    torch.cuda.synchronize()
    times = sorted(s.elapsed_time(e) for s, e in zip(starts, ends))
    n = len(times)
    return {
        "min_ms": round(times[0], 4),
        "p10_ms": round(times[max(0, n // 10)], 4),
        "median_ms": round(times[n // 2], 4),
        "mean_ms": round(sum(times) / n, 4),
        "batch_mean_ms": round(batch_start.elapsed_time(batch_end) / n, 4),
    }


def _load_profile_triton_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    decode_e4m3, decode_e2m1, current_gemv = expert_kernel._load_kernels()

    @triton.jit
    def _readonly_kernel(
        w_ptr,
        s_ptr,
        chosen_ptr,
        out_ptr,
        rows,
        cols_packed,
        cols_scales,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        grid_m,
        BLOCK_M: tl.constexpr,
        BLOCK_KB: tl.constexpr,
        BLOCK_KS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        slot = tl.program_id(1)
        expert = tl.load(chosen_ptr + slot).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < rows
        w_base = w_ptr + expert * stride_we
        s_base = s_ptr + expert * stride_se

        acc = tl.zeros((BLOCK_M,), dtype=tl.int32)
        for kb in range(0, cols_packed, BLOCK_KB):
            offs_kb = kb + tl.arange(0, BLOCK_KB)
            wb = tl.load(
                w_base + offs_m[:, None] * stride_wr + offs_kb[None, :],
                mask=mask_m[:, None] & (offs_kb[None, :] < cols_packed),
                other=0,
            ).to(tl.int32)
            acc += tl.sum(wb, axis=1)
        for ks in range(0, cols_scales, BLOCK_KS):
            offs_ks = ks + tl.arange(0, BLOCK_KS)
            sb = tl.load(
                s_base + offs_m[:, None] * stride_sr + offs_ks[None, :],
                mask=mask_m[:, None] & (offs_ks[None, :] < cols_scales),
                other=0,
            ).to(tl.int32)
            acc += tl.sum(sb, axis=1)
        tl.store(out_ptr + slot * grid_m + pid_m, tl.sum(acc, axis=0))

    @triton.jit
    def _load_x_old(x_base, offs_k, cols, gate_cap, up_cap, FUSED_ACT: tl.constexpr, ROUND_FP16: tl.constexpr):
        if FUSED_ACT:
            g = tl.load(x_base + 2 * offs_k, mask=offs_k < cols, other=0.0).to(tl.float32)
            u = tl.load(x_base + 2 * offs_k + 1, mask=offs_k < cols, other=0.0).to(tl.float32)
            act = libdevice.tanh(g / gate_cap) * gate_cap * tl.sigmoid(g) * libdevice.tanh(u / up_cap) * up_cap
            return act.to(tl.float16).to(tl.float32) if ROUND_FP16 else act
        return tl.load(x_base + offs_k, mask=offs_k < cols, other=0.0).to(tl.float32)

    @triton.jit
    def _fused_act_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        amax_ptr,
        denom_ptr,
        chosen_ptr,
        mix_ptr,
        out_ptr,
        rows,
        cols,
        cols_packed,
        cols_scales,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        stride_x_slot,
        stride_out_slot,
        gate_cap,
        up_cap,
        IS_NVFP4: tl.constexpr,
        FUSED_ACT: tl.constexpr,
        APPLY_MIX: tl.constexpr,
        ROUND_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        slot = tl.program_id(1)
        expert = tl.load(chosen_ptr + slot).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < rows
        w_base = w_ptr + expert * stride_we
        s_base = s_ptr + expert * stride_se
        x_base = x_ptr + slot * stride_x_slot

        if IS_NVFP4:
            factor = tl.load(amax_ptr + expert).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)
            BLOCK_KB: tl.constexpr = BLOCK_K // 2
            NUM_GROUPS: tl.constexpr = BLOCK_K // 16
            acc = tl.zeros((BLOCK_M, NUM_GROUPS, 8), dtype=tl.float32)
            for k in range(0, cols, BLOCK_K):
                offs_kb = k // 2 + tl.arange(0, BLOCK_KB)
                offs_ks = k // 16 + tl.arange(0, NUM_GROUPS)
                w_bytes = tl.reshape(
                    tl.load(
                        w_base + offs_m[:, None] * stride_wr + offs_kb[None, :],
                        mask=mask_m[:, None] & (offs_kb[None, :] < cols_packed),
                        other=0,
                    ),
                    (BLOCK_M, NUM_GROUPS, 8),
                )
                s_u8 = tl.load(
                    s_base + offs_m[:, None] * stride_sr + offs_ks[None, :],
                    mask=mask_m[:, None] & (offs_ks[None, :] < cols_scales),
                    other=0,
                )
                s_fp32 = decode_e4m3(s_u8)[:, :, None]
                x_1d = _load_x_old(x_base, k + tl.arange(0, BLOCK_K), cols, gate_cap, up_cap, FUSED_ACT, ROUND_FP16)
                xe, xo = tl.split(tl.reshape(x_1d, (BLOCK_KB, 2)))
                w_lo = (decode_e2m1(w_bytes & 0xF) * s_fp32) * factor
                w_hi = (decode_e2m1(w_bytes >> 4) * s_fp32) * factor
                if ROUND_FP16:
                    w_lo = w_lo.to(tl.float16).to(tl.float32)
                    w_hi = w_hi.to(tl.float16).to(tl.float32)
                acc += w_lo * tl.reshape(xe, (1, NUM_GROUPS, 8)) + w_hi * tl.reshape(xo, (1, NUM_GROUPS, 8))
        else:
            NUM_GROUPS: tl.constexpr = BLOCK_K // 32
            offs_g = tl.arange(0, NUM_GROUPS)
            offs_e = tl.arange(0, 32)
            acc = tl.zeros((BLOCK_M, NUM_GROUPS, 32), dtype=tl.float32)
            for k in range(0, cols, BLOCK_K):
                offs_k = k + offs_g[:, None] * 32 + offs_e[None, :]
                offs_ks = k // 32 + offs_g
                w_bytes = tl.load(
                    w_base + offs_m[:, None, None] * stride_wr + offs_k[None, :, :],
                    mask=mask_m[:, None, None] & (offs_k[None, :, :] < cols),
                    other=0,
                )
                s_u8 = tl.load(
                    s_base + offs_m[:, None] * stride_sr + offs_ks[None, :],
                    mask=mask_m[:, None] & (offs_ks[None, :] < cols_scales),
                    other=0,
                )
                s_u32 = s_u8.to(tl.uint32)
                s_fp32 = tl.where(
                    s_u32 == 0,
                    5.877471754111438e-39,
                    (s_u32 << 23).to(tl.float32, bitcast=True),
                )[:, :, None]
                w_val = decode_e4m3(w_bytes) * s_fp32
                if ROUND_FP16:
                    w_val = w_val.to(tl.float16).to(tl.float32)
                x_val = _load_x_old(x_base, offs_k, cols, gate_cap, up_cap, FUSED_ACT, ROUND_FP16)
                acc += w_val * x_val[None, :, :]

        row_sum = tl.sum(tl.sum(acc, axis=2), axis=1)
        if ROUND_FP16:
            row_sum = row_sum.to(tl.float16).to(tl.float32)
        if APPLY_MIX:
            row_sum = row_sum * tl.load(mix_ptr + slot).to(tl.float32)
            tl.store(out_ptr + slot * stride_out_slot + offs_m, row_sum, mask=mask_m)
        else:
            out_val = row_sum.to(tl.float16) if ROUND_FP16 else row_sum
            tl.store(out_ptr + slot * stride_out_slot + offs_m, out_val, mask=mask_m)

    @triton.jit
    def _exp_decode_nibble(code, sf, sf_bits, sf15_bits, is_zero_s):
        c = code.to(tl.uint32) & 0x7
        sign = (code.to(tl.uint32) & 0x8) << 28
        use_15 = (c >= 3) & ((c & 1) != 0)
        base_bits = tl.where(use_15, sf15_bits, sf_bits)
        exp_shift = ((c >> 1) - 1) << 23
        raw = ((base_bits + exp_shift) ^ sign).to(tl.float32, bitcast=True)
        return tl.where((c == 0) | is_zero_s, 0.0, raw)

    @triton.jit
    def _nvfp4_alt_gemv_kernel(
        x_ptr,
        w_ptr,
        s_ptr,
        amax_ptr,
        denom_ptr,
        chosen_ptr,
        mix_ptr,
        out_ptr,
        lut_ptr,
        rows,
        cols,
        cols_packed,
        cols_scales,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        stride_x_slot,
        stride_out_slot,
        gate_cap,
        up_cap,
        VARIANT: tl.constexpr,  # 0=exp_trick, 1=lut256_u32, 2=lut16_f16
        EPILOGUE_ACT: tl.constexpr,
        APPLY_MIX: tl.constexpr,
        ROUND_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        slot = tl.program_id(1)
        expert = tl.load(chosen_ptr + slot).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < rows
        w_base = w_ptr + expert * stride_we
        s_base = s_ptr + expert * stride_se
        x_base = x_ptr + slot * stride_x_slot

        factor = tl.load(amax_ptr + expert).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)
        BLOCK_KB: tl.constexpr = BLOCK_K // 2
        NUM_GROUPS: tl.constexpr = BLOCK_K // 16
        acc = tl.zeros((BLOCK_M, NUM_GROUPS, 8), dtype=tl.float32)

        for k in range(0, cols, BLOCK_K):
            offs_kb = k // 2 + tl.arange(0, BLOCK_KB)
            offs_ks = k // 16 + tl.arange(0, NUM_GROUPS)
            w_bytes = tl.reshape(
                tl.load(
                    w_base + offs_m[:, None] * stride_wr + offs_kb[None, :],
                    mask=mask_m[:, None] & (offs_kb[None, :] < cols_packed),
                    other=0,
                ),
                (BLOCK_M, NUM_GROUPS, 8),
            )
            s_u8 = tl.load(
                s_base + offs_m[:, None] * stride_sr + offs_ks[None, :],
                mask=mask_m[:, None] & (offs_ks[None, :] < cols_scales),
                other=0,
            )
            sf = decode_e4m3(s_u8)[:, :, None] * factor
            x_1d = tl.load(x_base + k + tl.arange(0, BLOCK_K), mask=(k + tl.arange(0, BLOCK_K)) < cols, other=0.0).to(
                tl.float32
            )
            xe, xo = tl.split(tl.reshape(x_1d, (BLOCK_KB, 2)))

            if VARIANT == 0:
                sf15 = sf * 1.5
                sf_bits = sf.to(tl.uint32, bitcast=True)
                sf15_bits = sf15.to(tl.uint32, bitcast=True)
                is_zero_s = sf == 0.0
                w_lo = _exp_decode_nibble(w_bytes & 0xF, sf, sf_bits, sf15_bits, is_zero_s)
                w_hi = _exp_decode_nibble(w_bytes >> 4, sf, sf_bits, sf15_bits, is_zero_s)
            elif VARIANT == 1:
                packed = tl.load(lut_ptr + w_bytes.to(tl.int32))
                w_lo = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sf
                w_hi = (packed >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sf
            else:
                w_lo = tl.load(lut_ptr + (w_bytes & 0xF).to(tl.int32)).to(tl.float32) * sf
                w_hi = tl.load(lut_ptr + (w_bytes >> 4).to(tl.int32)).to(tl.float32) * sf

            if ROUND_FP16:
                w_lo = w_lo.to(tl.float16).to(tl.float32)
                w_hi = w_hi.to(tl.float16).to(tl.float32)
            acc += w_lo * tl.reshape(xe, (1, NUM_GROUPS, 8)) + w_hi * tl.reshape(xo, (1, NUM_GROUPS, 8))

        row_sum = tl.sum(tl.sum(acc, axis=2), axis=1)
        if ROUND_FP16:
            row_sum = row_sum.to(tl.float16).to(tl.float32)
        if EPILOGUE_ACT:
            gate, up = tl.split(tl.reshape(row_sum, (BLOCK_M // 2, 2)))
            act = libdevice.tanh(gate / gate_cap) * gate_cap * tl.sigmoid(gate) * libdevice.tanh(up / up_cap) * up_cap
            offs_a = pid_m * (BLOCK_M // 2) + tl.arange(0, BLOCK_M // 2)
            tl.store(
                out_ptr + slot * stride_out_slot + offs_a,
                act.to(tl.float16) if ROUND_FP16 else act,
                mask=offs_a < rows // 2,
            )
        elif APPLY_MIX:
            row_sum = row_sum * tl.load(mix_ptr + slot).to(tl.float32)
            tl.store(out_ptr + slot * stride_out_slot + offs_m, row_sum, mask=mask_m)
        else:
            out_val = row_sum.to(tl.float16) if ROUND_FP16 else row_sum
            tl.store(out_ptr + slot * stride_out_slot + offs_m, out_val, mask=mask_m)

    return _readonly_kernel, _fused_act_gemv_kernel, current_gemv, _nvfp4_alt_gemv_kernel


def _make_real_nvfp4(experts: int, hidden: int, intermediate: int, device: str) -> tuple[NVFP4Weight, NVFP4Weight]:
    """Build real-size NVFP4 weights directly in packed uint8/FP8 without an FP32 intermediate."""
    gen = torch.Generator(device=device).manual_seed(10)
    w13 = NVFP4Weight(
        torch.randint(0, 256, (experts, 2 * intermediate, hidden // 2), dtype=torch.uint8, device=device, generator=gen),
        torch.randint(0x28, 0x50, (experts, 2 * intermediate, hidden // 16), dtype=torch.uint8, device=device, generator=gen).view(
            torch.float8_e4m3fn
        ),
        100 + 200 * torch.rand(experts, device=device, generator=gen),
        torch.tensor([2688.0], device=device),
    )
    w2 = NVFP4Weight(
        torch.randint(0, 256, (experts, hidden, intermediate // 2), dtype=torch.uint8, device=device, generator=gen),
        torch.randint(0x28, 0x50, (experts, hidden, intermediate // 16), dtype=torch.uint8, device=device, generator=gen).view(
            torch.float8_e4m3fn
        ),
        100 + 200 * torch.rand(experts, device=device, generator=gen),
        torch.tensor([2688.0], device=device),
    )
    return w13, w2


def _make_real_mxfp8(experts: int, hidden: int, intermediate: int, device: str) -> tuple[MXFP8Weight, MXFP8Weight]:
    """Build real-size MXFP8 weights directly in FP8/uint8 without an FP32 intermediate."""
    gen = torch.Generator(device=device).manual_seed(20)

    def make_fp8(shape: tuple[int, ...]) -> torch.Tensor:
        sign = torch.randint(0, 2, shape, dtype=torch.uint8, device=device, generator=gen) << 7
        mag = torch.randint(0x18, 0x38, shape, dtype=torch.uint8, device=device, generator=gen)
        return (sign | mag).view(torch.float8_e4m3fn)

    w13 = MXFP8Weight(
        make_fp8((experts, 2 * intermediate, hidden)),
        torch.randint(118, 126, (experts, 2 * intermediate, hidden // 32), dtype=torch.uint8, device=device, generator=gen),
    )
    w2 = MXFP8Weight(
        make_fp8((experts, hidden, intermediate)),
        torch.randint(118, 126, (experts, hidden, intermediate // 32), dtype=torch.uint8, device=device, generator=gen),
    )
    return w13, w2


def _verify_exhaustive_nvfp4_variants(device: str) -> dict[str, Any]:
    """Exhaustively compare exponent-trick and LUT NVFP4 decode against current decode over 16 codes × 256 scales."""
    import triton
    import triton.language as tl

    decode_e4m3, decode_e2m1, _ = expert_kernel._load_kernels()

    @triton.jit
    def _cmp_kernel(s_ptr, c_ptr, lut256_ptr, lut16_ptr, factor, out_ref, out_exp, out_l256, out_l16, ROUND_FP16: tl.constexpr):
        s_idx = tl.arange(0, 256)[:, None]
        c_idx = tl.arange(0, 16)[None, :]
        s_u8 = tl.load(s_ptr + s_idx)
        c_u8 = tl.load(c_ptr + c_idx)
        s_fp32 = decode_e4m3(s_u8)
        sf = s_fp32 * factor
        sf15 = sf * 1.5
        sf_bits = sf.to(tl.uint32, bitcast=True)
        sf15_bits = sf15.to(tl.uint32, bitcast=True)

        ref = (decode_e2m1(c_u8) * s_fp32) * factor
        c = c_u8.to(tl.uint32) & 0x7
        sign = (c_u8.to(tl.uint32) & 0x8) << 28
        use_15 = (c >= 3) & ((c & 1) != 0)
        base_bits = tl.where(use_15, sf15_bits, sf_bits)
        exp_shift = ((c >> 1) - 1) << 23
        raw = ((base_bits + exp_shift) ^ sign).to(tl.float32, bitcast=True)
        exp_w = tl.where((c == 0) | (sf == 0.0), 0.0, raw)
        exp_w = tl.where((s_u8.to(tl.uint32) & 0x7F) == 0x7F, sf, exp_w)

        packed = tl.load(lut256_ptr + ((c_u8.to(tl.int32) << 4) | c_u8.to(tl.int32)))
        l256_w = (packed & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * sf
        l16_w = tl.load(lut16_ptr + c_u8.to(tl.int32)).to(tl.float32) * sf

        if ROUND_FP16:
            ref = ref.to(tl.float16).to(tl.float32)
            exp_w = exp_w.to(tl.float16).to(tl.float32)
            l256_w = l256_w.to(tl.float16).to(tl.float32)
            l16_w = l16_w.to(tl.float16).to(tl.float32)
        tl.store(out_ref + s_idx * 16 + c_idx, ref)
        tl.store(out_exp + s_idx * 16 + c_idx, exp_w)
        tl.store(out_l256 + s_idx * 16 + c_idx, l256_w)
        tl.store(out_l16 + s_idx * 16 + c_idx, l16_w)

    s_bytes = torch.arange(256, dtype=torch.uint8, device=device)
    c_bytes = torch.arange(16, dtype=torch.uint8, device=device)
    lut16 = torch.tensor(E2M1_VALUES, dtype=torch.float16, device=device)
    lo_vals = lut16[torch.arange(256, device=device) & 0xF].view(torch.uint16).to(torch.int64)
    hi_vals = lut16[torch.arange(256, device=device) >> 4].view(torch.uint16).to(torch.int64)
    lut256_u32 = ((hi_vals << 16) | lo_vals).to(torch.uint32)

    results: dict[str, dict[str, Any]] = {name: {"mismatches": 0, "max_rel": 0.0} for name in ("exp", "lut256_f32", "lut16_f32")}
    for factor in (1.0, 150.0 / 2688.0, 400.0 / 2688.0, 0.1234567):
        outs = [torch.empty((256, 16), dtype=torch.float32, device=device) for _ in range(4)]
        _cmp_kernel[(1,)](s_bytes, c_bytes, lut256_u32, lut16, factor, *outs, ROUND_FP16=True)
        ref = outs[0]
        fin = ~ref.isnan()
        for name, o in zip(("exp", "lut256_f32", "lut16_f32"), outs[1:]):
            assert torch.equal(o.isnan(), ref.isnan())
            results[name]["mismatches"] += int((o[fin] != ref[fin]).sum().item())
            rel = ((o[fin] - ref[fin]).abs() / ref[fin].abs().clamp(min=1e-12)).max().item()
            results[name]["max_rel"] = max(results[name]["max_rel"], rel)
    return results


@torch.inference_mode()
def profile_moe_kernels(
    hidden: int = 2304,
    intermediate: int = 1152,
    num_experts: int = 128,
    top_k: int = 8,
    warmup: int = 8,
    trials: int = 32,
) -> dict[str, Any]:
    """Time real-size W13 and W2 independently on CUDA with rotating expert sets and no FP32 temporary."""
    import triton

    device = "cuda"
    readonly_kernel, fused_act_kernel, current_kernel, alt_kernel = _load_profile_triton_kernels()
    chosen_sets = [torch.randperm(num_experts, device=device)[:top_k].contiguous() for _ in range(16)]
    mix_1d = torch.softmax(torch.randn(top_k, device=device, dtype=torch.float32), dim=-1) * 8.0
    x_hidden = torch.randn(hidden, device=device, dtype=torch.float16)
    w13_raw_out = torch.empty((top_k, 2 * intermediate), device=device, dtype=torch.float16)
    activated = torch.empty((top_k, intermediate), device=device, dtype=torch.float16)
    partial = torch.empty((top_k, hidden), device=device, dtype=torch.float32)

    lut16 = torch.tensor(E2M1_VALUES, dtype=torch.float16, device=device)
    lo_vals = lut16[torch.arange(256, device=device) & 0xF].view(torch.uint16).to(torch.int64)
    hi_vals = lut16[torch.arange(256, device=device) >> 4].view(torch.uint16).to(torch.int64)
    lut256_u32 = ((hi_vals << 16) | lo_vals).to(torch.uint32)

    results: dict[str, Any] = {
        "exhaustive_16x256_check": _verify_exhaustive_nvfp4_variants(device),
        "nvfp4": {},
        "mxfp8": {},
    }

    for fmt, make_fn, tiles in (
        ("nvfp4", _make_real_nvfp4, NVFP4_TILES),
        ("mxfp8", _make_real_mxfp8, MXFP8_TILES),
    ):
        is_nvfp4 = fmt == "nvfp4"
        w13, w2 = make_fn(num_experts, hidden, intermediate, device)
        experts = Experts(w13, w2, torch.float16)

        # Verify USE_KERNEL=True runs cleanly without fallback.
        prev_flag = expert_kernel.USE_KERNEL
        expert_kernel.USE_KERNEL = True
        try:
            out_check = expert_kernel.fused_moe(
                experts, x_hidden.float().unsqueeze(0), chosen_sets[0].unsqueeze(0), mix_1d.unsqueeze(0), 4.0, 25.0
            )
            assert torch.isfinite(out_check).all()
        finally:
            expert_kernel.USE_KERNEL = prev_flag

        def launch_gemv(kern, w_obj, x_in, out_buf, *, epilogue_act=False, fused_act=False, apply_mix=False, round_fp16=True, block_m=16, block_k=128, num_warps=4, stride_x=0, variant=None, lut=None, idx=0):
            w_u8 = w_obj.weight if is_nvfp4 else w_obj.weight.view(torch.uint8)
            s_u8 = w_obj.scale.view(torch.uint8) if is_nvfp4 else w_obj.scale
            rows, cols_packed = w_u8.shape[1], w_u8.shape[2]
            cols = cols_packed * 2 if is_nvfp4 else cols_packed
            amax = w_obj.amax if is_nvfp4 else x_in
            denom = w_obj.outer_scale_denominator if is_nvfp4 else x_in
            chosen = chosen_sets[idx % len(chosen_sets)]
            grid = (triton.cdiv(rows, block_m), top_k)
            common = (
                x_in, w_u8, s_u8, amax, denom, chosen, mix_1d, out_buf,
            )
            tail = (
                rows, cols, cols_packed, s_u8.shape[2],
                w_u8.stride(0), w_u8.stride(1), s_u8.stride(0), s_u8.stride(1),
                stride_x, out_buf.stride(0), 4.0, 25.0,
            )
            if variant is not None:
                kern[grid](
                    *common, lut, *tail,
                    VARIANT=variant, EPILOGUE_ACT=epilogue_act, APPLY_MIX=apply_mix, ROUND_FP16=round_fp16,
                    BLOCK_M=block_m, BLOCK_K=block_k, num_warps=num_warps,
                )
            elif kern is fused_act_kernel:
                kern[grid](
                    *common, *tail,
                    IS_NVFP4=is_nvfp4, FUSED_ACT=fused_act, APPLY_MIX=apply_mix, ROUND_FP16=round_fp16,
                    BLOCK_M=block_m, BLOCK_K=block_k, num_warps=num_warps,
                )
            else:
                kern[grid](
                    *common, *tail,
                    IS_NVFP4=is_nvfp4, EPILOGUE_ACT=epilogue_act, APPLY_MIX=apply_mix, ROUND_FP16=round_fp16,
                    BLOCK_M=block_m, BLOCK_K=block_k, num_warps=num_warps,
                )

        def measure_readonly(w_obj) -> dict[str, Any]:
            w_u8 = w_obj.weight if is_nvfp4 else w_obj.weight.view(torch.uint8)
            s_u8 = w_obj.scale.view(torch.uint8) if is_nvfp4 else w_obj.scale
            rows, cols_packed = w_u8.shape[1], w_u8.shape[2]
            cols_scales = s_u8.shape[2]
            block_m, block_kb, block_ks = 16, 128, 16
            grid_m = triton.cdiv(rows, block_m)
            scratch = torch.empty(top_k * grid_m, device=device, dtype=torch.int32)
            bytes_read = top_k * (rows * cols_packed + rows * cols_scales)
            t = _time_cuda_events(
                lambda i: readonly_kernel[(grid_m, top_k)](
                    w_u8, s_u8, chosen_sets[i % len(chosen_sets)], scratch,
                    rows, cols_packed, cols_scales,
                    w_u8.stride(0), w_u8.stride(1), s_u8.stride(0), s_u8.stride(1), grid_m,
                    BLOCK_M=block_m, BLOCK_KB=block_kb, BLOCK_KS=block_ks, num_warps=4,
                ),
                warmup=warmup,
                trials=trials,
            )
            t["bytes_mb"] = round(bytes_read / 1e6, 3)
            t["gb_s"] = round(bytes_read / (t["min_ms"] * 1e6), 2)
            return t

        ro_w13 = measure_readonly(w13)
        ro_w2 = measure_readonly(w2)

        # Baseline FUSED_ACT (pre-#42)
        base_bm, base_bk, base_nw = (16, 128, 4) if is_nvfp4 else (8, 128, 4)
        base_w13 = _time_cuda_events(
            lambda i: launch_gemv(
                fused_act_kernel, w13, x_hidden, w13_raw_out,
                fused_act=False, apply_mix=False, round_fp16=True,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=0, idx=i,
            ),
            warmup=warmup, trials=trials,
        )
        base_w2 = _time_cuda_events(
            lambda i: launch_gemv(
                fused_act_kernel, w2, w13_raw_out, partial,
                fused_act=True, apply_mix=True, round_fp16=True,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=w13_raw_out.stride(0), idx=i,
            ),
            warmup=warmup, trials=trials,
        )

        # Tile sweep on current EPILOGUE_ACT + precomputed activation
        tile_results = []
        for bm, bk, nw in tiles:
            label = f"m{bm}_k{bk}_w{nw}"
            t_w13 = _time_cuda_events(
                lambda i, bm=bm, bk=bk, nw=nw: launch_gemv(
                    current_kernel, w13, x_hidden, activated,
                    epilogue_act=True, apply_mix=False, round_fp16=True,
                    block_m=bm, block_k=bk, num_warps=nw, stride_x=0, idx=i,
                ),
                warmup=warmup, trials=trials,
            )
            t_w2 = _time_cuda_events(
                lambda i, bm=bm, bk=bk, nw=nw: launch_gemv(
                    current_kernel, w2, activated, partial,
                    epilogue_act=False, apply_mix=True, round_fp16=True,
                    block_m=bm, block_k=bk, num_warps=nw, stride_x=activated.stride(0), idx=i,
                ),
                warmup=warmup, trials=trials,
            )
            tile_results.append({
                "tile": label,
                "block_m": bm,
                "block_k": bk,
                "num_warps": nw,
                "w13": t_w13,
                "w2": t_w2,
                "total_min_ms": round(t_w13["min_ms"] + t_w2["min_ms"], 4),
            })

        # Sensitivity probe: ROUND_FP16=False on baseline tile
        no_round_w13 = _time_cuda_events(
            lambda i: launch_gemv(
                current_kernel, w13, x_hidden, activated,
                epilogue_act=True, apply_mix=False, round_fp16=False,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=0, idx=i,
            ),
            warmup=warmup, trials=trials,
        )
        no_round_w2 = _time_cuda_events(
            lambda i: launch_gemv(
                current_kernel, w2, activated, partial,
                epilogue_act=False, apply_mix=True, round_fp16=False,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=activated.stride(0), idx=i,
            ),
            warmup=warmup, trials=trials,
        )

        fmt_entry: dict[str, Any] = {
            "readonly": {"w13": ro_w13, "w2": ro_w2, "total_min_ms": round(ro_w13["min_ms"] + ro_w2["min_ms"], 4)},
            "baseline_fused_act": {
                "tile": f"m{base_bm}_k{base_bk}_w{base_nw}",
                "w13": base_w13,
                "w2": base_w2,
                "total_min_ms": round(base_w13["min_ms"] + base_w2["min_ms"], 4),
            },
            "epilogue_tiles": tile_results,
            "round_fp16_false_probe": {
                "tile": f"m{base_bm}_k{base_bk}_w{base_nw}",
                "w13": no_round_w13,
                "w2": no_round_w2,
                "total_min_ms": round(no_round_w13["min_ms"] + no_round_w2["min_ms"], 4),
            },
        }

        if is_nvfp4:
            # Verify Step 5 A/B variants match current_kernel on real-size W13 and W2 before timing.
            ref_act = torch.empty_like(activated)
            ref_part = torch.empty_like(partial)
            launch_gemv(
                current_kernel, w13, x_hidden, ref_act,
                epilogue_act=True, apply_mix=False, round_fp16=True,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=0, idx=0,
            )
            launch_gemv(
                current_kernel, w2, ref_act, ref_part,
                epilogue_act=False, apply_mix=True, round_fp16=True,
                block_m=base_bm, block_k=base_bk, num_warps=base_nw, stride_x=ref_act.stride(0), idx=0,
            )

            best_tile = min(tile_results, key=lambda r: r["total_min_ms"])
            ab_tiles = [(base_bm, base_bk, base_nw, f"m{base_bm}_k{base_bk}_w{base_nw}")]
            if (best_tile["block_m"], best_tile["block_k"], best_tile["num_warps"]) != (base_bm, base_bk, base_nw):
                ab_tiles.append((best_tile["block_m"], best_tile["block_k"], best_tile["num_warps"], best_tile["tile"]))

            ab_variants = {}
            for v_name, v_id, lut in (("exp_trick", 0, lut16), ("lut256_f32", 1, lut256_u32), ("lut16_f32", 2, lut16)):
                per_tile = []
                for bm, bk, nw, t_label in ab_tiles:
                    launch_gemv(
                        alt_kernel, w13, x_hidden, activated,
                        epilogue_act=True, apply_mix=False, round_fp16=True,
                        block_m=bm, block_k=bk, num_warps=nw, stride_x=0, variant=v_id, lut=lut, idx=0,
                    )
                    launch_gemv(
                        alt_kernel, w2, activated, partial,
                        epilogue_act=False, apply_mix=True, round_fp16=True,
                        block_m=bm, block_k=bk, num_warps=nw, stride_x=activated.stride(0), variant=v_id, lut=lut, idx=0,
                    )
                    w13_rel = ((activated - ref_act).norm() / ref_act.norm().clamp(min=1e-6)).item()
                    w2_rel = ((partial - ref_part).norm() / ref_part.norm().clamp(min=1e-6)).item()
                    assert w13_rel < 1e-4 and w2_rel < 1e-4, (v_name, t_label, w13_rel, w2_rel)

                    v_w13 = _time_cuda_events(
                        lambda i, bm=bm, bk=bk, nw=nw, v_id=v_id, lut=lut: launch_gemv(
                            alt_kernel, w13, x_hidden, activated,
                            epilogue_act=True, apply_mix=False, round_fp16=True,
                            block_m=bm, block_k=bk, num_warps=nw, stride_x=0, variant=v_id, lut=lut, idx=i,
                        ),
                        warmup=warmup, trials=trials,
                    )
                    v_w2 = _time_cuda_events(
                        lambda i, bm=bm, bk=bk, nw=nw, v_id=v_id, lut=lut: launch_gemv(
                            alt_kernel, w2, activated, partial,
                            epilogue_act=False, apply_mix=True, round_fp16=True,
                            block_m=bm, block_k=bk, num_warps=nw, stride_x=activated.stride(0), variant=v_id, lut=lut, idx=i,
                        ),
                        warmup=warmup, trials=trials,
                    )
                    per_tile.append({
                        "tile": t_label,
                        "w13": v_w13,
                        "w2": v_w2,
                        "total_min_ms": round(v_w13["min_ms"] + v_w2["min_ms"], 4),
                        "w13_rel_l2": round(w13_rel, 8),
                        "w2_rel_l2": round(w2_rel, 8),
                    })
                ab_variants[v_name] = per_tile

            # Also sweep our Step 5 u64_lut64 kernel across candidate tiles on T4.
            _, u64_kernel = expert_kernel._load_nvfp4_u64_kernel()
            w13_u64, w2_u64 = w13.weight.view(torch.uint64), w2.weight.view(torch.uint64)
            w13_s, w2_s = w13.scale.view(torch.uint8), w2.scale.view(torch.uint8)
            x_u64 = x_hidden.view(torch.uint64)
            act_u64 = activated.view(torch.uint64)
            u64_tiles = []
            for bm, bk, nw in ((32, 128, 2), (32, 128, 4), (16, 128, 4), (16, 128, 2)):
                def _run_u64_13(i, bm=bm, bk=bk, nw=nw):
                    c = chosen_sets[i % len(chosen_sets)]
                    u64_kernel[(triton.cdiv(2 * intermediate, bm), top_k)](
                        x_u64, w13_u64, w13_s, w13.amax, w13.outer_scale_denominator,
                        c, mix_1d, activated, 2 * intermediate, w13_s.shape[2],
                        w13_u64.stride(0), w13_u64.stride(1), w13_s.stride(0), w13_s.stride(1),
                        0, activated.stride(0), 4.0, 25.0,
                        EPILOGUE_ACT=True, APPLY_MIX=False, BLOCK_M=bm, BLOCK_K=bk, num_warps=nw,
                    )
                def _run_u64_2(i, bm=bm, bk=bk, nw=nw):
                    c = chosen_sets[i % len(chosen_sets)]
                    u64_kernel[(triton.cdiv(hidden, bm), top_k)](
                        act_u64, w2_u64, w2_s, w2.amax, w2.outer_scale_denominator,
                        c, mix_1d, partial, hidden, w2_s.shape[2],
                        w2_u64.stride(0), w2_u64.stride(1), w2_s.stride(0), w2_s.stride(1),
                        act_u64.stride(0), partial.stride(0), 4.0, 25.0,
                        EPILOGUE_ACT=False, APPLY_MIX=True, BLOCK_M=bm, BLOCK_K=bk, num_warps=nw,
                    )
                _run_u64_13(0)
                _run_u64_2(0)
                w13_rel = ((activated - ref_act).norm() / ref_act.norm().clamp(min=1e-6)).item()
                w2_rel = ((partial - ref_part).norm() / ref_part.norm().clamp(min=1e-6)).item()
                assert w13_rel < 1e-4 and w2_rel < 1e-4, ("u64_lut64", bm, bk, nw, w13_rel, w2_rel)
                u13 = _time_cuda_events(_run_u64_13, warmup=warmup, trials=trials)
                u2 = _time_cuda_events(_run_u64_2, warmup=warmup, trials=trials)
                u64_tiles.append({
                    "tile": f"m{bm}_k{bk}_w{nw}",
                    "block_m": bm,
                    "block_k": bk,
                    "num_warps": nw,
                    "w13": u13,
                    "w2": u2,
                    "total_min_ms": round(u13["min_ms"] + u2["min_ms"], 4),
                    "w13_rel_l2": round(w13_rel, 8),
                    "w2_rel_l2": round(w2_rel, 8),
                })
            ab_variants["u64_lut64"] = u64_tiles
            fmt_entry["nvfp4_decode_ab"] = ab_variants

        results[fmt] = fmt_entry
        del w13, w2, experts
        torch.cuda.empty_cache()

    return results


@torch.inference_mode()
def profile_dense_gemv(warmup: int = 8, trials: int = 40) -> dict[str, Any]:
    """Time real-size dense matrix-vector shapes in FP16 (`linear` and raw `x @ w.T`)."""
    device = "cuda"
    results = {}
    for label, in_dim, out_dim in DENSE_SHAPES:
        weight_bytes = in_dim * out_dim * 2
        copies = 1 if weight_bytes >= 32_000_000 else 4
        weights = [(torch.randn(out_dim, in_dim, device=device) * 0.02).to(torch.float16) for _ in range(copies)]
        x_fp32 = torch.randn(1, 1, in_dim, device=device, dtype=torch.float32)
        x_fp16 = x_fp32.to(torch.float16)

        t_linear = _time_cuda_events(
            lambda i, weights=weights: linear(x_fp32, weights[i % len(weights)]), warmup=warmup, trials=trials
        )
        t_matmul = _time_cuda_events(
            lambda i, weights=weights: x_fp16 @ weights[i % len(weights)].T, warmup=warmup, trials=trials
        )
        t_linear["bytes_mb"] = round(weight_bytes / 1e6, 3)
        t_linear["gb_s"] = round(weight_bytes / (t_linear["min_ms"] * 1e6), 2)
        t_matmul["bytes_mb"] = round(weight_bytes / 1e6, 3)
        t_matmul["gb_s"] = round(weight_bytes / (t_matmul["min_ms"] * 1e6), 2)
        results[label] = {"in_dim": in_dim, "out_dim": out_dim, "linear": t_linear, "fp16_matmul": t_matmul}
        del weights
        torch.cuda.empty_cache()

    if torch.cuda.device_count() >= 2:
        half = 100029
        w0 = (torch.randn(half, 2304, device="cuda:0") * 0.02).to(torch.float16)
        w1 = (torch.randn(half, 2304, device="cuda:1") * 0.02).to(torch.float16)
        x1 = torch.randn(1, 1, 2304, device="cuda:1", dtype=torch.float16)
        x0_buf = torch.empty_like(x1, device="cuda:0")
        gather_buf = torch.empty((1, 1, 2 * half), device="cuda:1", dtype=torch.float16)
        s0, s1 = torch.cuda.Stream(device="cuda:0"), torch.cuda.Stream(device="cuda:1")
        for _ in range(warmup):
            x0_buf.copy_(x1)
            e0 = torch.cuda.Event()
            with torch.cuda.stream(s0):
                y0 = x0_buf @ w0.T
                e0.record(s0)
            with torch.cuda.stream(s1):
                gather_buf[..., half:].copy_(x1 @ w1.T)
                s1.wait_event(e0)
                gather_buf[..., :half].copy_(y0)
                out_f32 = gather_buf.float()
        _sync_all()
        times_split = []
        for _ in range(trials):
            t0 = time.perf_counter()
            x0_buf.copy_(x1)
            e0 = torch.cuda.Event()
            with torch.cuda.stream(s0):
                y0 = x0_buf @ w0.T
                e0.record(s0)
            with torch.cuda.stream(s1):
                gather_buf[..., half:].copy_(x1 @ w1.T)
                s1.wait_event(e0)
                gather_buf[..., :half].copy_(y0)
                out_f32 = gather_buf.float()
            torch.cuda.synchronize(1)
            times_split.append((time.perf_counter() - t0) * 1e3)
        times_split.sort()
        results["split_unembed_2gpu"] = {
            "min_ms": round(times_split[0], 4),
            "median_ms": round(times_split[len(times_split) // 2], 4),
        }
        del w0, w1, x1, x0_buf, gather_buf
        torch.cuda.empty_cache()

    return results


@contextlib.contextmanager
def _decode_kernels(use: bool | None):
    previous, decode_kernels.USE_KERNEL = decode_kernels.USE_KERNEL, use
    try:
        yield
    finally:
        decode_kernels.USE_KERNEL = previous


def _build_tiny_model(device0: str, device1: str, compute_dtype: torch.dtype):
    import sys
    import tempfile

    root = Path(__file__).resolve().parent.parent
    for extra in (root, root / "tests"):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    import dataclasses
    import tiny
    from scratchference.loading import Placement, load_model
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

    structure = dict(
        num_hidden_layers=24,
        loop_layer_index_start=6,
        loop_layer_index_end=18,
        n_layers_per_attn_res_block=6,
        global_layers=(5, 11, 17, 23),
        num_experts_per_tok=8,
        sliding_window_size=1024,
        hidden_size=64,
        log_scaling_n_floor=8192,
    )
    shared = tiny.SHARED | structure | {"moe_intermediate_size": 32}
    gl = shared.pop("global_layers")
    rc = Inkling2LoopTextConfig(
        num_attention_heads=tiny.HEADS,
        num_key_value_heads=tiny.KV_HEADS,
        swa_num_attention_heads=tiny.HEADS,
        swa_num_key_value_heads=tiny.KV_HEADS,
        swa_head_dim=shared["head_dim"],
        layer_types=["hybrid" if i in gl else "hybrid_sliding" for i in range(24)],
        vocab_size=64,
        rel_extent=6,
        n_routed_experts=128,
        loop_gate_rank=4,
        initializer_range=0.2,
        **shared,
    )
    torch.manual_seed(0)
    ref = Inkling2LoopForCausalLM(rc).eval()
    cfg = dataclasses.replace(tiny.engine_config(**structure), eos_token_id=-1)
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        (d / "plain").mkdir()
        (d / "q").mkdir()
        plain = tiny.save_checkpoint(ref, d / "plain")
        ckpt = tiny.save_quantized_checkpoint(plain, d / "q", first_mxfp8_layer=20)
        model = load_model(ckpt, cfg, Placement(device0, device1, split=13, compute_dtype=compute_dtype))
    del ref
    prompt_ids = torch.randint(0, tiny.UNPADDED_VOCAB_SIZE, (1, 100))[0].tolist()
    return cfg, model, prompt_ids


@torch.inference_mode()
def profile_tiny_graph_nodes(device: str, replay_iters: int = 40) -> dict[str, Any]:
    """Measure tiny-width full step under CUDA graph replay (node count and µs/node), with and without the decode kernels."""
    from gpu_run.decode import profile_call
    from scratchference.cache import Cache
    from scratchference.generation import Sampling, decode_step, sample
    from scratchference.model import prefill

    compute_dtype = torch.float16 if device == "cuda" else torch.float32
    cfg, model, prompt_ids = _build_tiny_model(device, device, compute_dtype)
    greedy = Sampling(temperature=0)
    out = {}
    for variant, use_kernels in (("decode_kernels_off", False), ("current", None)):
        if hasattr(model, "_decode_graph"):
            delattr(model, "_decode_graph")
        with _decode_kernels(use_kernels):
            cache = Cache(cfg)
            first_logits = prefill(cfg, model, torch.tensor([prompt_ids], device=model.embedding.device), cache)
            next_id = sample(first_logits[0, -1], greedy)
            token_buf = torch.empty((1, 1), dtype=torch.long, device=model.embedding.device)

            def step() -> int:
                nonlocal next_id
                next_id = decode_step(cfg, model, cache, token_buf, next_id, greedy)
                return next_id

            # First step captures bucket 128; warmup 2nd replay step before timing.
            prof = profile_call(step, device, warmup=2, iters=replay_iters if device == "cuda" else 2)
            if device == "cuda" and prof["gpu_kernels"] > 0:
                times = []
                for _ in range(replay_iters):
                    t0 = time.perf_counter()
                    step()
                    _sync_all()
                    times.append((time.perf_counter() - t0) * 1e3)
                times.sort()
                prof["replay_min_ms"] = round(times[0], 4)
                prof["replay_median_ms"] = round(times[len(times) // 2], 4)
                prof["us_per_node_wall"] = round(prof["wall_ms"] * 1000 / prof["gpu_kernels"], 4)
                prof["us_per_node_min"] = round(prof["replay_min_ms"] * 1000 / prof["gpu_kernels"], 4)
                prof["us_per_node_busy"] = round(prof["gpu_busy_ms"] * 1000 / prof["gpu_kernels"], 4)
            out[variant] = prof
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    if device == "cuda" and torch.cuda.device_count() >= 2:
        cfg2, model2, prompt2 = _build_tiny_model("cuda:0", "cuda:1", torch.float16)
        cache2 = Cache(cfg2)
        first_logits = prefill(cfg2, model2, torch.tensor([prompt2], device=model2.embedding.device), cache2)
        next_id2 = sample(first_logits[0, -1], greedy)
        token_buf2 = torch.empty((1, 1), dtype=torch.long, device=model2.embedding.device)

        def step2() -> int:
            nonlocal next_id2
            next_id2 = decode_step(cfg2, model2, cache2, token_buf2, next_id2, greedy)
            return next_id2

        prof2 = profile_call(step2, "cuda", warmup=2, iters=replay_iters)
        times2 = []
        for _ in range(replay_iters):
            t0 = time.perf_counter()
            step2()
            _sync_all()
            times2.append((time.perf_counter() - t0) * 1e3)
        times2.sort()
        prof2["replay_min_ms"] = round(times2[0], 4)
        prof2["replay_median_ms"] = round(times2[len(times2) // 2], 4)
        out["current_2gpu_split13"] = prof2
        del model2
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def profile_interconnect(trials: int = 40) -> dict[str, Any]:
    """Measure P2P availability and cuda:0 -> cuda:1 hop latency across T4 pairs."""
    count = torch.cuda.device_count()
    if count < 2:
        return {"gpu_count": count, "note": "requires >= 2 CUDA devices"}
    p2p_01 = torch.cuda.can_device_access_peer(0, 1)
    p2p_10 = torch.cuda.can_device_access_peer(1, 0)

    def measure_copy(shape: tuple[int, ...], dtype: torch.dtype) -> dict[str, float]:
        src = torch.randn(shape, device="cuda:0", dtype=dtype)
        dst = torch.empty(shape, device="cuda:1", dtype=dtype)
        for _ in range(10):
            dst.copy_(src)
        _sync_all()
        times_ms = []
        for _ in range(trials):
            t0 = time.perf_counter()
            dst.copy_(src)
            torch.cuda.synchronize(1)
            times_ms.append((time.perf_counter() - t0) * 1e3)
        times_ms.sort()
        return {"min_ms": round(times_ms[0], 4), "median_ms": round(times_ms[len(times_ms) // 2], 4)}

    return {
        "gpu_count": count,
        "can_access_peer_0_to_1": p2p_01,
        "can_access_peer_1_to_0": p2p_10,
        "copy_state_1x1x2304_fp32": measure_copy((1, 1, 2304), torch.float32),
        "copy_state_1x1x3x2304_fp32": measure_copy((1, 1, 3, 2304), torch.float32),
        "copy_state_1x1x5x2304_fp32": measure_copy((1, 1, 5, 2304), torch.float32),
    }


def run_t4_profile(device: str, *, quick: bool = False) -> dict[str, Any]:
    """Run all Step 1 measurements on `device` and return a JSON-serializable report."""
    triton_version = None
    try:
        import triton

        triton_version = triton.__version__
    except ImportError:
        pass

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton_version if device == "cuda" else None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if device == "cuda" else ["cpu"],
    }
    report: dict[str, Any] = {"environment": env, "clocks": {}}
    if device != "cuda":
        report["tiny_graph_nodes"] = profile_tiny_graph_nodes("cpu", replay_iters=2)
        return report

    from bench.decode import benchmark_dense_layers

    report["clocks"]["start"] = _query_nvidia_smi()
    report["interconnect"] = profile_interconnect(trials=10 if quick else 40)
    report["tiny_graph_nodes"] = profile_tiny_graph_nodes("cuda", replay_iters=10 if quick else 40)
    report["dense_layer_1k"] = benchmark_dense_layers("cuda", torch.float16, iters=10 if quick else 30)
    report["clocks"]["after_tiny_step"] = _query_nvidia_smi()
    report["moe_kernels"] = profile_moe_kernels(
        hidden=2304 if not quick else 256,
        intermediate=1152 if not quick else 128,
        num_experts=128 if not quick else 16,
        top_k=8 if not quick else 4,
        warmup=3 if quick else 8,
        trials=6 if quick else 32,
    )
    report["clocks"]["after_moe"] = _query_nvidia_smi()
    report["dense_gemv"] = profile_dense_gemv(warmup=3 if quick else 8, trials=6 if quick else 40)
    report["clocks"]["end"] = _query_nvidia_smi()
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--quick", action="store_true", help="small sanity-check sizes")
    parser.add_argument("--json", type=Path, default=None, help="write JSON report to PATH")
    args = parser.parse_args(argv)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    report = run_t4_profile(device, quick=args.quick)
    print(json.dumps(report, indent=2))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
