"""Fused Triton MoE kernels for packed NVFP4 and MXFP8 expert weights, with lazy Triton import."""

import functools
import importlib.util

import torch
from torch import Tensor

from scratchference.experts import Experts, MXFP8Weight, NVFP4Weight

# Override for tests: None selects automatically (CUDA + quantized weights + Triton), False forces the PyTorch
# fallback, and True requires the Triton kernel.
USE_KERNEL: bool | None = None
_kernel_failed = False

# Rows per program, columns per step and warps, for each weight format (chosen from T4 profile).
TILES = {"nvfp4": (32, 128, 4), "nvfp4_fallback": (16, 128, 4), "mxfp8": (16, 128, 4)}


def _is_quantized(experts: Experts) -> bool:
    return isinstance(experts.w13, (NVFP4Weight, MXFP8Weight)) and isinstance(experts.w2, (NVFP4Weight, MXFP8Weight))


@functools.lru_cache(maxsize=1)
def _triton_available() -> bool:
    if importlib.util.find_spec("triton") is None:
        return False
    try:
        import triton  # noqa: F401
        import triton.language  # noqa: F401
        from triton.language.extra import libdevice  # noqa: F401
    except Exception:
        return False
    return True


def _mark_kernel_failed() -> None:
    global _kernel_failed
    _kernel_failed = True


def should_use_kernel(experts: Experts, x: Tensor) -> bool:
    """Whether the Triton expert kernel should run for `experts` and `x`."""
    if USE_KERNEL is False:
        return False
    supported = x.is_cuda and _is_quantized(experts) and experts.dtype in (torch.float16, torch.float32)
    if USE_KERNEL is True:
        if not supported:
            raise RuntimeError("Triton expert kernel requires CUDA, NVFP4/MXFP8 experts, and FP16/FP32 dtype")
        if not _triton_available():
            raise RuntimeError("Triton expert kernel requested, but triton with libdevice is unavailable")
        return True
    if not supported or _kernel_failed:
        return False
    return _triton_available()


@functools.lru_cache(maxsize=1)
def _load_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    # Decode E2M1 and E4M3 with bit operations so sm_75 (T4, no native FP8) compiles and runs identically.
    @triton.jit
    def _decode_e2m1(code):
        c = code.to(tl.uint32) & 0x7
        mag = tl.where(
            c >= 2,
            (((126 + (c >> 1)) << 23) | ((c & 1) << 22)).to(tl.float32, bitcast=True),
            c.to(tl.float32) * 0.5,
        )
        return tl.where((code & 0x8) != 0, -mag, mag)

    @triton.jit
    def _decode_e4m3(byte):
        b = byte.to(tl.uint32)
        sign = (b & 0x80) << 24
        em = b & 0x7F
        exp = em >> 3
        mant = em & 0x7
        sub_bits = (mant.to(tl.float32) * (1.0 / 512.0)).to(tl.uint32, bitcast=True) | sign
        normal_bits = sign | ((exp + 120) << 23) | (mant << 20)
        bits = tl.where(exp == 0, sub_bits, tl.where(em == 0x7F, 0x7FC00000, normal_bits))
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _load_x(x_base, offs_k, cols):
        return tl.load(x_base + offs_k, mask=offs_k < cols, other=0.0).to(tl.float32)

    @triton.jit
    def _gemv_kernel(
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
                s_fp32 = _decode_e4m3(s_u8)[:, :, None]
                x_1d = _load_x(x_base, k + tl.arange(0, BLOCK_K), cols)
                xe, xo = tl.split(tl.reshape(x_1d, (BLOCK_KB, 2)))
                w_lo = (_decode_e2m1(w_bytes & 0xF) * s_fp32) * factor
                w_hi = (_decode_e2m1(w_bytes >> 4) * s_fp32) * factor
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
                w_val = _decode_e4m3(w_bytes) * s_fp32
                if ROUND_FP16:
                    w_val = w_val.to(tl.float16).to(tl.float32)
                x_val = _load_x(x_base, offs_k, cols)
                acc += w_val * x_val[None, :, :]

        row_sum = tl.sum(tl.sum(acc, axis=2), axis=1)
        if ROUND_FP16:
            row_sum = row_sum.to(tl.float16).to(tl.float32)
        if EPILOGUE_ACT:
            # The gate and up rows are interleaved, so a tile of rows holds whole pairs: store their activation.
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

    return _decode_e4m3, _decode_e2m1, _gemv_kernel


@functools.lru_cache(maxsize=1)
def _load_nvfp4_u64_kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    decode_e4m3, _, _ = _load_kernels()

    @triton.jit
    def _decode_e2m1_lut64(code_u32):
        # High bytes of FP16 E2M1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6] little-endian in a 64-bit register.
        lut: tl.constexpr = 0x464442403E3C3800
        hi_byte = ((lut >> ((code_u32 & 0x7).to(tl.uint64) * 8)) & 0xFF).to(tl.uint32)
        fp16_bits = ((hi_byte << 8) | ((code_u32 & 0x8) << 12)).to(tl.uint16)
        return fp16_bits.to(tl.float16, bitcast=True).to(tl.float32)

    @triton.jit
    def _gemv_nvfp4_u64_kernel(
        x_u64_ptr,
        w_u64_ptr,
        s_ptr,
        amax_ptr,
        denom_ptr,
        chosen_ptr,
        mix_ptr,
        out_ptr,
        rows,
        cols_scales,
        stride_we,
        stride_wr,
        stride_se,
        stride_sr,
        stride_x_slot_u64,
        stride_out_slot,
        gate_cap,
        up_cap,
        EPILOGUE_ACT: tl.constexpr,
        APPLY_MIX: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        slot = tl.program_id(1)
        expert = tl.load(chosen_ptr + slot).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < rows

        w_base = w_u64_ptr + expert * stride_we
        s_base = s_ptr + expert * stride_se
        x_base = x_u64_ptr + slot * stride_x_slot_u64
        factor = tl.load(amax_ptr + expert).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)

        NUM_GROUPS: tl.constexpr = BLOCK_K // 16
        acc = tl.zeros((BLOCK_M, NUM_GROUPS), dtype=tl.float32)
        g_idx = tl.arange(0, NUM_GROUPS)

        for kg in range(0, cols_scales, NUM_GROUPS):
            offs_kg = kg + g_idx
            mask_kg = offs_kg < cols_scales
            w64 = tl.load(
                w_base + offs_m[:, None] * stride_wr + offs_kg[None, :],
                mask=mask_m[:, None] & mask_kg[None, :],
                other=0,
            )
            s_u8 = tl.load(
                s_base + offs_m[:, None] * stride_sr + offs_kg[None, :],
                mask=mask_m[:, None] & mask_kg[None, :],
                other=0,
            )
            s_fp32 = decode_e4m3(s_u8)
            for j in tl.static_range(4):
                x64 = tl.load(x_base + offs_kg * 4 + j, mask=mask_kg, other=0)[None, :]
                w16 = (w64 >> (j * 16)) & 0xFFFF
                x0 = (x64 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x1 = ((x64 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x2 = ((x64 >> 32) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                x3 = ((x64 >> 48) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                w0 = ((_decode_e2m1_lut64((w16 & 0xF).to(tl.uint32)) * s_fp32) * factor).to(tl.float16).to(tl.float32)
                w1 = ((_decode_e2m1_lut64(((w16 >> 4) & 0xF).to(tl.uint32)) * s_fp32) * factor).to(tl.float16).to(tl.float32)
                w2 = ((_decode_e2m1_lut64(((w16 >> 8) & 0xF).to(tl.uint32)) * s_fp32) * factor).to(tl.float16).to(tl.float32)
                w3 = ((_decode_e2m1_lut64(((w16 >> 12) & 0xF).to(tl.uint32)) * s_fp32) * factor).to(tl.float16).to(tl.float32)
                acc += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3

        row_sum = tl.sum(acc, axis=1).to(tl.float16).to(tl.float32)
        if EPILOGUE_ACT:
            # The gate and up rows are interleaved, so a tile of rows holds whole pairs: store their activation.
            gate, up = tl.split(tl.reshape(row_sum, (BLOCK_M // 2, 2)))
            act = libdevice.tanh(gate / gate_cap) * gate_cap * tl.sigmoid(gate) * libdevice.tanh(up / up_cap) * up_cap
            offs_a = pid_m * (BLOCK_M // 2) + tl.arange(0, BLOCK_M // 2)
            tl.store(out_ptr + slot * stride_out_slot + offs_a, act.to(tl.float16), mask=offs_a < rows // 2)
        elif APPLY_MIX:
            row_sum = row_sum * tl.load(mix_ptr + slot).to(tl.float32)
            tl.store(out_ptr + slot * stride_out_slot + offs_m, row_sum, mask=mask_m)
        else:
            tl.store(out_ptr + slot * stride_out_slot + offs_m, row_sum.to(tl.float16), mask=mask_m)

    return _decode_e2m1_lut64, _gemv_nvfp4_u64_kernel


def _launch_gemv(
    gemv_kernel,
    gemv_nvfp4_u64_kernel,
    weight: NVFP4Weight | MXFP8Weight,
    x_in: Tensor,
    chosen_1d: Tensor,
    mix_1d: Tensor,
    out: Tensor,
    gate_cap: float,
    up_cap: float,
    *,
    epilogue_act: bool,
    apply_mix: bool,
    round_fp16: bool,
    stride_x: int = 0,
) -> None:
    import triton

    is_nvfp4 = isinstance(weight, NVFP4Weight)
    w_u8 = weight.weight if is_nvfp4 else weight.weight.view(torch.uint8)
    s_u8 = weight.scale.view(torch.uint8) if is_nvfp4 else weight.scale
    rows, cols_packed = w_u8.shape[1], w_u8.shape[2]
    cols = cols_packed * 2 if is_nvfp4 else cols_packed
    amax = weight.amax if is_nvfp4 else x_in
    denom = weight.outer_scale_denominator if is_nvfp4 else x_in

    with torch.cuda.device(x_in.device):
        if (
            is_nvfp4
            and round_fp16
            and gemv_nvfp4_u64_kernel is not None
            and cols % 16 == 0
            and stride_x % 4 == 0
            and w_u8.stride(0) % 8 == 0
            and w_u8.stride(1) % 8 == 0
            and x_in.data_ptr() % 8 == 0
            and w_u8.data_ptr() % 8 == 0
        ):
            w_u64 = w_u8.view(torch.uint64)
            x_u64 = x_in.view(torch.uint64)
            BLOCK_M, BLOCK_K, num_warps = TILES["nvfp4"]
            gemv_nvfp4_u64_kernel[(triton.cdiv(rows, BLOCK_M), chosen_1d.shape[0])](
                x_u64,
                w_u64,
                s_u8,
                amax,
                denom,
                chosen_1d,
                mix_1d,
                out,
                rows,
                s_u8.shape[2],
                w_u64.stride(0),
                w_u64.stride(1),
                s_u8.stride(0),
                s_u8.stride(1),
                stride_x // 4,
                out.stride(0),
                gate_cap,
                up_cap,
                EPILOGUE_ACT=epilogue_act,
                APPLY_MIX=apply_mix,
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                num_warps=num_warps,
            )
            return

        BLOCK_M, BLOCK_K, num_warps = TILES["nvfp4_fallback" if is_nvfp4 else "mxfp8"]
        gemv_kernel[(triton.cdiv(rows, BLOCK_M), chosen_1d.shape[0])](
            x_in,
            w_u8,
            s_u8,
            amax,
            denom,
            chosen_1d,
            mix_1d,
            out,
            rows,
            cols,
            cols_packed,
            s_u8.shape[2],
            w_u8.stride(0),
            w_u8.stride(1),
            s_u8.stride(0),
            s_u8.stride(1),
            stride_x,
            out.stride(0),
            gate_cap,
            up_cap,
            IS_NVFP4=is_nvfp4,
            EPILOGUE_ACT=epilogue_act,
            APPLY_MIX=apply_mix,
            ROUND_FP16=round_fp16,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=num_warps,
        )


def fused_moe(
    experts: Experts,
    x: Tensor,
    chosen: Tensor,
    mix: Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> Tensor:
    """Fused 1-token MoE over packed NVFP4/MXFP8 weights using device-side `chosen` indices."""
    if x.shape[0] == 0:
        return torch.empty_like(x, dtype=torch.float32)
    if x.shape[0] != 1:
        return torch.cat(
            [
                fused_moe(experts, x[i : i + 1], chosen[i : i + 1], mix[i : i + 1], gate_softcap, up_softcap)
                for i in range(x.shape[0])
            ],
            dim=0,
        )

    _, _, gemv_kernel = _load_kernels()
    _, gemv_nvfp4_u64_kernel = _load_nvfp4_u64_kernel()
    round_fp16 = experts.dtype == torch.float16
    k = chosen.shape[1]
    chosen_1d = chosen[0].contiguous()
    mix_1d = mix[0].contiguous()
    x_vec = x[0].to(experts.dtype).contiguous()

    w13, w2 = experts.w13, experts.w2
    assert isinstance(w13, (NVFP4Weight, MXFP8Weight)) and isinstance(w2, (NVFP4Weight, MXFP8Weight))

    # W13 stores the activation of each gate/up pair, which W2 reads with one row per slot.
    activated = torch.empty((k, w13.weight.shape[1] // 2), device=x.device, dtype=experts.dtype)
    _launch_gemv(
        gemv_kernel, gemv_nvfp4_u64_kernel, w13, x_vec, chosen_1d, mix_1d, activated,
        gate_softcap, up_softcap, epilogue_act=True, apply_mix=False, round_fp16=round_fp16,
    )

    partial = torch.empty((k, w2.weight.shape[1]), device=x.device, dtype=torch.float32)
    _launch_gemv(
        gemv_kernel, gemv_nvfp4_u64_kernel, w2, activated, chosen_1d, mix_1d, partial,
        gate_softcap, up_softcap, epilogue_act=False, apply_mix=True, round_fp16=round_fp16,
        stride_x=activated.stride(0),
    )
    return partial.sum(dim=0, keepdim=True)
