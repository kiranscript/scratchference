"""Fused Triton kernels for single-token CUDA decode, each with a pure-PyTorch fallback."""

import functools
import math
import types

import torch
import torch.nn.functional as F
from torch import Tensor

from scratchference.expert_kernel import _triton_available
from scratchference.precision import rounded

# Override for tests: None selects automatically (CUDA + Triton), False forces pure PyTorch, True requires Triton.
USE_KERNEL: bool | None = None


def should_use_kernels(x: Tensor) -> bool:
    """Whether the Triton decode kernels should run for `x`."""
    if USE_KERNEL is False:
        return False
    if USE_KERNEL is True:
        if not x.is_cuda:
            raise RuntimeError("Triton decode kernels require CUDA")
        if not _triton_available():
            raise RuntimeError("Triton decode kernels requested, but triton with libdevice is unavailable")
        return True
    return x.is_cuda and _triton_available()


@functools.lru_cache(maxsize=1)
def _load_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ROUND_FP16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < cols
        v = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0).to(tl.float32)
        y = v * tl.rsqrt(tl.sum(v * v, axis=0) / cols + eps)
        if HAS_WEIGHT:
            y = y * tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        if OUT_FP16:
            tl.store(out_ptr + row * cols + offs, y.to(tl.float16), mask=mask)
        elif ROUND_FP16:
            tl.store(out_ptr + row * cols + offs, y.to(tl.float16).to(tl.float32), mask=mask)
        else:
            tl.store(out_ptr + row * cols + offs, y, mask=mask)

    @triton.jit
    def _rms_norm_pair_kernel(
        x_ptr,
        m_ptr,
        out_ptr,
        cols,
        eps,
        OUT_FP16: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        which = tl.program_id(0)
        src_ptr = x_ptr if which == 0 else m_ptr
        offs = tl.arange(0, BLOCK_C)
        mask = offs < cols
        v = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = v * tl.rsqrt(tl.sum(v * v, axis=0) / cols + eps)
        dst = out_ptr + which * cols + offs
        tl.store(dst, y.to(tl.float16) if OUT_FP16 else y, mask=mask)

    @triton.jit
    def _message_gate_mix_kernel(
        x_ptr,
        m_ptr,
        fg_ptr,
        out_ptr,
        cols,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < cols
        base = row * cols + offs
        fg_base = row * (2 * cols) + offs
        x_val = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        m_val = tl.load(m_ptr + base, mask=mask, other=0.0).to(tl.float32)
        f = libdevice.tanh(tl.load(fg_ptr + fg_base, mask=mask, other=0.0).to(tl.float32))
        g = libdevice.tanh(tl.load(fg_ptr + fg_base + cols, mask=mask, other=0.0).to(tl.float32))
        tl.store(out_ptr + base, (1.0 - f) * x_val + g * m_val, mask=mask)

    @triton.jit
    def _scale_l2_clip_kernel(
        x_ptr,
        s_ptr,
        out_ptr,
        cols,
        scale_rows,
        threshold,
        HAS_SCALE: tl.constexpr,
        ROUND_FP16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_C)
        mask = offs < cols
        v = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            v = v * tl.load(s_ptr + (row % scale_rows) * cols + offs, mask=mask, other=1.0).to(tl.float32)
        norm = tl.sqrt(tl.sum(v * v, axis=0))
        y = v * tl.minimum(threshold / (norm + 1e-6), 1.0)
        if OUT_FP16:
            tl.store(out_ptr + row * cols + offs, y.to(tl.float16), mask=mask)
        elif ROUND_FP16:
            tl.store(out_ptr + row * cols + offs, y.to(tl.float16).to(tl.float32), mask=mask)
        else:
            tl.store(out_ptr + row * cols + offs, y, mask=mask)

    @triton.jit
    def _short_conv_1tok_kernel(
        x_ptr,
        buf_ptr,
        w_ptr,
        out_ptr,
        cols,
        stride_wc,
        stride_wt,
        inv_scale,
        TAPS: tl.constexpr,
        ROUND_FP16: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < cols
        x_cur = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w_base = w_ptr + offs * stride_wc
        acc = x_cur * tl.load(w_base + (TAPS - 1) * stride_wt, mask=mask, other=0.0).to(tl.float32)
        if TAPS >= 2:
            b0 = tl.load(buf_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            acc += b0 * tl.load(w_base, mask=mask, other=0.0).to(tl.float32)
            for t in tl.static_range(TAPS - 2):
                b_next = tl.load(buf_ptr + (t + 1) * cols + offs, mask=mask, other=0.0).to(tl.float32)
                acc += b_next * tl.load(w_base + (t + 1) * stride_wt, mask=mask, other=0.0).to(tl.float32)
                tl.store(buf_ptr + t * cols + offs, b_next, mask=mask)
            tl.store(buf_ptr + (TAPS - 2) * cols + offs, x_cur, mask=mask)
        out = (acc + x_cur) * inv_scale
        if ROUND_FP16:
            out = out.to(tl.float16).to(tl.float32)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _attn_res_1tok_kernel(
        q_ptr,
        bs_ptr,
        partial_ptr,
        out_ptr,
        n_block_states,
        hidden,
        eps,
        inv_sqrt_h,
        N_QUERIES: tl.constexpr,
        N_POW2: tl.constexpr,
        MAX_S: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        num_states = n_block_states + 1
        s_idx = tl.arange(0, MAX_S)
        offs_n = tl.arange(0, N_POW2)
        mask_n = offs_n < N_QUERIES

        inv_rms_arr = tl.zeros((MAX_S,), dtype=tl.float32)
        logits_arr = tl.zeros((MAX_S, N_POW2), dtype=tl.float32)

        for s in range(num_states):
            s_ptr = (bs_ptr + s * hidden) if s < n_block_states else partial_ptr
            sq = tl.zeros((), dtype=tl.float32)
            dots = tl.zeros((N_POW2,), dtype=tl.float32)
            for h in range(0, hidden, BLOCK_H):
                offs_h = h + tl.arange(0, BLOCK_H)
                mask_h = offs_h < hidden
                st = tl.load(s_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                sq += tl.sum(st * st, axis=0)
                qs = tl.load(
                    q_ptr + offs_n[:, None] * hidden + offs_h[None, :],
                    mask=mask_n[:, None] & mask_h[None, :],
                    other=0.0,
                ).to(tl.float32)
                dots += tl.sum(qs * st[None, :], axis=1)
            inv_rms_s = tl.rsqrt(sq / hidden + eps)
            inv_rms_arr = tl.where(s_idx == s, inv_rms_s, inv_rms_arr)
            logits_arr = tl.where(s_idx[:, None] == s, (dots * inv_rms_s * inv_sqrt_h)[None, :], logits_arr)

        valid_s = s_idx < num_states
        masked_logits = tl.where(valid_s[:, None], logits_arr, float("-inf"))
        max_l = tl.max(masked_logits, axis=0)
        exps = tl.where(valid_s[:, None], tl.exp(masked_logits - max_l[None, :]), 0.0)
        weights = (exps / tl.sum(exps, axis=0)[None, :]) * inv_rms_arr[:, None]

        for h in range(0, hidden, BLOCK_H):
            offs_h = h + tl.arange(0, BLOCK_H)
            mask_h = offs_h < hidden
            out_tile = tl.zeros((N_POW2, BLOCK_H), dtype=tl.float32)
            for s in range(num_states):
                s_ptr = (bs_ptr + s * hidden) if s < n_block_states else partial_ptr
                st = tl.load(s_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
                w_s = tl.sum(tl.where(s_idx[:, None] == s, weights, 0.0), axis=0)
                out_tile += w_s[:, None] * st[None, :]
            tl.store(
                out_ptr + offs_n[:, None] * hidden + offs_h[None, :],
                out_tile,
                mask=mask_n[:, None] & mask_h[None, :],
            )

    @triton.jit
    def _sigmoid_mul_kernel(x_ptr, gate_ptr, out_ptr, n, OUT_FP16: tl.constexpr, BLOCK_C: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < n
        y = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * tl.sigmoid(
            tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        )
        tl.store(out_ptr + offs, y.to(tl.float16) if OUT_FP16 else y, mask=mask)

    @triton.jit
    def _add_rounded_kernel(a_ptr, b_ptr, out_ptr, n, ROUND_FP16: tl.constexpr, BLOCK_C: tl.constexpr):
        offs = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < n
        y = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32) + tl.load(
            b_ptr + offs, mask=mask, other=0.0
        ).to(tl.float32)
        if ROUND_FP16:
            y = y.to(tl.float16).to(tl.float32)
        tl.store(out_ptr + offs, y, mask=mask)

    @triton.jit
    def _route_mix_kernel(scores_ptr, chosen_ptr, mix_ptr, n_experts, k, route_scale, BLOCK_K: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < k
        idx = tl.load(chosen_ptr + row * k + offs, mask=mask, other=0).to(tl.int64)
        vals = tl.where(mask, tl.load(scores_ptr + row * n_experts + idx, mask=mask, other=0.0).to(tl.float32), 0.0)
        mix = (vals / (tl.sum(vals, axis=0) + 1e-20)) * route_scale
        tl.store(mix_ptr + row * k + offs, mix, mask=mask)

    return types.SimpleNamespace(
        rms_norm=_rms_norm_kernel,
        rms_norm_pair=_rms_norm_pair_kernel,
        message_gate_mix=_message_gate_mix_kernel,
        scale_l2_clip=_scale_l2_clip_kernel,
        short_conv_1tok=_short_conv_1tok_kernel,
        attn_res_1tok=_attn_res_1tok_kernel,
        sigmoid_mul=_sigmoid_mul_kernel,
        add_rounded=_add_rounded_kernel,
        route_mix=_route_mix_kernel,
    )


def rms_norm(
    x: Tensor,
    eps: float,
    weight: Tensor | None = None,
    *,
    round_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """RMS normalization with optional weight, FP16 rounding, and output dtype."""
    cols = x.shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    if (
        should_use_kernels(x)
        and rows > 0
        and 0 < cols <= 4096
        and x.is_contiguous()
        and x.dtype == torch.float32
        and (weight is None or (weight.device == x.device and weight.is_contiguous() and weight.dtype == torch.float32))
        and round_dtype in (None, torch.float16, torch.float32)
        and out_dtype in (None, torch.float16, torch.float32)
    ):
        import triton

        kern = _load_kernels().rms_norm
        target_dtype = out_dtype if out_dtype is not None else torch.float32
        out = torch.empty_like(x, dtype=target_dtype)
        block_c = triton.next_power_of_2(cols)
        with torch.cuda.device(x.device):
            kern[(rows,)](
                x,
                x if weight is None else weight,
                out,
                cols,
                eps,
                HAS_WEIGHT=weight is not None,
                ROUND_FP16=round_dtype == torch.float16,
                OUT_FP16=target_dtype == torch.float16,
                BLOCK_C=block_c,
                num_warps=2 if block_c <= 256 else 4,
            )
        return out

    out = F.rms_norm(x, x.shape[-1:], weight, eps)
    if out_dtype is not None:
        return out.to(out_dtype)
    if round_dtype is not None:
        return rounded(out, round_dtype)
    return out


def rms_norm_pair(x: Tensor, message: Tensor, eps: float, *, out_dtype: torch.dtype) -> Tensor:
    """Norm `x` and `message` and return their concatenation along the last dim in `out_dtype`."""
    cols = x.shape[-1]
    if (
        should_use_kernels(x)
        and 0 < cols <= 4096
        and x.numel() == cols
        and message.numel() == cols
        and x.shape == message.shape
        and message.device == x.device
        and x.is_contiguous()
        and message.is_contiguous()
        and x.dtype == torch.float32
        and message.dtype == torch.float32
        and out_dtype in (torch.float16, torch.float32)
    ):
        import triton

        kern = _load_kernels().rms_norm_pair
        out = torch.empty((*x.shape[:-1], 2 * cols), device=x.device, dtype=out_dtype)
        block_c = triton.next_power_of_2(cols)
        with torch.cuda.device(x.device):
            kern[(2,)](
                x,
                message,
                out,
                cols,
                eps,
                OUT_FP16=out_dtype == torch.float16,
                BLOCK_C=block_c,
                num_warps=2 if block_c <= 256 else 4,
            )
        return out

    return torch.cat(
        [F.rms_norm(x, x.shape[-1:], None, eps), F.rms_norm(message, message.shape[-1:], None, eps)], dim=-1
    ).to(out_dtype)


def message_gate_mix(x: Tensor, message: Tensor, fg_logits: Tensor) -> Tensor:
    """Fused `(1 - tanh(f)) * x + tanh(g) * message` from concatenated `[f, g]` logits."""
    cols = x.shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    if (
        should_use_kernels(x)
        and rows > 0
        and cols > 0
        and x.shape == message.shape
        and fg_logits.shape == (*x.shape[:-1], 2 * cols)
        and message.device == x.device
        and fg_logits.device == x.device
        and x.is_contiguous()
        and message.is_contiguous()
        and fg_logits.is_contiguous()
        and x.dtype == torch.float32
        and message.dtype == torch.float32
        and fg_logits.dtype == torch.float32
    ):
        import triton

        kern = _load_kernels().message_gate_mix
        out = torch.empty_like(x)
        with torch.cuda.device(x.device):
            kern[(rows, triton.cdiv(cols, 256))](x, message, fg_logits, out, cols, BLOCK_C=256, num_warps=2)
        return out

    forget, gain = fg_logits.chunk(2, dim=-1)
    return (1 - torch.tanh(forget)) * x + torch.tanh(gain) * message


def scale_l2_clip(
    x: Tensor,
    threshold: float,
    scale: Tensor | None = None,
    *,
    round_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Optional multiply by `scale` followed by `l2_clip`, optional FP16 rounding, and optional output dtype."""
    cols = x.shape[-1]
    rows = x.numel() // cols if cols > 0 else 0
    if (
        should_use_kernels(x)
        and rows > 0
        and 0 < cols <= 1024
        and x.is_contiguous()
        and x.dtype == torch.float32
        and (
            scale is None
            or (
                scale.device == x.device
                and scale.is_contiguous()
                and scale.dtype == torch.float32
                and scale.shape[-1] == cols
                and scale.numel() >= cols
                and rows % (scale.numel() // cols) == 0
            )
        )
        and round_dtype in (None, torch.float16, torch.float32)
        and out_dtype in (None, torch.float16, torch.float32)
    ):
        import triton

        kern = _load_kernels().scale_l2_clip
        target_dtype = out_dtype if out_dtype is not None else torch.float32
        out = torch.empty_like(x, dtype=target_dtype)
        block_c = triton.next_power_of_2(cols)
        scale_rows = 1 if scale is None else scale.numel() // cols
        with torch.cuda.device(x.device):
            kern[(rows,)](
                x,
                x if scale is None else scale,
                out,
                cols,
                scale_rows,
                threshold,
                HAS_SCALE=scale is not None,
                ROUND_FP16=round_dtype == torch.float16,
                OUT_FP16=target_dtype == torch.float16,
                BLOCK_C=block_c,
                num_warps=2 if block_c <= 256 else 4,
            )
        return out

    v = x if scale is None else x * scale
    norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    y = v * (threshold / (norm + 1e-6)).clamp(max=1.0)
    if out_dtype is not None:
        return y.to(out_dtype)
    if round_dtype is not None:
        return rounded(y, round_dtype)
    return y


def short_conv_1tok(
    x: Tensor,
    buf: Tensor | None,
    weight: Tensor,
    *,
    round_dtype: torch.dtype | None = None,
) -> Tensor | None:
    """Fused 1-token short conv updating `buf` in-place, returning `None` if unsupported."""
    channels, _, taps = weight.shape
    if (
        buf is None
        or not should_use_kernels(x)
        or buf.device != x.device
        or weight.device != x.device
        or not x.is_contiguous()
        or not buf.is_contiguous()
        or x.dtype != torch.float32
        or buf.dtype != torch.float32
        or weight.dtype != torch.float32
        or x.shape != (1, 1, channels)
        or buf.shape != (1, taps - 1, channels)
        or not (1 <= taps <= 8)
        or round_dtype not in (None, torch.float16, torch.float32)
    ):
        return None
    import triton

    kern = _load_kernels().short_conv_1tok
    out = torch.empty_like(x)
    with torch.cuda.device(x.device):
        kern[(triton.cdiv(channels, 256),)](
            x,
            buf,
            weight,
            out,
            channels,
            weight.stride(0),
            weight.stride(2),
            1.0 / math.sqrt(taps + 1),
            TAPS=taps,
            ROUND_FP16=round_dtype == torch.float16,
            BLOCK_C=256,
            num_warps=2,
        )
    return out


def attention_residuals_1tok(queries: Tensor, block_states: Tensor, partial: Tensor, eps: float) -> Tensor | None:
    """Fused 1-token attention residuals over `block_states` + `partial`, or `None` if unsupported."""
    n_queries, hidden = queries.shape
    if (
        not should_use_kernels(queries)
        or block_states.device != queries.device
        or partial.device != queries.device
        or not queries.is_contiguous()
        or not block_states.is_contiguous()
        or not partial.is_contiguous()
        or queries.dtype != torch.float32
        or block_states.dtype != torch.float32
        or partial.dtype != torch.float32
        or partial.shape != (1, 1, hidden)
        or block_states.ndim != 4
        or block_states.shape[:2] != (1, 1)
        or block_states.shape[3] != hidden
        or not (1 <= n_queries <= 4)
        or block_states.shape[2] > 15
        or hidden == 0
    ):
        return None
    import triton

    kern = _load_kernels().attn_res_1tok
    out = torch.empty((1, 1, n_queries, hidden), device=queries.device, dtype=torch.float32)
    block_h = min(512, triton.next_power_of_2(hidden))
    n_pow2 = 1 if n_queries == 1 else 4
    with torch.cuda.device(queries.device):
        kern[(1,)](
            queries,
            block_states,
            partial,
            out,
            block_states.shape[2],
            hidden,
            eps,
            1.0 / math.sqrt(hidden),
            N_QUERIES=n_queries,
            N_POW2=n_pow2,
            MAX_S=16,
            BLOCK_H=block_h,
            num_warps=2 if block_h <= 128 else 4,
        )
    return out


def sigmoid_mul(x: Tensor, gate: Tensor, *, out_dtype: torch.dtype | None = None) -> Tensor:
    """Fused `x * sigmoid(gate)` with optional output dtype."""
    target_dtype = out_dtype if out_dtype is not None else torch.float32
    n = x.numel()
    if (
        should_use_kernels(x)
        and n > 0
        and x.shape == gate.shape
        and gate.device == x.device
        and x.is_contiguous()
        and gate.is_contiguous()
        and x.dtype == torch.float32
        and gate.dtype == torch.float32
        and target_dtype in (torch.float16, torch.float32)
    ):
        import triton

        kern = _load_kernels().sigmoid_mul
        out = torch.empty_like(x, dtype=target_dtype)
        with torch.cuda.device(x.device):
            kern[(triton.cdiv(n, 256),)](x, gate, out, n, OUT_FP16=target_dtype == torch.float16, BLOCK_C=256, num_warps=2)
        return out

    y = x * torch.sigmoid(gate)
    return y if out_dtype is None else y.to(out_dtype)


def add_rounded(a: Tensor, b: Tensor, round_dtype: torch.dtype) -> Tensor:
    """Fused `rounded(a + b, round_dtype)`."""
    n = a.numel()
    if (
        should_use_kernels(a)
        and n > 0
        and a.shape == b.shape
        and b.device == a.device
        and a.is_contiguous()
        and b.is_contiguous()
        and a.dtype == torch.float32
        and b.dtype == torch.float32
        and round_dtype in (torch.float16, torch.float32)
    ):
        import triton

        kern = _load_kernels().add_rounded
        out = torch.empty_like(a)
        with torch.cuda.device(a.device):
            kern[(triton.cdiv(n, 256),)](
                a, b, out, n, ROUND_FP16=round_dtype == torch.float16, BLOCK_C=256, num_warps=2
            )
        return out

    return rounded(a + b, round_dtype)


def route_mix(scores: Tensor, chosen: Tensor, route_scale: float) -> Tensor:
    """Gather `chosen` expert scores, normalize over top-k, and scale by `route_scale`."""
    rows, k = chosen.shape
    n_experts = scores.shape[-1]
    if (
        should_use_kernels(scores)
        and rows > 0
        and 0 < k <= 64
        and scores.ndim == 2
        and scores.shape[0] == rows
        and chosen.device == scores.device
        and scores.is_contiguous()
        and chosen.is_contiguous()
        and scores.dtype == torch.float32
        and chosen.dtype in (torch.int32, torch.int64)
    ):
        import triton

        kern = _load_kernels().route_mix
        out = torch.empty((rows, k), device=scores.device, dtype=torch.float32)
        with torch.cuda.device(scores.device):
            kern[(rows,)](
                scores,
                chosen,
                out,
                n_experts,
                k,
                route_scale,
                BLOCK_K=triton.next_power_of_2(k),
                num_warps=1,
            )
        return out

    mix = scores.gather(1, chosen)
    return mix / (mix.sum(-1, keepdim=True) + 1e-20) * route_scale
