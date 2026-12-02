"""One physical layer, written out. States are [batch, sequence, hidden] and in FP32. `precision.py` says which
matmuls run in the compute precision, and where the casts are."""

import math
from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from torch import Tensor

from scratchference.cache import Cache, LayerApplicationCache, check_limits
from scratchference import expert_kernel
from scratchference.config import Config
from scratchference.interventions import Interventions, Probe
from scratchference.loading import PhysicalLayer
from scratchference.precision import linear, rounded

# The reference fixes this for attention residuals, whatever `rms_norm_eps` says.
ATTENTION_RESIDUAL_EPS = 1e-6

# Given x [batch, sequence, channels] and `taps`, x preceded by the `taps - 1` tokens before it.
Preceding = Callable[[Tensor, int], Tensor]


def forward_layer(
    config: Config,
    layer: PhysicalLayer,
    hidden_states: Tensor,
    block_states: Tensor,
    positions: Tensor,
    pass_index: int = 0,
    messages: Tensor | None = None,
    cache: Cache | None = None,
    interventions: Interventions | None = None,
    shared_kv: tuple[Tensor, Tensor] | None = None,
    record_kv: Callable[[Tensor, Tensor], None] | None = None,
    shared_chosen: Tensor | None = None,
    record_chosen: Callable[[Tensor], None] | None = None,
    probe: Probe | None = None,
    check_positions: bool = True,
    bucket_len: int | None = None,
) -> Tensor:
    """Apply a physical layer once.

    `block_states` [batch, sequence, blocks, hidden] are the states saved at earlier block boundaries. `positions`
    [sequence] are token positions, one consecutive run; global layers log-scale by them, but attention measures
    distance by place in the sequence, not from them. `pass_index` is for looped layers; the others only ever run on
    pass 0. `messages` [batch, sequence, 4, hidden], in query, key, value and MLP order, are what a loop layer receives
    on every pass after the first. With a `cache`, the sequence continues from the tokens this layer application has
    already seen, and its entries are brought up to date. Without one, the sequence starts here.

    The states may be on another device: they are moved to the layer's, which is also where the result is.
    """
    device = layer.device
    hidden_states, block_states = hidden_states.to(device), block_states.to(device)
    positions = positions.to(device)
    messages = None if messages is None else messages.to(device)
    if positions.shape != (hidden_states.shape[1],) or (
        check_positions
        and hidden_states.shape[1] > 1
        and not torch.equal(positions, positions[:1] + torch.arange(hidden_states.shape[1], device=positions.device))
    ):
        raise ValueError("positions must be consecutive, one per token: packed sequences are not supported")
    if (messages is not None) != (pass_index > 0):
        raise ValueError("a layer receives messages on every pass after the first, and only then")
    weights, eps, compute = layer.weights, config.rms_norm_eps, layer.compute_dtype
    entry = None if cache is None else cache.layer_application(layer.index, pass_index)
    # Before anything is cached, so that a refused call leaves the cache as it was.
    check_limits(config, 0 if entry is None else entry.length, *hidden_states.shape[:2])

    # A global layer has separate query, key and value inputs, each with its own norm. A local layer shares one.
    is_global = layer.index in config.global_layers
    norms = ("q_input_norm", "k_input_norm", "v_input_norm") if is_global else ("attn_norm",)
    attn_names = ("q", "k", "v") if is_global else ("attn",)
    attn_blocks = (
        block_states if interventions is None else interventions.visible_block_states(config, layer.index, block_states)
    )
    if layer.attn_query is None:
        inputs = [hidden_states] * len(norms)
    else:
        queries = layer.attn_query.view(len(norms), -1)
        inputs = [
            attention_residual(
                query,
                attn_blocks,
                hidden_states,
                on_weights=None if probe is None else partial(probe.on_attention_residual, layer.index, pass_index, name),
            )
            for name, query in zip(attn_names, queries)
        ]
    if not is_global:
        inputs, norms = inputs * 3, norms * 3
    if messages is not None:
        bypass = frozenset() if interventions is None else interventions.bypass_message_gates
        gated = zip(("attn", "k", "v"), inputs, messages.unbind(-2))
        inputs = [
            x
            if name in bypass
            else message_gate(
                config,
                weights,
                name,
                x,
                message,
                on_gate=None if probe is None else partial(probe.on_message_gate, layer.index, pass_index, name),
            )
            for name, x, message in gated
        ]
    inputs = [rounded(rms_norm(x, eps) * weights[f"{norm}.weight"], compute) for x, norm in zip(inputs, norms)]
    attention_output = attention(
        config,
        layer,
        *inputs,
        positions,
        is_global,
        entry,
        shared_kv=shared_kv,
        record_kv=record_kv,
        on_kv=None if probe is None else partial(probe.on_kv, layer.index, pass_index),
        bucket_len=bucket_len,
    )
    attention_output = short_conv(attention_output, weights["attn_sconv.weight"], preceding(entry, "attn"))
    attention_output = rounded(attention_output, compute)

    # A layer that opens a block saves its input as a block state instead of adding it to the attention output.
    block_states = block_states_after(config, layer.index, block_states, hidden_states)
    residual = attention_output if opens_block(config, layer.index) else hidden_states + attention_output

    mlp_blocks = (
        block_states if interventions is None else interventions.visible_block_states(config, layer.index, block_states)
    )
    x = attention_residual(
        layer.mlp_query,
        mlp_blocks,
        residual,
        on_weights=None if probe is None else partial(probe.on_attention_residual, layer.index, pass_index, "mlp"),
    )
    if messages is not None and (interventions is None or "mlp" not in interventions.bypass_message_gates):
        x = message_gate(
            config,
            weights,
            "mlp",
            x,
            messages[..., 3, :],
            on_gate=None if probe is None else partial(probe.on_message_gate, layer.index, pass_index, "mlp"),
        )
    x = rounded(rms_norm(x, eps) * weights["mlp_norm.weight"], compute)
    top_k = None if interventions is None else interventions.top_k_for(config, layer.index, pass_index)
    mlp_output = short_conv(
        moe(
            config,
            layer,
            x,
            top_k=top_k,
            shared_chosen=shared_chosen,
            record_chosen=record_chosen,
            on_routing=None if probe is None else partial(probe.on_moe_routing, layer.index, pass_index),
        ),
        weights["mlp_sconv.weight"],
        preceding(entry, "mlp"),
    )
    mlp_output = rounded(mlp_output, compute)
    return rounded(residual + mlp_output, compute)


def opens_block(config: Config, layer_index: int) -> bool:
    """Whether a physical layer is the first of its block, so that its input is saved as a block state."""
    return layer_index % config.n_layers_per_attn_res_block == 0


def block_states_after(config: Config, layer_index: int, block_states: Tensor, hidden_states: Tensor) -> Tensor:
    """The block states a physical layer leaves behind: those it received, plus its input `hidden_states` if it opens a
    block.
    """
    if not opens_block(config, layer_index):
        return block_states
    return torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)


def loop_messages(config: Config, layer: PhysicalLayer, block_states: Tensor, final_state: Tensor) -> Tensor:
    """The messages a loop layer receives on a later pass, [batch, sequence, 4, hidden], from the pass before it.

    `block_states` are all those saved up to the end of the previous pass, the prelude's included, and `final_state`
    [batch, sequence, hidden] is what that pass ended with. Each of the layer's four learned queries attends over the
    states the previous pass saved inside the loop, plus `final_state`. The loop's own input, the first state saved
    inside the loop, is left out.
    """
    prelude_blocks = config.loop_layer_index_start // config.n_layers_per_attn_res_block
    sources = block_states[..., prelude_blocks + 1 :, :].to(layer.device)
    final_state = final_state.to(layer.device)
    return torch.stack([attention_residual(query, sources, final_state) for query in layer.message_queries], dim=-2)


def rms_norm(x: Tensor, eps: float) -> Tensor:
    """RMS normalization without a learned weight."""
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def l2_clip(x: Tensor, threshold: float) -> Tensor:
    """Shrink vectors longer than `threshold` down to it."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def softcap(x: Tensor, cap: float) -> Tensor:
    return torch.tanh(x / cap) * cap


def preceding(entry: LayerApplicationCache | None, name: str) -> Preceding:
    """What a causal convolution takes its earlier tokens from: the cache `entry`, under the convolution's `name`.
    Without an entry they are zeros.
    """
    if entry is None:
        return lambda x, taps: F.pad(x, (0, 0, taps - 1, 0))
    return partial(entry.extend_convolution, name)


def short_conv(x: Tensor, weight: Tensor, preceded: Preceding) -> Tensor:
    """Causal depthwise convolution over tokens, weight [channels, 1, taps]. Adds its input back."""
    channels, _, taps = weight.shape
    extended = preceded(x, taps).transpose(1, 2)
    convolved = F.conv1d(extended, weight, groups=channels).transpose(1, 2)
    return (convolved + x) / math.sqrt(taps + 1)


def dynamic_short_conv(
    x: Tensor, static_taps: Tensor, tap_projection: Tensor, source: Tensor, preceded: Preceding
) -> Tensor:
    """Causal depthwise convolution over tokens whose taps change from token to token. Adds its input back.

    Each token's taps are the static ones, [taps, channels], plus ones projected from its `source` by
    `tap_projection`, [heads * taps, hidden], and shared by a head's channels. Tap 0 weights the current token.
    """
    batch, length, channels = x.shape
    taps = static_taps.shape[0]
    heads = tap_projection.shape[0] // taps
    dynamic = linear(source, tap_projection).view(batch, length, heads, 1, taps)
    weights = static_taps.T.view(heads, channels // heads, taps) + dynamic
    # windows[..., lag] is the channel's value `lag` tokens back.
    windows = preceded(x, taps).transpose(1, 2).unfold(-1, taps, 1).flip(-1).transpose(1, 2)
    convolved = (windows.reshape(weights.shape) * weights).sum(-1).reshape_as(x)
    # The reference divides by more here than in the static convolution.
    return (convolved + x) / math.sqrt(2 * taps + 1)


def attention_residual(
    query: Tensor,
    block_states: Tensor,
    partial: Tensor,
    on_weights: Callable[[Tensor], None] | None = None,
) -> Tensor:
    """At each position, a learned query attends over the block states plus the current partial state."""
    states = rms_norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2), ATTENTION_RESIDUAL_EPS)
    attention = torch.softmax(states @ query / math.sqrt(query.shape[-1]), dim=-1)
    if on_weights is not None:
        on_weights(attention)
    return (attention.unsqueeze(-1) * states).sum(-2)


def message_gate(
    config: Config,
    weights: dict[str, Tensor],
    name: str,
    x: Tensor,
    message: Tensor,
    on_gate: Callable[[Tensor, Tensor, Tensor, Tensor], None] | None = None,
) -> Tensor:
    """Mix a message into one of a loop layer's inputs: forget some of the input and gain some of the message.

    `name` is the input's in the checkpoint, where the query's is `attn`. All of a physical layer's passes share it.
    """
    eps = config.rms_norm_eps
    gate_input = torch.cat([rms_norm(x, eps), rms_norm(message, eps)], dim=-1)
    low_rank = linear(gate_input, weights[f"controllers.{name}.down_weight"])
    forget = torch.tanh(linear(low_rank, weights[f"controllers.{name}.forget_weight"]))
    gain = torch.tanh(linear(low_rank, weights[f"controllers.{name}.gain_weight"]))
    if on_gate is not None:
        on_gate(x, message, forget, gain)
    return (1 - forget) * x + gain * message


def attention(
    config: Config,
    layer: PhysicalLayer,
    query_input: Tensor,
    key_input: Tensor,
    value_input: Tensor,
    positions: Tensor,
    is_global: bool,
    entry: LayerApplicationCache | None = None,
    shared_kv: tuple[Tensor, Tensor] | None = None,
    record_kv: Callable[[Tensor, Tensor], None] | None = None,
    on_kv: Callable[[Tensor, Tensor], None] | None = None,
    bucket_len: int | None = None,
) -> Tensor:
    """Causal attention with relative-position logits, an attention sink and a gated output.

    A global layer attends to every earlier token, log-scales its queries and relative states, and uses dynamic short
    convolutions on keys and values. A local layer attends within the sliding window. Everything that isn't a key or a
    value is computed from `query_input`. With a cache `entry`, the tokens also attend to the earlier ones kept there.
    """
    batch, length, _ = query_input.shape
    heads = config.num_attention_heads
    weights, compute = layer.weights, layer.compute_dtype

    def project(name: str, x: Tensor = query_input) -> Tensor:
        return linear(x, weights[f"attn.{name}.weight"])

    def convolve(name: str, states: Tensor, source: Tensor) -> Tensor:
        preceded = preceding(entry, name)
        if not is_global:
            return rounded(short_conv(states, weights[f"attn.{name}.weight"], preceded), compute)
        static_taps, tap_projection = weights[f"attn.{name}.static_w"], weights[f"attn.{name}.weight_proj"]
        return rounded(dynamic_short_conv(states, static_taps, tap_projection, source, preceded), compute)

    def split_heads(states: Tensor) -> Tensor:
        return states.view(batch, length, states.shape[-1] // config.head_dim, config.head_dim)

    q = split_heads(project("wq_du")) * weights["attn.q_l2_clip.scale"]
    q = rounded(l2_clip(q, config.qk_l2_clip_threshold), compute)
    if is_global:
        q = log_scale(config, q, positions)
    q = q.transpose(1, 2)
    static = bucket_len is not None and entry is not None and shared_kv is None
    if shared_kv is not None:
        k, v = shared_kv
    else:
        k = split_heads(convolve("k_sconv", project("wk_dv", key_input), key_input))
        k = l2_clip(k, config.qk_l2_clip_threshold).transpose(1, 2)
        v = split_heads(convolve("v_sconv", project("wv_dv", value_input), value_input))
        v = rms_norm(v, config.rms_norm_eps).transpose(1, 2)
        # Rounded before they are cached, as that is the precision attention multiplies them in.
        k, v = k.to(compute), v.to(compute)
        if on_kv is not None:
            on_kv(k, v)
        if entry is not None:
            k, v = (
                entry.step_keys_values_static(k, v, positions, bucket_len)
                if static
                else entry.extend_keys_values(k, v)
            )
        if record_kv is not None:
            record_kv(k, v)
    keys = k.shape[2]

    # The logits are in the compute precision until the softmax, so what is added to them in place is rounded to it.
    logits = grouped_matmul(q.to(compute), k.transpose(2, 3))
    logits *= config.head_dim**-0.5
    relative_states = project("wr_du").view(batch, length, heads, config.d_rel)
    relative_states = relative_states * weights["attn.rel_l2_clip.scale"]
    relative_states = rounded(l2_clip(relative_states, config.rel_l2_clip_threshold), compute)
    if is_global:
        relative_states = log_scale(config, relative_states, positions)
    profile_bank = weights["attn.rel_logits_proj.proj"]
    if static:
        slots = torch.arange(keys, device=query_input.device)
        if is_global:
            distance = positions[:, None] - slots[None, :]
            visible = distance >= 0
        else:
            distance = (positions[:, None] - slots[None, :]) % keys
            visible = distance <= positions[:, None]
        logits += relative_logits(profile_bank, relative_states, distance)
    else:
        # distance[query, key] is how many places the key lies behind the query in the sequence, as in the reference.
        # The queries are the last of the keys' tokens.
        places = torch.arange(keys, device=query_input.device)
        distance = places[-length:, None] - places[None, :]
        # No query here reaches keys before `near` within the relative extent, so their relative logits aren't computed.
        near = max(keys - length - profile_bank.shape[1] + 1, 0)
        logits[..., near:] += relative_logits(profile_bank, relative_states, distance[:, near:])
        visible = distance >= 0
        if not is_global:
            visible &= distance < config.sliding_window_size
    logits.masked_fill_(~visible, float("-inf"))

    # The sink is one more logit per query, with a zero value: it only absorbs probability.
    sink = project("attn_sink_proj").transpose(1, 2).unsqueeze(-1)
    # Renaming frees the logits without the sink before the softmax needs its room.
    logits = torch.cat([logits, sink.to(compute)], dim=-1)
    probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)[..., :-1]

    output = grouped_matmul(probabilities.to(compute), v).float()
    output = output.transpose(1, 2).reshape(batch, length, heads * config.head_dim)
    output = output * torch.sigmoid(project("gate_attn"))
    return project("wo_ud", output)


def grouped_matmul(per_query_head: Tensor, per_kv_head: Tensor) -> Tensor:
    """Multiply every query head's matrix [batch, heads, queries, n] by that of its KV head [batch, kv heads, n, m].

    Each KV head serves a run of query heads. Taking a run's queries together leaves keys and values uncopied.
    """
    kv_heads = per_kv_head.shape[1]
    heads, queries = per_query_head.shape[1:3]
    grouped = per_query_head.unflatten(1, (kv_heads, -1)).flatten(2, 3)
    return (grouped @ per_kv_head).unflatten(2, (heads // kv_heads, queries)).flatten(1, 2)


def log_scale(config: Config, states: Tensor, positions: Tensor) -> Tensor:
    """Grow per-head states [batch, sequence, heads, dim] logarithmically with positions past the floor."""
    past_floor = ((positions + 1).float() / config.log_scaling_n_floor).clamp(min=1.0)
    return states * (1.0 + config.log_scaling_alpha * torch.log(past_floor))[:, None, None]


def relative_logits(profile_bank: Tensor, states: Tensor, distance: Tensor) -> Tensor:
    """[batch, heads, queries, keys] logits from per-token relative states and a learned profile over distance.

    They are zero outside the relative extent, the length of the `profile_bank` [d_rel, extent]. The result is in the
    bank's dtype.
    """
    profile = states.to(profile_bank.dtype) @ profile_bank  # [batch, queries, heads, extent]
    profile = profile.transpose(1, 2)
    extent = profile.shape[-1]
    index = distance.clamp(0, extent - 1).expand(*profile.shape[:2], -1, -1)
    return profile.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)


# Maximum tokens per MoE call handled by the fixed-shape batched path instead of the per-expert loop.
BATCHED_MOE_MAX_TOKENS = 2


def moe(
    config: Config,
    layer: PhysicalLayer,
    x: Tensor,
    top_k: int | None = None,
    shared_chosen: Tensor | None = None,
    record_chosen: Callable[[Tensor], None] | None = None,
    on_routing: Callable[[Tensor, Tensor, int], None] | None = None,
    batched: bool | None = None,
) -> Tensor:
    """Each token goes to its top experts. Their outputs are mixed by the router scores."""
    tokens = x.reshape(-1, x.shape[-1])
    scores = torch.sigmoid(linear(tokens, layer.weights["mlp.gate.weight"]))
    if shared_chosen is not None:
        chosen = shared_chosen
    else:
        k = config.num_experts_per_tok if top_k is None else top_k
        if k > scores.shape[-1]:
            raise ValueError(f"top_k ({k}) exceeds the {scores.shape[-1]} experts in layer {layer.index}")
        # The bias only influences which experts are chosen, not how they are weighted.
        chosen = (scores + layer.weights["mlp.gate.bias"]).topk(k, dim=-1).indices
    if record_chosen is not None:
        record_chosen(chosen)
    mix = scores.gather(1, chosen)
    mix = mix / (mix.sum(-1, keepdim=True) + 1e-20) * config.route_scale
    if on_routing is not None:
        on_routing(chosen, mix, scores.shape[-1])

    use_batched = (tokens.is_cuda and 0 < tokens.shape[0] <= BATCHED_MOE_MAX_TOKENS) if batched is None else batched
    output = (
        _moe_batched(config, layer, tokens, chosen, mix)
        if use_batched
        else _moe_loop(config, layer, tokens, chosen, mix)
    )
    return rounded(output, layer.compute_dtype).view_as(x)


def _moe_batched(config: Config, layer: PhysicalLayer, tokens: Tensor, chosen: Tensor, mix: Tensor) -> Tensor:
    """Fixed-shape MoE over `(token, slot)` pairs, avoiding host syncs on CUDA decode."""
    if expert_kernel.should_use_kernel(layer.experts, tokens):
        try:
            return expert_kernel.fused_moe(
                layer.experts, tokens, chosen, mix, config.mlp_gate_softcap, config.mlp_up_softcap
            )
        except Exception:
            if expert_kernel.USE_KERNEL is True:
                raise
            expert_kernel._mark_kernel_failed()
    n_tokens, k = chosen.shape
    gate_w, up_w, down_w = layer.experts.float_weights(chosen.reshape(-1))
    x_slots = tokens.to(gate_w.dtype).unsqueeze(1).expand(-1, k, -1).reshape(n_tokens * k, 1, -1)
    gate = torch.bmm(x_slots, gate_w.transpose(1, 2)).float()
    up = torch.bmm(x_slots, up_w.transpose(1, 2)).float()
    activated = softcap(gate, config.mlp_gate_softcap) * torch.sigmoid(gate) * softcap(up, config.mlp_up_softcap)
    down = torch.bmm(activated.to(down_w.dtype), down_w.transpose(1, 2)).float()
    return (down.view(n_tokens, k, -1) * mix.unsqueeze(-1)).sum(dim=1)


def _moe_loop(config: Config, layer: PhysicalLayer, tokens: Tensor, chosen: Tensor, mix: Tensor) -> Tensor:
    """Per-expert MoE loop, decoding each distinct expert once for CPU and larger prefill batches."""
    output = torch.zeros_like(tokens)
    for expert in chosen.unique().tolist():
        token, slot = torch.where(chosen == expert)
        gate_weight, up_weight, down_weight = (w[0] for w in layer.experts.float_weights([expert]))
        gate = linear(tokens[token], gate_weight)
        up = linear(tokens[token], up_weight)
        activated = softcap(gate, config.mlp_gate_softcap) * torch.sigmoid(gate) * softcap(up, config.mlp_up_softcap)
        output.index_add_(0, token, linear(activated, down_weight) * mix[token, slot, None])
    return output
