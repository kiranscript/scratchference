"""One physical layer, written out. States are [batch, sequence, hidden]; everything is computed in FP32."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from scratchference.config import Config
from scratchference.loading import PhysicalLayer

# The reference fixes this for attention residuals, whatever `rms_norm_eps` says.
ATTENTION_RESIDUAL_EPS = 1e-6


def forward_layer(
    config: Config,
    layer: PhysicalLayer,
    hidden_states: Tensor,
    block_states: Tensor,
    positions: Tensor,
    pass_index: int = 0,
    messages: Tensor | None = None,
) -> Tensor:
    """Apply a physical layer once.

    `block_states` [batch, sequence, blocks, hidden] are the states saved at earlier block boundaries. `positions`
    [sequence] are token positions, one consecutive run; global layers log-scale by them, but attention measures
    distance by place in the sequence, not from them. `pass_index` is for looped layers; the others only ever run on
    pass 0. `messages` [batch, sequence, 4, hidden], in query, key, value and MLP order, are what a loop layer receives
    on every pass after the first.
    """
    first = positions[:1]
    if not torch.equal(positions, first + torch.arange(hidden_states.shape[1], device=positions.device)):
        raise ValueError("positions must be consecutive, one per token: packed sequences are not supported")
    if (messages is not None) != (pass_index > 0):
        raise ValueError("a layer receives messages on every pass after the first, and only then")
    weights, eps = layer.weights, config.rms_norm_eps

    # A global layer has separate query, key and value inputs, each with its own norm. A local layer shares one.
    is_global = layer.index in config.global_layers
    norms = ("q_input_norm", "k_input_norm", "v_input_norm") if is_global else ("attn_norm",)
    if layer.attn_query is None:
        inputs = [hidden_states] * len(norms)
    else:
        queries = layer.attn_query.view(len(norms), -1)
        inputs = [attention_residual(query, block_states, hidden_states) for query in queries]
    if not is_global:
        inputs, norms = inputs * 3, norms * 3
    if messages is not None:
        gated = zip(("attn", "k", "v"), inputs, messages.unbind(-2))
        inputs = [message_gate(config, weights, name, x, message) for name, x, message in gated]
    inputs = [rms_norm(x, eps) * weights[f"{norm}.weight"] for x, norm in zip(inputs, norms)]
    attention_output = attention(config, weights, *inputs, positions, is_global)
    attention_output = short_conv(attention_output, weights["attn_sconv.weight"])

    # A layer that opens a block saves its input as a block state instead of adding it to the attention output.
    if opens_block(config, layer.index):
        block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        residual = attention_output
    else:
        residual = hidden_states + attention_output

    x = attention_residual(layer.mlp_query, block_states, residual)
    if messages is not None:
        x = message_gate(config, weights, "mlp", x, messages[..., 3, :])
    x = rms_norm(x, eps) * weights["mlp_norm.weight"]
    return residual + short_conv(moe(config, layer, x), weights["mlp_sconv.weight"])


def opens_block(config: Config, layer_index: int) -> bool:
    """Whether a physical layer is the first of its block, so that its input is saved as a block state."""
    return layer_index % config.n_layers_per_attn_res_block == 0


def loop_messages(config: Config, layer: PhysicalLayer, block_states: Tensor, final_state: Tensor) -> Tensor:
    """The messages a loop layer receives on a later pass, [batch, sequence, 4, hidden], from the pass before it.

    `block_states` are all those saved up to the end of the previous pass, the prelude's included, and `final_state`
    [batch, sequence, hidden] is what that pass ended with. Each of the layer's four learned queries attends over the
    states the previous pass saved inside the loop, plus `final_state`. The loop's own input, the first state saved
    inside the loop, is left out.
    """
    prelude_blocks = config.loop_layer_index_start // config.n_layers_per_attn_res_block
    sources = block_states[..., prelude_blocks + 1 :, :]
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


def short_conv(x: Tensor, weight: Tensor) -> Tensor:
    """Causal depthwise convolution over tokens, weight [channels, 1, taps]. Adds its input back."""
    channels, _, taps = weight.shape
    padded = F.pad(x.transpose(1, 2), (taps - 1, 0))
    convolved = F.conv1d(padded, weight, groups=channels).transpose(1, 2)
    return (convolved + x) / math.sqrt(taps + 1)


def dynamic_short_conv(x: Tensor, static_taps: Tensor, tap_projection: Tensor, source: Tensor) -> Tensor:
    """Causal depthwise convolution over tokens whose taps change from token to token. Adds its input back.

    Each token's taps are the static ones, [taps, channels], plus ones projected from its `source` by
    `tap_projection`, [heads * taps, hidden], and shared by a head's channels. Tap 0 weights the current token.
    """
    batch, length, channels = x.shape
    taps = static_taps.shape[0]
    heads = tap_projection.shape[0] // taps
    dynamic = (source @ tap_projection.T).view(batch, length, heads, 1, taps)
    weights = static_taps.T.view(heads, channels // heads, taps) + dynamic
    # windows[..., lag] is the channel's value `lag` tokens back.
    windows = F.pad(x.transpose(1, 2), (taps - 1, 0)).unfold(-1, taps, 1).flip(-1).transpose(1, 2)
    convolved = (windows.reshape(weights.shape) * weights).sum(-1).reshape_as(x)
    # The reference divides by more here than in the static convolution.
    return (convolved + x) / math.sqrt(2 * taps + 1)


def attention_residual(query: Tensor, block_states: Tensor, partial: Tensor) -> Tensor:
    """At each position, a learned query attends over the block states plus the current partial state."""
    states = rms_norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2), ATTENTION_RESIDUAL_EPS)
    attention = torch.softmax(states @ query / math.sqrt(query.shape[-1]), dim=-1)
    return (attention.unsqueeze(-1) * states).sum(-2)


def message_gate(config: Config, weights: dict[str, Tensor], name: str, x: Tensor, message: Tensor) -> Tensor:
    """Mix a message into one of a loop layer's inputs: forget some of the input and gain some of the message.

    `name` is the input's in the checkpoint, where the query's is `attn`. All of a physical layer's passes share it.
    """
    eps = config.rms_norm_eps
    gate_input = torch.cat([rms_norm(x, eps), rms_norm(message, eps)], dim=-1)
    low_rank = gate_input @ weights[f"controllers.{name}.down_weight"].T
    forget = torch.tanh(low_rank @ weights[f"controllers.{name}.forget_weight"].T)
    gain = torch.tanh(low_rank @ weights[f"controllers.{name}.gain_weight"].T)
    return (1 - forget) * x + gain * message


def attention(
    config: Config,
    weights: dict[str, Tensor],
    query_input: Tensor,
    key_input: Tensor,
    value_input: Tensor,
    positions: Tensor,
    is_global: bool,
) -> Tensor:
    """Causal attention with relative-position logits, an attention sink and a gated output.

    A global layer attends to every earlier token, log-scales its queries and relative states, and uses dynamic short
    convolutions on keys and values. A local layer attends within the sliding window. Everything that isn't a key or a
    value is computed from `query_input`.
    """
    batch, length, _ = query_input.shape
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def project(name: str, x: Tensor = query_input) -> Tensor:
        return x @ weights[f"attn.{name}.weight"].T

    def convolve(name: str, states: Tensor, source: Tensor) -> Tensor:
        if not is_global:
            return short_conv(states, weights[f"attn.{name}.weight"])
        static_taps, tap_projection = weights[f"attn.{name}.static_w"], weights[f"attn.{name}.weight_proj"]
        return dynamic_short_conv(states, static_taps, tap_projection, source)

    def split_heads(states: Tensor) -> Tensor:
        return states.view(batch, length, states.shape[-1] // config.head_dim, config.head_dim)

    q = split_heads(project("wq_du")) * weights["attn.q_l2_clip.scale"]
    q = l2_clip(q, config.qk_l2_clip_threshold)
    if is_global:
        q = log_scale(config, q, positions)
    q = q.transpose(1, 2)
    k = split_heads(convolve("k_sconv", project("wk_dv", key_input), key_input))
    k = l2_clip(k, config.qk_l2_clip_threshold).transpose(1, 2)
    v = split_heads(convolve("v_sconv", project("wv_dv", value_input), value_input))
    v = rms_norm(v, config.rms_norm_eps).transpose(1, 2)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)

    # distance[query, key] is how many places the key lies behind the query in the sequence, as in the reference.
    offsets = torch.arange(length, device=query_input.device)
    distance = offsets[:, None] - offsets[None, :]
    logits = q @ k.transpose(2, 3) / math.sqrt(config.head_dim)
    relative_states = project("wr_du").view(batch, length, heads, config.d_rel)
    relative_states = l2_clip(relative_states * weights["attn.rel_l2_clip.scale"], config.rel_l2_clip_threshold)
    if is_global:
        relative_states = log_scale(config, relative_states, positions)
    logits = logits + relative_logits(weights["attn.rel_logits_proj.proj"], relative_states, distance)
    visible = distance >= 0
    if not is_global:
        visible &= distance < config.sliding_window_size
    logits = logits.masked_fill(~visible, float("-inf"))

    # The sink is one more logit per query, with a zero value: it only absorbs probability.
    sink = project("attn_sink_proj").transpose(1, 2).unsqueeze(-1)
    probabilities = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]

    output = (probabilities @ v).transpose(1, 2).reshape(batch, length, heads * config.head_dim)
    output = output * torch.sigmoid(project("gate_attn"))
    return output @ weights["attn.wo_ud.weight"].T


def log_scale(config: Config, states: Tensor, positions: Tensor) -> Tensor:
    """Grow per-head states [batch, sequence, heads, dim] logarithmically with positions past the floor."""
    past_floor = ((positions + 1).float() / config.log_scaling_n_floor).clamp(min=1.0)
    return states * (1.0 + config.log_scaling_alpha * torch.log(past_floor))[:, None, None]


def relative_logits(profile_bank: Tensor, states: Tensor, distance: Tensor) -> Tensor:
    """[batch, heads, queries, keys] logits from per-token relative states and a learned profile over distance.

    They are zero outside the relative extent, the length of the `profile_bank` [d_rel, extent].
    """
    profile = states @ profile_bank  # [batch, queries, heads, extent]
    profile = profile.transpose(1, 2)
    extent = profile.shape[-1]
    index = distance.clamp(0, extent - 1).expand(*profile.shape[:2], -1, -1)
    return profile.gather(-1, index).masked_fill((distance < 0) | (distance >= extent), 0.0)


def moe(config: Config, layer: PhysicalLayer, x: Tensor) -> Tensor:
    """Each token goes to its top experts. Their outputs are mixed by the router scores."""
    tokens = x.reshape(-1, x.shape[-1])
    scores = torch.sigmoid(tokens @ layer.weights["mlp.gate.weight"].T)
    # The bias only influences which experts are chosen, not how they are weighted.
    chosen = (scores + layer.weights["mlp.gate.bias"]).topk(config.num_experts_per_tok, dim=-1).indices
    mix = scores.gather(1, chosen)
    mix = mix / (mix.sum(-1, keepdim=True) + 1e-20) * config.route_scale

    output = torch.zeros_like(tokens)
    for expert in chosen.unique().tolist():
        token, slot = torch.where(chosen == expert)
        gate_weight, up_weight, down_weight = (w[0] for w in layer.experts.float_weights([expert]))
        gate = tokens[token] @ gate_weight.T
        up = tokens[token] @ up_weight.T
        activated = softcap(gate, config.mlp_gate_softcap) * torch.sigmoid(gate) * softcap(up, config.mlp_up_softcap)
        output.index_add_(0, token, activated @ down_weight.T * mix[token, slot, None])
    return output.view_as(x)
