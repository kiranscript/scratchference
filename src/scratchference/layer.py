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
) -> Tensor:
    """Apply a physical layer once.

    `block_states` [batch, sequence, blocks, hidden] are the states saved at earlier block boundaries. `positions`
    [sequence] are token positions, one consecutive run; local attention measures distance by place in the sequence,
    not from them. `pass_index` is for looped layers; the others only ever run on pass 0.
    """
    first = positions[:1]
    if not torch.equal(positions, first + torch.arange(hidden_states.shape[1], device=positions.device)):
        raise ValueError("positions must be consecutive, one per token: packed sequences are not supported")
    weights, eps = layer.weights, config.rms_norm_eps

    x = hidden_states
    if layer.attn_query is not None:
        x = attention_residual(layer.attn_query, block_states, x)
    x = rms_norm(x, eps) * weights["attn_norm.weight"]
    attention_output = short_conv(local_attention(config, weights, x), weights["attn_sconv.weight"])

    # A layer that opens a block saves its input as a block state instead of adding it to the attention output.
    if layer.index % config.n_layers_per_attn_res_block == 0:
        block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        residual = attention_output
    else:
        residual = hidden_states + attention_output

    x = attention_residual(layer.mlp_query, block_states, residual)
    x = rms_norm(x, eps) * weights["mlp_norm.weight"]
    return residual + short_conv(moe(config, layer, x), weights["mlp_sconv.weight"])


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


def attention_residual(query: Tensor, block_states: Tensor, partial: Tensor) -> Tensor:
    """At each position, a learned query attends over the block states plus the current partial state."""
    states = rms_norm(torch.cat([block_states, partial.unsqueeze(-2)], dim=-2), ATTENTION_RESIDUAL_EPS)
    attention = torch.softmax(states @ query / math.sqrt(query.shape[-1]), dim=-1)
    return (attention.unsqueeze(-1) * states).sum(-2)


def local_attention(config: Config, weights: dict[str, Tensor], x: Tensor) -> Tensor:
    """Sliding-window attention with relative-position logits, an attention sink and a gated output."""
    batch, length, _ = x.shape
    heads, kv_heads = config.num_attention_heads, config.num_key_value_heads

    def project(name: str) -> Tensor:
        return x @ weights[f"attn.{name}.weight"].T

    def split_heads(states: Tensor) -> Tensor:
        return states.view(batch, length, states.shape[-1] // config.head_dim, config.head_dim)

    q = split_heads(project("wq_du")) * weights["attn.q_l2_clip.scale"]
    q = l2_clip(q, config.qk_l2_clip_threshold).transpose(1, 2)
    k = split_heads(short_conv(project("wk_dv"), weights["attn.k_sconv.weight"]))
    k = l2_clip(k, config.qk_l2_clip_threshold).transpose(1, 2)
    v = split_heads(short_conv(project("wv_dv"), weights["attn.v_sconv.weight"]))
    v = rms_norm(v, config.rms_norm_eps).transpose(1, 2)
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)

    # distance[query, key] is how many places the key lies behind the query in the sequence, as in the reference.
    offsets = torch.arange(length, device=x.device)
    distance = offsets[:, None] - offsets[None, :]
    logits = q @ k.transpose(2, 3) / math.sqrt(config.head_dim)
    relative_states = project("wr_du").view(batch, length, heads, config.d_rel)
    logits = logits + relative_logits(config, weights, relative_states, distance)
    visible = (distance >= 0) & (distance < config.sliding_window_size)
    logits = logits.masked_fill(~visible, float("-inf"))

    # The sink is one more logit per query, with a zero value: it only absorbs probability.
    sink = project("attn_sink_proj").transpose(1, 2).unsqueeze(-1)
    probabilities = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]

    output = (probabilities @ v).transpose(1, 2).reshape(batch, length, heads * config.head_dim)
    output = output * torch.sigmoid(project("gate_attn"))
    return output @ weights["attn.wo_ud.weight"].T


def relative_logits(config: Config, weights: dict[str, Tensor], states: Tensor, distance: Tensor) -> Tensor:
    """[batch, heads, queries, keys] logits from per-token relative states and a learned profile over distance."""
    states = l2_clip(states * weights["attn.rel_l2_clip.scale"], config.rel_l2_clip_threshold)
    profile = states @ weights["attn.rel_logits_proj.proj"]  # [batch, queries, heads, extent]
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
