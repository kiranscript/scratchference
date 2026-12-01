"""Diagnostic telemetry probe seam and LoopTelemetry verification on tiny config."""

import json
import math
from collections import Counter

import pytest
import torch
import torch.nn.functional as F
from tiny import BLOCKS_OF_THREE, engine_config, prompt, reference_model, save_checkpoint

from gpu_run.telemetry import LoopTelemetry
from scratchference.cache import Cache
from scratchference.interventions import Interventions, Probe
from scratchference.loading import load_model
from scratchference.model import forward_model, prefill


class RawCaptureProbe:
    """Test probe capturing raw detached clones of every loop hook emission."""

    def __init__(self) -> None:
        self.attention_residuals: list[tuple[int, int, str, torch.Tensor]] = []
        self.message_gates: list[tuple[int, int, str, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.kvs: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
        self.moe_routings: list[tuple[int, int, torch.Tensor, torch.Tensor, int]] = []

    def on_attention_residual(self, layer_index: int, pass_index: int, name: str, weights: torch.Tensor) -> None:
        self.attention_residuals.append((layer_index, pass_index, name, weights.detach().clone()))

    def on_message_gate(
        self,
        layer_index: int,
        pass_index: int,
        channel: str,
        x: torch.Tensor,
        message: torch.Tensor,
        forget: torch.Tensor,
        gain: torch.Tensor,
    ) -> None:
        self.message_gates.append(
            (
                layer_index,
                pass_index,
                channel,
                x.detach().clone(),
                message.detach().clone(),
                forget.detach().clone(),
                gain.detach().clone(),
            )
        )

    def on_kv(self, layer_index: int, pass_index: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self.kvs.append((layer_index, pass_index, k.detach().clone(), v.detach().clone()))

    def on_moe_routing(
        self, layer_index: int, pass_index: int, chosen: torch.Tensor, weights: torch.Tensor, num_experts: int
    ) -> None:
        self.moe_routings.append((layer_index, pass_index, chosen.detach().clone(), weights.detach().clone(), num_experts))


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, engine_config())


def test_probe_seam_hooks_loop_layers_and_preserves_logits(model):
    config = engine_config()
    tokens = prompt()
    baseline = forward_model(config, model, tokens)

    capture = RawCaptureProbe()
    for method in ("on_attention_residual", "on_message_gate", "on_kv", "on_moe_routing"):
        assert hasattr(Probe, method) and callable(getattr(capture, method))
    probed = forward_model(config, model, tokens, probe=capture)
    assert torch.equal(probed, baseline)

    loop_layers = set(range(config.loop_layer_index_start, config.loop_layer_index_end))
    passes = set(range(config.loop_num_passes))

    # Only loop physical layers emit hook events, never prelude or coda layers.
    assert {item[0] for item in capture.attention_residuals} == loop_layers
    assert {item[0] for item in capture.message_gates} == loop_layers
    assert {item[0] for item in capture.kvs} == loop_layers
    assert {item[0] for item in capture.moe_routings} == loop_layers

    # Attention residual query names per (layer, pass): ("attn", "mlp") on local; ("q", "k", "v", "mlp") on global.
    names_by_layer_pass: dict[tuple[int, int], list[str]] = {}
    for layer_index, pass_index, name, _weights in capture.attention_residuals:
        names_by_layer_pass.setdefault((layer_index, pass_index), []).append(name)
    for layer_index in loop_layers:
        expected_names = ["q", "k", "v", "mlp"] if layer_index in config.global_layers else ["attn", "mlp"]
        for pass_index in passes:
            assert names_by_layer_pass[(layer_index, pass_index)] == expected_names

    # Message gates fire on passes 1 and 2 for channels attn, k, v, mlp, and never on pass 0.
    channels_by_layer_pass: dict[tuple[int, int], list[str]] = {}
    for layer_index, pass_index, channel, *_tensors in capture.message_gates:
        channels_by_layer_pass.setdefault((layer_index, pass_index), []).append(channel)
    assert {pass_index for _, pass_index, *_ in capture.message_gates} == {1, 2}
    for layer_index in loop_layers:
        for pass_index in (1, 2):
            assert channels_by_layer_pass[(layer_index, pass_index)] == ["attn", "k", "v", "mlp"]

    # K/V tensors arrive pre-cache with shape [batch, kv_heads, sequence, head_dim].
    seq_len = tokens.shape[1]
    assert len(capture.kvs) == len(loop_layers) * config.loop_num_passes
    for _layer_index, _pass_index, k, v in capture.kvs:
        assert k.shape == (1, config.num_key_value_heads, seq_len, config.head_dim)
        assert v.shape == (1, config.num_key_value_heads, seq_len, config.head_dim)

    # MoE routing emits chosen [tokens, k], weights [tokens, k], and num_experts == 6.
    assert len(capture.moe_routings) == len(loop_layers) * config.loop_num_passes
    for _layer_index, _pass_index, chosen, weights, num_experts in capture.moe_routings:
        assert chosen.shape == (seq_len, config.num_experts_per_tok)
        assert weights.shape == (seq_len, config.num_experts_per_tok)
        assert num_experts == 6


def test_probe_seam_chunked_prefill_emits_pre_cache_kv_and_preserves_logits(model):
    config = engine_config(prefill_chunk_size=5)
    tokens = prompt()
    baseline = prefill(config, model, tokens, Cache(config))

    capture = RawCaptureProbe()
    probed = prefill(config, model, tokens, Cache(config), probe=capture)
    assert torch.equal(probed, baseline)

    # Tokens of length 12 split into chunks of [5, 5, 2].
    loop_layers = set(range(config.loop_layer_index_start, config.loop_layer_index_end))
    kv_lengths_by_layer_pass: dict[tuple[int, int], list[int]] = {}
    for layer_index, pass_index, k, v in capture.kvs:
        assert k.shape[1] == config.num_key_value_heads
        assert k.shape[3] == config.head_dim
        assert k.shape == v.shape
        kv_lengths_by_layer_pass.setdefault((layer_index, pass_index), []).append(k.shape[2])

    for layer_index in loop_layers:
        for pass_index in range(config.loop_num_passes):
            assert kv_lengths_by_layer_pass[(layer_index, pass_index)] == [5, 5, 2]


def test_loop_telemetry_moe_routing_worked_example():
    config = engine_config()
    telemetry = LoopTelemetry(config)

    # Non-loop layers (0 prelude, 6 coda) must be ignored when called directly.
    telemetry.on_moe_routing(
        0, 0, torch.tensor([[0, 1, 2]]), torch.tensor([[1.0, 1.0, 1.0]]), num_experts=6
    )
    telemetry.on_moe_routing(
        6, 0, torch.tensor([[0, 1, 2]]), torch.tensor([[1.0, 1.0, 1.0]]), num_experts=6
    )

    # Layer 2, 2 tokens sent in 2 separate chunks (1 token then 1 token).
    # Weights are scaled by config.route_scale (3.0) to verify normalization before mass overlap.
    # Token 0:
    #   p0: [0, 1, 2] w=[0.5, 0.3, 0.2] * 3
    #   p1: [1, 2, 3] w=[0.4, 0.4, 0.2] * 3 -> inter(0,1)=2, union=4 -> J=0.5, R=2/3; mass p1_by_p0 = 0.4+0.4 = 0.8
    #   p2: [0, 3, 4] w=[0.6, 0.3, 0.1] * 3 -> inter(1,2)=1, union=5 -> J=0.2, R=1/3; inter(0,2)=1, union=5 -> J=0.2, R=1/3
    #                                          mass p2_by_p0 = 0.6; mass p2_by_p1 = 0.3; |p0 U p1 U p2| = |{0,1,2,3,4}| = 5
    # Token 1:
    #   p0: [0, 1, 2] w=[0.5, 0.3, 0.2] * 3
    #   p1: [0, 1, 2] w=[0.5, 0.3, 0.2] * 3 -> J(0,1)=1.0, R(0,1)=1.0, mass p1_by_p0 = 1.0
    #   p2: [3, 4, 5] w=[0.5, 0.3, 0.2] * 3 -> J(1,2)=0.0, R(1,2)=0.0, J(0,2)=0.0, R(0,2)=0.0
    #                                          mass p2_by_p0 = 0.0, mass p2_by_p1 = 0.0; |p0 U p1 U p2| = |{0,1,2,3,4,5}| = 6
    chunks_l2 = [
        {
            0: (torch.tensor([[0, 1, 2]]), torch.tensor([[0.5, 0.3, 0.2]]) * 3.0),
            1: (torch.tensor([[1, 2, 3]]), torch.tensor([[0.4, 0.4, 0.2]]) * 3.0),
            2: (torch.tensor([[0, 3, 4]]), torch.tensor([[0.6, 0.3, 0.1]]) * 3.0),
        },
        {
            0: (torch.tensor([[0, 1, 2]]), torch.tensor([[0.5, 0.3, 0.2]]) * 3.0),
            1: (torch.tensor([[0, 1, 2]]), torch.tensor([[0.5, 0.3, 0.2]]) * 3.0),
            2: (torch.tensor([[3, 4, 5]]), torch.tensor([[0.5, 0.3, 0.2]]) * 3.0),
        },
    ]
    for chunk in chunks_l2:
        for pass_index in (0, 1, 2):
            chosen, weights = chunk[pass_index]
            telemetry.on_moe_routing(2, pass_index, chosen, weights, num_experts=6)

    # Layer 3: 1 token where all passes pick the exact same experts [0, 1, 2].
    for pass_index in (0, 1, 2):
        telemetry.on_moe_routing(
            3, pass_index, torch.tensor([[0, 1, 2]]), torch.tensor([[0.5, 0.3, 0.2]]) * 3.0, num_experts=6
        )

    assert not telemetry._pending_routing

    summary = telemetry.summary()
    routing = summary["moe_routing"]
    assert set(routing["layers"].keys()) == {"2", "3"}

    l2 = routing["layers"]["2"]
    assert l2["pairwise"]["0_1"]["jaccard"]["mean"] == pytest.approx(0.75)
    assert l2["pairwise"]["0_1"]["jaccard"]["std"] == pytest.approx(0.25)
    assert l2["pairwise"]["0_1"]["recall"]["mean"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert l2["pairwise"]["1_2"]["jaccard"]["mean"] == pytest.approx(0.1)
    assert l2["pairwise"]["0_2"]["recall"]["mean"] == pytest.approx((1 / 3 + 0.0) / 2)

    assert l2["mass_overlap"]["p1_by_p0"]["mean"] == pytest.approx(0.9)
    assert l2["mass_overlap"]["p1_by_p0"]["std"] == pytest.approx(0.1)
    assert l2["mass_overlap"]["p2_by_p0"]["mean"] == pytest.approx(0.3)
    assert l2["mass_overlap"]["p2_by_p1"]["mean"] == pytest.approx(0.15)

    assert l2["union_size"]["mean"] == pytest.approx(5.5)
    assert l2["union_size"]["std"] == pytest.approx(0.5)
    assert l2["union_size"]["p50"] == pytest.approx(5.5)
    assert l2["union_size"]["p95"] == pytest.approx(5.95)
    assert l2["union_size"]["histogram"] == {"3": 0, "4": 0, "5": 1, "6": 1, "7": 0, "8": 0, "9": 0}

    # Layer 2 pass 0 selects [0,1,2] twice -> uniform over 3 experts -> entropy = log(3)/log(6).
    assert l2["passes"]["0"]["normalized_entropy"] == pytest.approx(math.log(3) / math.log(6))
    assert l2["passes"]["0"]["active_experts"] == 3
    # Layer 2 pass 2 selects [0,3,4] and [3,4,5]: counts {0:1, 3:2, 4:2, 5:1} over 6 total selections.
    counts_p2 = Counter([0, 3, 4, 3, 4, 5])
    entropy_p2 = -sum((c / 6) * math.log(c / 6) for c in counts_p2.values()) / math.log(6)
    assert l2["passes"]["2"]["normalized_entropy"] == pytest.approx(entropy_p2)
    assert l2["passes"]["2"]["active_experts"] == 4

    # Overall combines layer 2 (2 tokens) and layer 3 (1 token): union sizes [5, 6, 3].
    overall = routing["overall"]
    assert overall["pairwise"]["0_1"]["jaccard"]["mean"] == pytest.approx((0.5 + 1.0 + 1.0) / 3)
    assert overall["mass_overlap"]["p2_by_p0"]["mean"] == pytest.approx((0.6 + 0.0 + 1.0) / 3)
    assert overall["union_size"]["histogram"] == {"3": 1, "4": 0, "5": 1, "6": 1, "7": 0, "8": 0, "9": 0}
    assert overall["union_size"]["mean"] == pytest.approx((5 + 6 + 3) / 3)


def test_loop_telemetry_message_gates_worked_example():
    config = engine_config()
    telemetry = LoopTelemetry(config)

    # Non-loop layer ignored.
    telemetry.on_message_gate(
        1,
        1,
        "attn",
        torch.ones(1, 1, 2),
        torch.ones(1, 1, 2),
        torch.ones(1, 1, 2),
        torch.ones(1, 1, 2),
    )

    # Layer 2, pass 1, channel "attn" across 2 chunks (2 tokens + 1 token, hidden=2):
    # Token 0: x=[2, 0], message=[3, 0], forget=[0.0, 0.5], gain=[0.5, 0.0]
    #   cos = 1.0; ||gain*msg|| = 1.5, ||(1-forget)*x|| = 2.0 -> ratio = 0.75
    # Token 1: x=[1, 0], message=[0, 4], forget=[-0.5, 0.5], gain=[-0.5, 0.5]
    #   cos = 0.0; ||gain*msg|| = 2.0, ||(1-forget)*x|| = 1.5 -> ratio = 4/3
    # Token 2: x=[0, 2], message=[0, -5], forget=[0.0, 0.0], gain=[0.2, 0.2]
    #   cos = -1.0; ||gain*msg|| = 1.0, ||(1-forget)*x|| = 2.0 -> ratio = 0.5
    x1 = torch.tensor([[[2.0, 0.0], [1.0, 0.0]]])
    m1 = torch.tensor([[[3.0, 0.0], [0.0, 4.0]]])
    f1 = torch.tensor([[[0.0, 0.5], [-0.5, 0.5]]])
    g1 = torch.tensor([[[0.5, 0.0], [-0.5, 0.5]]])

    x2 = torch.tensor([[[0.0, 2.0]]])
    m2 = torch.tensor([[[0.0, -5.0]]])
    f2 = torch.tensor([[[0.0, 0.0]]])
    g2 = torch.tensor([[[0.2, 0.2]]])

    telemetry.on_message_gate(2, 1, "attn", x1, m1, f1, g1)
    telemetry.on_message_gate(2, 1, "attn", x2, m2, f2, g2)

    # Layer 3, pass 1, channel "attn": 1 token with forget=[0.2, -0.2], gain=[0.4, -0.4], cos=1.0, ratio=0.5.
    telemetry.on_message_gate(
        3,
        1,
        "attn",
        torch.tensor([[[4.0, 0.0]]]),
        torch.tensor([[[4.0, 0.0]]]),
        torch.tensor([[[0.2, -0.2]]]),
        torch.tensor([[[0.4, -0.4]]]),
    )

    # Compare against chunk-invariant one-shot telemetry for p95_abs precision.
    one_shot = LoopTelemetry(config)
    one_shot.on_message_gate(
        2,
        1,
        "attn",
        torch.cat([x1, x2], dim=1),
        torch.cat([m1, m2], dim=1),
        torch.cat([f1, f2], dim=1),
        torch.cat([g1, g2], dim=1),
    )

    summary = telemetry.summary()
    l2_attn = summary["message_gates"]["layers"]["2"]["1"]["attn"]
    one_shot_l2_attn = one_shot.summary()["message_gates"]["layers"]["2"]["1"]["attn"]
    assert l2_attn["forget"]["p95_abs"] == one_shot_l2_attn["forget"]["p95_abs"]
    assert l2_attn["gain"]["p95_abs"] == one_shot_l2_attn["gain"]["p95_abs"]
    for key in ("forget", "gain", "x_message_cosine", "relative_update_ratio"):
        for stat, val in l2_attn[key].items():
            assert val == pytest.approx(one_shot_l2_attn[key][stat], abs=1e-12)

    f_vals = torch.tensor([0.0, 0.5, -0.5, 0.5, 0.0, 0.0], dtype=torch.float64)
    g_vals = torch.tensor([0.5, 0.0, -0.5, 0.5, 0.2, 0.2], dtype=torch.float64)
    assert l2_attn["forget"]["mean"] == pytest.approx(f_vals.mean().item())
    assert l2_attn["forget"]["std"] == pytest.approx(f_vals.std(correction=0).item())
    assert l2_attn["forget"]["mean_abs"] == pytest.approx(f_vals.abs().mean().item())
    assert l2_attn["forget"]["p95_abs"] == pytest.approx(0.5, abs=2e-4)

    assert l2_attn["gain"]["mean"] == pytest.approx(g_vals.mean().item())
    assert l2_attn["gain"]["std"] == pytest.approx(g_vals.std(correction=0).item())
    assert l2_attn["gain"]["mean_abs"] == pytest.approx(g_vals.abs().mean().item())
    assert l2_attn["gain"]["p95_abs"] == pytest.approx(0.5, abs=2e-4)

    cos_vals = torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64)
    ratio_vals = torch.tensor([0.75, 4.0 / 3.0, 0.5], dtype=torch.float64)
    assert l2_attn["x_message_cosine"]["mean"] == pytest.approx(cos_vals.mean().item())
    assert l2_attn["x_message_cosine"]["std"] == pytest.approx(cos_vals.std(correction=0).item())
    assert l2_attn["relative_update_ratio"]["mean"] == pytest.approx(ratio_vals.mean().item())
    assert l2_attn["relative_update_ratio"]["std"] == pytest.approx(ratio_vals.std(correction=0).item())

    # Aggregated by_channel merges layers 2 and 3.
    agg = summary["message_gates"]["by_channel"]["1"]["attn"]
    all_f = torch.cat([f_vals, torch.tensor([0.2, -0.2], dtype=torch.float64)])
    assert agg["forget"]["mean"] == pytest.approx(all_f.mean().item())
    assert agg["forget"]["std"] == pytest.approx(all_f.std(correction=0).item())
    assert agg["forget"]["mean_abs"] == pytest.approx(all_f.abs().mean().item())
    all_cos = torch.tensor([1.0, 0.0, -1.0, 1.0], dtype=torch.float64)
    assert agg["x_message_cosine"]["mean"] == pytest.approx(all_cos.mean().item())
    assert agg["x_message_cosine"]["std"] == pytest.approx(all_cos.std(correction=0).item())


def test_loop_telemetry_kv_similarity_worked_example():
    config = engine_config()
    telemetry = LoopTelemetry(config)

    # Non-loop layer ignored.
    telemetry.on_kv(0, 0, torch.ones(1, 2, 2, 4), torch.ones(1, 2, 2, 4))

    # Build [batch=1, kv_heads=2, seq=2, head_dim=2] so head 0 and head 1 differ across tokens,
    # directly verifying transpose(1, 2) before flattening [tokens, kv_heads * head_dim].
    # Token 0 flattened: [1, 0, 0, 0]; Token 1 flattened: [0, 0, 1, 0].
    k0 = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]]])
    # Pass 1: Token 0 -> [0, 1, 0, 0] (orthogonal to k0, norm=1, diff norm=sqrt(2));
    #         Token 1 -> [0, 0, 2, 0] (aligned with k0, norm=2, diff norm=1).
    k1 = torch.tensor([[[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [2.0, 0.0]]]])
    # Pass 2: Token 0 -> [-1, 0, 0, 0] (anti-aligned with k0, norm=1, diff from k0=2, diff from k1=sqrt(2));
    #         Token 1 -> [0, 0, 2, 0] (same as k1: aligned with k0, identical to k1).
    k2 = torch.tensor([[[[-1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [2.0, 0.0]]]])

    v0 = k0 * 2.0
    v1 = k0 * 2.0
    v2 = k0 * 4.0

    # Local layer 2 emitted across 2 chunks of length 1.
    for t in (0, 1):
        telemetry.on_kv(2, 0, k0[:, :, t : t + 1], v0[:, :, t : t + 1])
        telemetry.on_kv(2, 1, k1[:, :, t : t + 1], v1[:, :, t : t + 1])
        telemetry.on_kv(2, 2, k2[:, :, t : t + 1], v2[:, :, t : t + 1])

    # Global layer 3 emitted in one shot where all passes match pass 0.
    for pass_index in (0, 1, 2):
        telemetry.on_kv(3, pass_index, k0, v0)

    assert not telemetry._pending_kv

    summary = telemetry.summary()
    kv = summary["kv_similarity"]
    l2 = kv["layers"]["2"]
    assert l2["layer_type"] == "local"
    assert kv["layers"]["3"]["layer_type"] == "global"

    # For k on layer 2, pair (0, 1): cosines [0.0, 1.0], rel_l2 [sqrt(2), 1.0].
    assert l2["0_1"]["k"]["cosine"]["mean"] == pytest.approx(0.5)
    assert l2["0_1"]["k"]["cosine"]["std"] == pytest.approx(0.5)
    assert l2["0_1"]["k"]["relative_l2"]["mean"] == pytest.approx((math.sqrt(2.0) + 1.0) / 2.0)
    assert l2["0_1"]["k"]["relative_l2"]["std"] == pytest.approx(abs(math.sqrt(2.0) - 1.0) / 2.0)

    # Pair (1, 2): Token 0 ([0,1,0,0] vs [-1,0,0,0]) cos=0, rel_l2=sqrt(2); Token 1 identical -> cos=1, rel_l2=0.
    assert l2["1_2"]["k"]["cosine"]["mean"] == pytest.approx(0.5)
    assert l2["1_2"]["k"]["relative_l2"]["mean"] == pytest.approx(math.sqrt(2.0) / 2.0)

    # Pair (0, 2): Token 0 cos=-1, rel_l2=2; Token 1 cos=1, rel_l2=1.
    assert l2["0_2"]["k"]["cosine"]["mean"] == pytest.approx(0.0)
    assert l2["0_2"]["k"]["cosine"]["std"] == pytest.approx(1.0)
    assert l2["0_2"]["k"]["relative_l2"]["mean"] == pytest.approx(1.5)
    assert l2["0_2"]["k"]["relative_l2"]["std"] == pytest.approx(0.5)

    # For v on layer 2: v0 == v1 (cos=1, rel_l2=0), v2 == 2 * v0 (cos=1, rel_l2=1).
    assert l2["0_1"]["v"]["cosine"]["mean"] == pytest.approx(1.0)
    assert l2["0_1"]["v"]["relative_l2"]["mean"] == pytest.approx(0.0)
    assert l2["1_2"]["v"]["relative_l2"]["mean"] == pytest.approx(1.0)
    assert l2["0_2"]["v"]["relative_l2"]["mean"] == pytest.approx(1.0)

    # Layer type split: local has only layer 2; global has only layer 3 (all cos=1, rel_l2=0).
    assert kv["by_layer_type"]["local"]["0_1"]["k"]["cosine"]["mean"] == pytest.approx(0.5)
    assert kv["by_layer_type"]["global"]["0_1"]["k"]["cosine"]["mean"] == pytest.approx(1.0)
    assert kv["by_layer_type"]["global"]["0_1"]["k"]["relative_l2"]["mean"] == pytest.approx(0.0)


def test_loop_telemetry_attention_residuals_worked_example():
    config = engine_config()
    telemetry = LoopTelemetry(config)

    # Non-loop layer ignored.
    telemetry.on_attention_residual(0, 0, "mlp", torch.tensor([[[0.5, 0.5]]]))

    # Layer 2 (opens block 1): attn sees [block_0, partial] (2 sources), mlp sees [block_0, block_1, partial] (3).
    w_attn_1 = torch.tensor([[[0.2, 0.8], [0.4, 0.6]]])
    w_attn_2 = torch.tensor([[[0.9, 0.1]]])
    telemetry.on_attention_residual(2, 0, "attn", w_attn_1)
    telemetry.on_attention_residual(2, 0, "attn", w_attn_2)

    w_mlp = torch.tensor([[[0.1, 0.2, 0.7], [0.4, 0.4, 0.2], [0.4, 0.0, 0.6]]])
    telemetry.on_attention_residual(2, 0, "mlp", w_mlp)

    # Layer 3 (global): q sees [block_0, block_1, partial].
    w_q = torch.tensor([[[0.25, 0.25, 0.5], [0.75, 0.25, 0.0]]])
    telemetry.on_attention_residual(3, 1, "q", w_q)

    residuals = telemetry.summary()["attention_residuals"]["layers"]
    assert set(residuals.keys()) == {"2", "3"}

    assert residuals["2"]["0"]["attn"] == pytest.approx({"block_0": 0.5, "partial": 0.5})
    assert residuals["2"]["0"]["mlp"] == pytest.approx({"block_0": 0.3, "block_1": 0.2, "partial": 0.5})
    assert residuals["3"]["1"]["q"] == pytest.approx({"block_0": 0.5, "block_1": 0.25, "partial": 0.25})


def _mean_std_dict(values: list[float] | torch.Tensor) -> dict[str, float]:
    tensor = values.to(torch.float64) if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(correction=0).item()),
    }


def _direct_summary_from_raw(config, capture: RawCaptureProbe) -> dict:
    """Independently recompute every LoopTelemetry metric directly from raw captured tensors."""
    loop_layers = list(range(config.loop_layer_index_start, config.loop_layer_index_end))
    global_set = set(config.global_layers)
    pairs = ((0, 1), (1, 2), (0, 2))
    causal_pairs = ((1, 0), (2, 0), (2, 1))

    # 1. MoE routing
    raw_routing: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, int]] = {}
    for layer_index, pass_index, chosen, weights, num_experts in capture.moe_routings:
        prev = raw_routing.get((layer_index, pass_index))
        if prev is None:
            raw_routing[(layer_index, pass_index)] = (chosen, weights, num_experts)
        else:
            raw_routing[(layer_index, pass_index)] = (
                torch.cat([prev[0], chosen], dim=0),
                torch.cat([prev[1], weights], dim=0),
                num_experts,
            )

    routing_layers: dict[str, dict] = {}
    overall_jaccards: dict[tuple[int, int], list[float]] = {p: [] for p in pairs}
    overall_recalls: dict[tuple[int, int], list[float]] = {p: [] for p in pairs}
    overall_mass: dict[tuple[int, int], list[float]] = {p: [] for p in causal_pairs}
    overall_unions: list[int] = []

    for layer_index in loop_layers:
        n_tokens = raw_routing[(layer_index, 0)][0].shape[0]
        token_sets = {
            p: [set(raw_routing[(layer_index, p)][0][t].tolist()) for t in range(n_tokens)]
            for p in range(config.loop_num_passes)
        }
        pairwise_out = {}
        for a, b in pairs:
            j_vals = [len(token_sets[a][t] & token_sets[b][t]) / len(token_sets[a][t] | token_sets[b][t]) for t in range(n_tokens)]
            r_vals = [len(token_sets[a][t] & token_sets[b][t]) / len(token_sets[b][t]) for t in range(n_tokens)]
            overall_jaccards[(a, b)].extend(j_vals)
            overall_recalls[(a, b)].extend(r_vals)
            pairwise_out[f"{a}_{b}"] = {"jaccard": _mean_std_dict(j_vals), "recall": _mean_std_dict(r_vals)}

        mass_out = {}
        for target_p, source_p in causal_pairs:
            chosen_t, weights_t, _ = raw_routing[(layer_index, target_p)]
            w_norm = weights_t.double() / (weights_t.double().sum(dim=-1, keepdim=True) + 1e-20)
            m_vals = []
            for t in range(n_tokens):
                src = token_sets[source_p][t]
                m_vals.append(sum(float(w_norm[t, j].item()) for j, e in enumerate(chosen_t[t].tolist()) if e in src))
            overall_mass[(target_p, source_p)].extend(m_vals)
            mass_out[f"p{target_p}_by_p{source_p}"] = _mean_std_dict(m_vals)

        unions = [len(token_sets[0][t] | token_sets[1][t] | token_sets[2][t]) for t in range(n_tokens)]
        overall_unions.extend(unions)
        union_t = torch.tensor(unions, dtype=torch.float64)
        k_min = config.num_experts_per_tok
        k_max = config.loop_num_passes * k_min
        hist_counts = Counter(unions)
        union_out = {
            "mean": float(union_t.mean().item()),
            "std": float(union_t.std(correction=0).item()),
            "p50": float(torch.quantile(union_t, 0.50).item()),
            "p95": float(torch.quantile(union_t, 0.95).item()),
            "histogram": {str(sz): hist_counts.get(sz, 0) for sz in range(k_min, k_max + 1)},
        }

        passes_out = {}
        for p in range(config.loop_num_passes):
            chosen_p, _, num_experts = raw_routing[(layer_index, p)]
            counts = Counter(chosen_p.reshape(-1).tolist())
            total = chosen_p.numel()
            entropy = -sum((c / total) * math.log(c / total) for c in counts.values()) / math.log(num_experts)
            passes_out[str(p)] = {"normalized_entropy": entropy, "active_experts": len(counts)}

        routing_layers[str(layer_index)] = {
            "pairwise": pairwise_out,
            "mass_overlap": mass_out,
            "union_size": union_out,
            "passes": passes_out,
        }

    overall_union_t = torch.tensor(overall_unions, dtype=torch.float64)
    overall_hist_counts = Counter(overall_unions)
    overall_routing = {
        "pairwise": {
            f"{a}_{b}": {
                "jaccard": _mean_std_dict(overall_jaccards[(a, b)]),
                "recall": _mean_std_dict(overall_recalls[(a, b)]),
            }
            for a, b in pairs
        },
        "mass_overlap": {
            f"p{t}_by_p{s}": _mean_std_dict(overall_mass[(t, s)]) for t, s in causal_pairs
        },
        "union_size": {
            "mean": float(overall_union_t.mean().item()),
            "std": float(overall_union_t.std(correction=0).item()),
            "p50": float(torch.quantile(overall_union_t, 0.50).item()),
            "p95": float(torch.quantile(overall_union_t, 0.95).item()),
            "histogram": {
                str(sz): overall_hist_counts.get(sz, 0)
                for sz in range(config.num_experts_per_tok, config.loop_num_passes * config.num_experts_per_tok + 1)
            },
        },
    }

    # 2. Message gates
    raw_gates: dict[tuple[int, int, str], list[tuple[torch.Tensor, ...]]] = {}
    for layer_index, pass_index, channel, x, msg, f, g in capture.message_gates:
        raw_gates.setdefault((layer_index, pass_index, channel), []).append((x, msg, f, g))

    def gate_metrics(chunks: list[tuple[torch.Tensor, ...]]) -> dict:
        xs = torch.cat([c[0].reshape(-1, c[0].shape[-1]) for c in chunks], dim=0).double()
        ms = torch.cat([c[1].reshape(-1, c[1].shape[-1]) for c in chunks], dim=0).double()
        fs = torch.cat([c[2].reshape(-1, c[2].shape[-1]) for c in chunks], dim=0).double()
        gs = torch.cat([c[3].reshape(-1, c[3].shape[-1]) for c in chunks], dim=0).double()
        cos = F.cosine_similarity(xs, ms, dim=-1, eps=1e-8)
        ratio = torch.linalg.vector_norm(gs * ms, dim=-1) / (torch.linalg.vector_norm((1.0 - fs) * xs, dim=-1) + 1e-8)
        return {
            "forget": {
                "mean": float(fs.mean().item()),
                "std": float(fs.std(correction=0).item()),
                "mean_abs": float(fs.abs().mean().item()),
                "p95_abs": float(torch.quantile(fs.abs().reshape(-1), 0.95).item()),
            },
            "gain": {
                "mean": float(gs.mean().item()),
                "std": float(gs.std(correction=0).item()),
                "mean_abs": float(gs.abs().mean().item()),
                "p95_abs": float(torch.quantile(gs.abs().reshape(-1), 0.95).item()),
            },
            "x_message_cosine": _mean_std_dict(cos),
            "relative_update_ratio": _mean_std_dict(ratio),
        }

    gate_layers: dict[str, dict[str, dict[str, dict]]] = {}
    by_channel_chunks: dict[tuple[int, str], list[tuple[torch.Tensor, ...]]] = {}
    for (layer_index, pass_index, channel), chunks in sorted(raw_gates.items()):
        gate_layers.setdefault(str(layer_index), {}).setdefault(str(pass_index), {})[channel] = gate_metrics(chunks)
        by_channel_chunks.setdefault((pass_index, channel), []).extend(chunks)
    gate_by_channel: dict[str, dict[str, dict]] = {}
    for (pass_index, channel), chunks in sorted(by_channel_chunks.items()):
        gate_by_channel.setdefault(str(pass_index), {})[channel] = gate_metrics(chunks)

    # 3. KV similarity
    raw_kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_index, pass_index, k, v in capture.kvs:
        kf = k.transpose(1, 2).reshape(-1, k.shape[1] * k.shape[3]).double()
        vf = v.transpose(1, 2).reshape(-1, v.shape[1] * v.shape[3]).double()
        prev = raw_kv.get((layer_index, pass_index))
        raw_kv[(layer_index, pass_index)] = (kf, vf) if prev is None else (
            torch.cat([prev[0], kf], dim=0),
            torch.cat([prev[1], vf], dim=0),
        )

    def kv_pair_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
        cos = F.cosine_similarity(a, b, dim=-1, eps=1e-8)
        rel = torch.linalg.vector_norm(b - a, dim=-1) / (torch.linalg.vector_norm(a, dim=-1) + 1e-8)
        return {"cosine": _mean_std_dict(cos), "relative_l2": _mean_std_dict(rel)}

    kv_layers_out: dict[str, dict] = {}
    type_pairs: dict[str, dict[tuple[int, int], dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]]]] = {
        "local": {p: {"k": ([], []), "v": ([], [])} for p in pairs},
        "global": {p: {"k": ([], []), "v": ([], [])} for p in pairs},
    }
    for layer_index in loop_layers:
        layer_type = "global" if layer_index in global_set else "local"
        layer_dict: dict[str, object] = {"layer_type": layer_type}
        for a, b in pairs:
            ka, va = raw_kv[(layer_index, a)]
            kb, vb = raw_kv[(layer_index, b)]
            layer_dict[f"{a}_{b}"] = {"k": kv_pair_metrics(ka, kb), "v": kv_pair_metrics(va, vb)}
            type_pairs[layer_type][(a, b)]["k"][0].append(ka)
            type_pairs[layer_type][(a, b)]["k"][1].append(kb)
            type_pairs[layer_type][(a, b)]["v"][0].append(va)
            type_pairs[layer_type][(a, b)]["v"][1].append(vb)
        kv_layers_out[str(layer_index)] = layer_dict

    kv_by_type = {
        kind: {
            f"{a}_{b}": {
                name: kv_pair_metrics(torch.cat(lists[0], dim=0), torch.cat(lists[1], dim=0))
                for name, lists in type_pairs[kind][(a, b)].items()
            }
            for a, b in pairs
        }
        for kind in ("local", "global")
    }

    # 4. Attention residuals
    raw_res: dict[tuple[int, int, str], list[torch.Tensor]] = {}
    for layer_index, pass_index, name, w in capture.attention_residuals:
        raw_res.setdefault((layer_index, pass_index, name), []).append(w.reshape(-1, w.shape[-1]).double())
    res_layers: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for (layer_index, pass_index, name), chunks in sorted(raw_res.items()):
        means = torch.cat(chunks, dim=0).mean(dim=0).tolist()
        labels = [*(f"block_{i}" for i in range(len(means) - 1)), "partial"]
        res_layers.setdefault(str(layer_index), {}).setdefault(str(pass_index), {})[name] = {
            label: float(val) for label, val in zip(labels, means)
        }

    return {
        "moe_routing": {"layers": routing_layers, "overall": overall_routing},
        "message_gates": {"layers": gate_layers, "by_channel": gate_by_channel},
        "kv_similarity": {"layers": kv_layers_out, "by_layer_type": kv_by_type},
        "attention_residuals": {"layers": res_layers},
    }


def _assert_summaries_close(actual: dict, expected: dict, *, abs_tol: float = 1e-10, p95_tol: float = 2e-4) -> None:
    """Recursively compare telemetry summaries with exact checks for discrete fields and tolerances for floats."""
    assert set(actual.keys()) == set(expected.keys())
    for key, a_val in actual.items():
        e_val = expected[key]
        if isinstance(e_val, dict):
            _assert_summaries_close(a_val, e_val, abs_tol=abs_tol, p95_tol=p95_tol)
        elif isinstance(e_val, (int, str, list)):
            assert a_val == e_val, f"mismatch at {key}: {a_val!r} != {e_val!r}"
        else:
            tol = p95_tol if key == "p95_abs" else abs_tol
            assert a_val == pytest.approx(e_val, abs=tol), f"mismatch at {key}: {a_val} vs {e_val}"


def test_loop_telemetry_preserves_logits_and_matches_direct_recomputation(model):
    config = engine_config()
    tokens = prompt()
    baseline = forward_model(config, model, tokens)

    capture = RawCaptureProbe()
    captured_logits = forward_model(config, model, tokens, probe=capture)
    telemetry = LoopTelemetry(config)
    probed_logits = forward_model(config, model, tokens, probe=telemetry)

    assert torch.equal(captured_logits, baseline)
    assert torch.equal(probed_logits, baseline)
    assert not telemetry._pending_routing
    assert not telemetry._pending_kv

    summary = telemetry.summary()
    assert summary["loop_layers"] == [2, 3, 4, 5]
    assert summary["global_loop_layers"] == [3, 5]
    assert summary["local_loop_layers"] == [2, 4]
    assert summary["loop_num_passes"] == 3
    assert summary["tokens"] == tokens.shape[1]

    expected = _direct_summary_from_raw(config, capture)
    for section in ("moe_routing", "message_gates", "kv_similarity", "attention_residuals"):
        _assert_summaries_close(summary[section], expected[section], abs_tol=1e-10, p95_tol=2e-4)


def test_loop_telemetry_chunked_prefill_matches_one_shot(model):
    tokens = prompt()
    one_shot_config = engine_config()
    one_shot_telemetry = LoopTelemetry(one_shot_config)
    one_shot_logits = forward_model(one_shot_config, model, tokens, probe=one_shot_telemetry)

    chunked_config = engine_config(prefill_chunk_size=5)
    baseline_prefill = prefill(chunked_config, model, tokens, Cache(chunked_config))
    chunked_telemetry = LoopTelemetry(chunked_config)
    probed_prefill = prefill(chunked_config, model, tokens, Cache(chunked_config), probe=chunked_telemetry)

    assert torch.equal(probed_prefill, baseline_prefill)
    assert (probed_prefill - one_shot_logits[:, -1:]).abs().max().item() <= 1e-4
    assert not chunked_telemetry._pending_routing
    assert not chunked_telemetry._pending_kv

    _assert_summaries_close(chunked_telemetry.summary(), one_shot_telemetry.summary(), abs_tol=1e-5, p95_tol=2e-4)


def test_loop_telemetry_blocks_of_three_direct_and_chunked(tmp_path):
    config = engine_config(**BLOCKS_OF_THREE, prefill_chunk_size=5)
    ckpt = save_checkpoint(reference_model(**BLOCKS_OF_THREE), tmp_path)
    wide_model = load_model(ckpt, config)
    tokens = prompt()

    baseline = forward_model(config, wide_model, tokens)
    capture = RawCaptureProbe()
    forward_model(config, wide_model, tokens, probe=capture)
    one_shot_telemetry = LoopTelemetry(config)
    probed = forward_model(config, wide_model, tokens, probe=one_shot_telemetry)
    assert torch.equal(probed, baseline)

    summary = one_shot_telemetry.summary()
    assert summary["loop_layers"] == [3, 4, 5, 6, 7, 8]
    assert summary["global_loop_layers"] == [5, 8]
    assert summary["local_loop_layers"] == [3, 4, 6, 7]

    # Check block-source labels for block-opening vs non-block-opening loop layers.
    res = summary["attention_residuals"]["layers"]
    assert list(res["3"]["0"]["attn"].keys()) == ["block_0", "partial"]
    assert list(res["3"]["0"]["mlp"].keys()) == ["block_0", "block_1", "partial"]
    assert list(res["4"]["0"]["attn"].keys()) == ["block_0", "block_1", "partial"]
    assert list(res["5"]["0"]["q"].keys()) == ["block_0", "block_1", "partial"]
    assert list(res["6"]["0"]["attn"].keys()) == ["block_0", "block_1", "partial"]
    assert list(res["6"]["0"]["mlp"].keys()) == ["block_0", "block_1", "block_2", "partial"]
    assert list(res["7"]["0"]["attn"].keys()) == ["block_0", "block_1", "block_2", "partial"]

    expected = _direct_summary_from_raw(config, capture)
    for section in ("moe_routing", "message_gates", "kv_similarity", "attention_residuals"):
        _assert_summaries_close(summary[section], expected[section], abs_tol=1e-10, p95_tol=2e-4)

    chunked_telemetry = LoopTelemetry(config)
    prefill(config, wide_model, tokens, Cache(config), probe=chunked_telemetry)
    _assert_summaries_close(chunked_telemetry.summary(), summary, abs_tol=1e-5, p95_tol=2e-4)


def test_loop_telemetry_json_roundtrip_empty_and_with_interventions(model):
    config = engine_config(prefill_chunk_size=5)
    tokens = prompt()

    # Empty telemetry still serializes cleanly without NaNs or errors.
    empty_summary = LoopTelemetry(config).summary()
    empty_json = json.dumps(empty_summary, allow_nan=False)
    assert json.loads(empty_json) == empty_summary

    # Populated telemetry serializes cleanly to compact JSON (no raw per-token arrays).
    telemetry = LoopTelemetry(config)
    prefill(config, model, tokens, Cache(config), probe=telemetry)
    summary = telemetry.summary()
    encoded = json.dumps(summary, allow_nan=False)
    assert json.loads(encoded) == summary
    assert len(encoded) < 50_000

    # Works cleanly alongside KV-sharing interventions without leaking per-chunk pending buffers.
    interventions = Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="global")
    baseline_int = prefill(config, model, tokens, Cache(config), interventions=interventions)
    int_telemetry = LoopTelemetry(config)
    probed_int = prefill(config, model, tokens, Cache(config), interventions=interventions, probe=int_telemetry)
    assert torch.equal(probed_int, baseline_int)
    assert not int_telemetry._pending_kv
    assert not int_telemetry._pending_routing
    assert json.loads(json.dumps(int_telemetry.summary(), allow_nan=False)) == int_telemetry.summary()
