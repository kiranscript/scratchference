"""Surgical loop interventions: default identity, chunk/cache parity, KV-memory savings, routing reuse and validation."""

import pytest
import torch
from tiny import BLOCKS_OF_THREE, engine_config, prompt, reference_model, save_checkpoint
from tolerances import MODEL_PARITY_MAX_ABS_DIFF

from scratchference.cache import Cache
from scratchference.interventions import Interventions
from scratchference.loading import load_model
from scratchference.model import forward_model, prefill

# Every Track 1 and Track 3 intervention mode, adapted to the tiny config's 3-of-6 experts.
ALL_MODES = [
    pytest.param(Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"), id="kv_p1_to_p23_all"),
    pytest.param(Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="local"), id="kv_p1_to_p23_local"),
    pytest.param(Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="global"), id="kv_p1_to_p23_global"),
    pytest.param(Interventions(kv_share_source=((2, 1),), kv_share_scope="all"), id="kv_p2_to_p3_all"),
    pytest.param(Interventions(kv_share_source=((2, 1),), kv_share_scope="global"), id="kv_p2_to_p3_global"),
    pytest.param(Interventions(bypass_message_gates=frozenset({"attn"})), id="bypass_gate_attn"),
    pytest.param(Interventions(bypass_message_gates=frozenset({"k"})), id="bypass_gate_k"),
    pytest.param(Interventions(bypass_message_gates=frozenset({"v"})), id="bypass_gate_v"),
    pytest.param(Interventions(bypass_message_gates=frozenset({"mlp"})), id="bypass_gate_mlp"),
    pytest.param(Interventions(bypass_message_gates=frozenset({"attn", "k", "v", "mlp"})), id="bypass_gate_all"),
    pytest.param(Interventions(loop_block_residual="drop_prelude"), id="block_res_drop_prelude"),
    pytest.param(Interventions(loop_block_residual="latest_only"), id="block_res_latest_only"),
    pytest.param(Interventions(loop_top_k=(3, 1, 1)), id="topk_3_1_1"),
    pytest.param(Interventions(loop_top_k=(1, 1, 3)), id="topk_1_1_3"),
    pytest.param(Interventions(loop_top_k=(1, 2, 2)), id="topk_1_2_2"),
    pytest.param(Interventions(loop_top_k=(2, 2, 2)), id="topk_2_2_2"),
    pytest.param(Interventions(route_reuse_source=((1, 0), (2, 0))), id="route_p1_to_p23"),
    pytest.param(Interventions(route_reuse_source=((2, 1),)), id="route_p2_to_p3"),
]


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, engine_config())


@pytest.fixture(scope="module")
def baseline_logits(model):
    return forward_model(engine_config(), model, prompt())


def run_in_pieces(config, model, token_ids, lengths, interventions):
    cache = Cache(config)
    pieces = token_ids.split(lengths, dim=1)
    return torch.cat(
        [forward_model(config, model, piece, cache, interventions=interventions) for piece in pieces], dim=1
    )


def test_default_interventions_match_unmodified_model_bit_for_bit(model, baseline_logits):
    actual = forward_model(engine_config(), model, prompt(), interventions=Interventions())

    assert torch.equal(actual, baseline_logits)


@pytest.mark.parametrize("interventions", ALL_MODES)
def test_every_intervention_changes_logits_and_matches_across_chunking_and_decode(
    model, baseline_logits, interventions
):
    config = engine_config(prefill_chunk_size=5)
    tokens = prompt()

    one_shot = forward_model(config, model, tokens, interventions=interventions)
    chunked = run_in_pieces(config, model, tokens, [5, 1, 4, 2], interventions)
    decoded = run_in_pieces(config, model, tokens, [1] * tokens.shape[1], interventions)
    prefilled_last = prefill(config, model, tokens, Cache(config), interventions=interventions)

    # Confirm the intervention is live rather than a silent no-op.
    assert (one_shot - baseline_logits).abs().max().item() > 1e-3
    assert (chunked - one_shot).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF
    assert (decoded - one_shot).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF
    assert (prefilled_last - one_shot[:, -1:]).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF


def test_distinct_variants_produce_distinct_logits(model):
    config = engine_config()
    tokens = prompt()
    pairs = [
        (
            Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="local"),
            Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="global"),
        ),
        (
            Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"),
            Interventions(kv_share_source=((2, 1),), kv_share_scope="all"),
        ),
        (
            Interventions(loop_block_residual="drop_prelude"),
            Interventions(loop_block_residual="latest_only"),
        ),
        (
            Interventions(loop_top_k=(3, 1, 1)),
            Interventions(loop_top_k=(1, 1, 3)),
        ),
        (
            Interventions(route_reuse_source=((1, 0), (2, 0))),
            Interventions(route_reuse_source=((2, 1),)),
        ),
    ]
    for first, second in pairs:
        out_first = forward_model(config, model, tokens, interventions=first)
        out_second = forward_model(config, model, tokens, interventions=second)
        assert (out_first - out_second).abs().max().item() > 1e-3


def test_kv_sharing_allocates_no_kv_cache_for_shared_layer_applications(model):
    config = engine_config(prefill_chunk_size=5)
    interventions = Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="global")
    cache = Cache(config)

    prefill(config, model, prompt(), cache, interventions=interventions)

    # Loop global layers are 3 and 5: passes 1 and 2 must hold no KV tensors, while keeping their own short convs.
    for layer_index in (3, 5):
        assert cache.layer_application(layer_index, 0)._keys_values is not None
        for shared_pass in (1, 2):
            entry = cache.layer_application(layer_index, shared_pass)
            assert entry._keys_values is None
            assert set(entry._convolution_inputs) == {"attn", "mlp"}
    # Loop local layers (2 and 4) were not shared under scope="global", so every pass keeps its own KV.
    for layer_index in (2, 4):
        for pass_index in (0, 1, 2):
            assert cache.layer_application(layer_index, pass_index)._keys_values is not None


def test_route_reuse_invokes_only_the_source_pass_experts(model, monkeypatch):
    config = engine_config()
    interventions = Interventions(route_reuse_source=((1, 0), (2, 0)))
    called: dict[int, list[set[int]]] = {i: [] for i in range(config.loop_layer_index_start, config.loop_layer_index_end)}

    for layer_index in called:
        layer = model.layers[layer_index]
        original = layer.experts.float_weights
        current: set[int] = set()

        def tracked(indices, _orig=original, _cur=current):
            _cur.update(indices)
            return _orig(indices)

        monkeypatch.setattr(layer.experts, "float_weights", tracked)
        # Flush the set at the end of each layer application via `observe` below.
        called[layer_index] = [current]

    per_pass: dict[tuple[int, int], set[int]] = {}

    def observe(app):
        if app.layer_index in called:
            per_pass[(app.layer_index, app.pass_index)] = set(called[app.layer_index][0])
            called[app.layer_index][0].clear()

    forward_model(config, model, prompt(), observe=observe, interventions=interventions)

    for layer_index in range(config.loop_layer_index_start, config.loop_layer_index_end):
        pass0 = per_pass[(layer_index, 0)]
        assert len(pass0) > 0
        assert per_pass[(layer_index, 1)] == pass0
        assert per_pass[(layer_index, 2)] == pass0


def test_interventions_on_blocks_of_three_keep_chunk_parity(tmp_path):
    """Checks non-block-opening local loop layers (layers 4 and 7 in BLOCKS_OF_THREE)."""
    config = engine_config(**BLOCKS_OF_THREE, prefill_chunk_size=5)
    ref = reference_model(**BLOCKS_OF_THREE)
    ckpt = save_checkpoint(ref, tmp_path)
    wide_model = load_model(ckpt, config)
    tokens = prompt()

    for interventions in (
        Interventions(kv_share_source=((1, 0), (2, 0)), kv_share_scope="all"),
        Interventions(loop_block_residual="latest_only"),
        Interventions(loop_top_k=(3, 1, 2)),
    ):
        one_shot = forward_model(config, wide_model, tokens, interventions=interventions)
        chunked = run_in_pieces(config, wide_model, tokens, [5, 4, 3], interventions)
        assert (chunked - one_shot).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"kv_share_source": ((0, 0),)}, "0 <= source_pass < target_pass"),
        ({"kv_share_source": ((1, 2),)}, "0 <= source_pass < target_pass"),
        ({"kv_share_source": ((2, 0), (2, 1))}, "more than once"),
        ({"kv_share_source": ((1, 0), (2, 1))}, "chain"),
        ({"kv_share_scope": "invalid"}, "kv_share_scope"),
        ({"bypass_message_gates": frozenset({"bogus"})}, "unknown message-gate channels"),
        ({"loop_block_residual": "invalid"}, "loop_block_residual"),
        ({"loop_top_k": (3, 0, 3)}, "at least 1"),
        ({"route_reuse_source": ((1, 0), (2, 1))}, "chain"),
        ({"route_reuse_source": ((1, 0),), "loop_top_k": (3, 2, 3)}, "conflicts"),
    ],
)
def test_invalid_interventions_are_rejected_at_construction(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Interventions(**kwargs)


def test_config_mismatched_interventions_are_rejected_before_running(model):
    config = engine_config()
    with pytest.raises(ValueError, match="outside 3 passes"):
        forward_model(config, model, prompt(), interventions=Interventions(kv_share_source=((3, 0),)))
    with pytest.raises(ValueError, match="3 entries"):
        forward_model(config, model, prompt(), interventions=Interventions(loop_top_k=(2, 2)))
    with pytest.raises(ValueError, match="exceeds the 6 experts"):
        forward_model(config, model, prompt(), interventions=Interventions(loop_top_k=(7, 3, 3)))
