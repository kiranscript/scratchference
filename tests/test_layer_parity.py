import pytest
import torch
from tiny import SEQUENCE_LENGTH, engine_config, run_reference
from tolerances import LAYER_PARITY_MAX_ABS_DIFF

from scratchference.layer import forward_layer
from scratchference.loading import load_layer


def capture_layer_application(reference, layer_index, first_position=0):
    """Run the whole reference and keep what one physical layer received and returned on its first application."""
    [calls] = run_reference(reference, [reference.model.layers[layer_index]], first_position)
    (hidden_states, block_states), kwargs, output = calls[0]
    return hidden_states, block_states, kwargs["position_ids"][0], output


# Physical layer 0 opens a block and has no attention-input residual. Layer 1 has both residuals and adds its
# input. Layer 6, in the coda, opens a later block, so it has an attention-input residual and still saves its input.
# Layer 7 is global.
@pytest.mark.parametrize("layer_index", [0, 1, 6, 7])
def test_non_looped_layer_parity(reference, checkpoint, layer_index):
    hidden_states, block_states, positions, expected = capture_layer_application(reference, layer_index)
    config = engine_config()
    layer = load_layer(checkpoint, config, layer_index)

    actual = forward_layer(config, layer, hidden_states, block_states, positions, pass_index=0)

    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF


# A global layer log-scales by token position, but measures distance by place in the sequence.
def test_global_layer_parity_when_positions_start_past_zero(reference, checkpoint):
    hidden_states, block_states, positions, expected = capture_layer_application(reference, 7, first_position=20)
    config = engine_config()
    layer = load_layer(checkpoint, config, 7)

    actual = forward_layer(config, layer, hidden_states, block_states, positions)

    assert positions[0].item() == 20
    assert (actual - expected).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF


# The reference reads a gap as the start of another packed sequence, which the engine doesn't support.
@pytest.mark.parametrize("positions", [torch.arange(SEQUENCE_LENGTH) * 2, torch.arange(SEQUENCE_LENGTH - 1)])
def test_layer_rejects_positions_that_are_not_one_consecutive_run(reference, checkpoint, positions):
    hidden_states, block_states, _, _ = capture_layer_application(reference, 0)
    config = engine_config()
    layer = load_layer(checkpoint, config, 0)

    with pytest.raises(ValueError, match="consecutive"):
        forward_layer(config, layer, hidden_states, block_states, positions)


@pytest.mark.parametrize("positions", [torch.arange(2), torch.empty(0, dtype=torch.long)])
def test_single_token_layer_rejects_wrong_positions_shape(reference, checkpoint, positions):
    hidden_states, block_states, _, _ = capture_layer_application(reference, 0)
    config = engine_config()
    layer = load_layer(checkpoint, config, 0)

    with pytest.raises(ValueError, match="consecutive"):
        forward_layer(config, layer, hidden_states[:, :1], block_states[:, :1], positions)


@pytest.mark.parametrize("seq_len", [1, 2])
@pytest.mark.parametrize("layer_index", [0, 3])
def test_batched_moe_matches_loop_path_on_tiny_layer(checkpoint, seq_len, layer_index):
    from scratchference.layer import moe

    config = engine_config()
    layer = load_layer(checkpoint, config, layer_index)
    x = torch.randn(1, seq_len, config.hidden_size, generator=torch.Generator().manual_seed(7))

    loop_out = moe(config, layer, x, batched=False)
    batched_out = moe(config, layer, x, batched=True)
    assert (batched_out - loop_out).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF

    # Covers top_k override, shared_chosen, record_chosen, and on_routing hooks.
    chosen_log, routing_log = [], []
    loop_top1 = moe(config, layer, x, top_k=1, batched=False)
    batched_top1 = moe(
        config,
        layer,
        x,
        top_k=1,
        record_chosen=chosen_log.append,
        on_routing=lambda c, m, n: routing_log.append((c, m, n)),
        batched=True,
    )
    assert (batched_top1 - loop_top1).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF
    assert len(chosen_log) == 1 and len(routing_log) == 1
    reused = moe(config, layer, x, shared_chosen=chosen_log[0], batched=True)
    assert torch.equal(reused, batched_top1)


def test_whole_model_decode_with_batched_moe_matches_loop_path(checkpoint, monkeypatch):
    from functools import partial
    from scratchference import layer as layer_mod
    from scratchference.cache import Cache
    from scratchference.interventions import Interventions
    from scratchference.loading import load_model
    from scratchference.model import forward_model
    from tiny import prompt
    from tolerances import MODEL_PARITY_MAX_ABS_DIFF

    config = engine_config()
    model = load_model(checkpoint, config)
    tokens = prompt()

    for interventions in (
        None,
        Interventions(loop_top_k=(3, 1, 2)),
        Interventions(route_reuse_source=((1, 0),)),
    ):
        expected = forward_model(config, model, tokens, interventions=interventions)
        cache = Cache(config)
        with monkeypatch.context() as m:
            m.setattr(layer_mod, "moe", partial(layer_mod.moe, batched=True))
            pieces = [
                forward_model(config, model, tok, cache, interventions=interventions)
                for tok in tokens.split(1, dim=1)
            ]
            actual = torch.cat(pieces, dim=1)
        assert (actual - expected).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF
