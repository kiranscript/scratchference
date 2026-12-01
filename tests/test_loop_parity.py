import pytest
from tiny import engine_config, run_reference
from tolerances import LAYER_PARITY_MAX_ABS_DIFF, MESSAGE_PARITY_MAX_ABS_DIFF

from scratchference.layer import forward_layer, loop_messages
from scratchference.loading import load_layer


def capture_pass(reference, layer_index, pass_index):
    """What a loop layer of the reference received and returned on one pass."""
    [calls] = run_reference(reference, [reference.model.layers[layer_index]])
    assert len(calls) == reference.config.loop_num_passes
    args, kwargs, output = calls[pass_index]
    # The reference passes messages as a third argument, from the second pass on.
    hidden_states, block_states, messages = args if len(args) == 3 else (*args, None)
    return hidden_states, block_states, messages, kwargs["position_ids"][0], output


# Of the loop's layers, 2 and 4 are local and each opens a block, and 3 and 5 are global.
@pytest.mark.parametrize("pass_index", [0, 1, 2])
@pytest.mark.parametrize("layer_index", [2, 3, 4, 5])
def test_loop_layer_parity(reference, checkpoint, layer_index, pass_index):
    hidden_states, block_states, messages, positions, expected = capture_pass(reference, layer_index, pass_index)
    config = engine_config()
    layer = load_layer(checkpoint, config, layer_index)

    actual = forward_layer(config, layer, hidden_states, block_states, positions, pass_index, messages)

    assert (messages is None) == (pass_index == 0)
    assert (actual - expected).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF


@pytest.mark.parametrize("pass_index", [1, 2])
@pytest.mark.parametrize("layer_index", [2, 3, 4, 5])
def test_message_parity(reference, checkpoint, layer_index, pass_index):
    config = engine_config()
    loop = reference.model.layers[config.loop_layer_index_start : config.loop_layer_index_end]
    last_layer_calls, message_calls = run_reference(reference, [loop[-1], reference.model.message_input])
    # The last loop layer opens no block, so what it received holds every state saved up to the end of its pass.
    (_, block_states, *_), _, final_state = last_layer_calls[pass_index - 1]
    # One state from the prelude and two from inside the loop, so each query has two sources: one block state and
    # the final partial state. With only one source it would return that source whatever its weights.
    assert block_states.shape[-2] == 3
    # The reference computes messages for the loop's layers in order, pass after pass.
    expected = message_calls[(pass_index - 1) * len(loop) + layer_index - config.loop_layer_index_start][2]
    layer = load_layer(checkpoint, config, layer_index)

    actual = loop_messages(config, layer, block_states, final_state)

    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() <= MESSAGE_PARITY_MAX_ABS_DIFF


# Without its messages a later pass would still run, and be wrong.
@pytest.mark.parametrize("pass_index, give_messages", [(1, False), (0, True)])
def test_layer_rejects_messages_that_do_not_fit_the_pass(reference, checkpoint, pass_index, give_messages):
    hidden_states, block_states, messages, positions, _ = capture_pass(reference, 2, 1)
    config = engine_config()
    layer = load_layer(checkpoint, config, 2)

    given = messages if give_messages else None

    with pytest.raises(ValueError, match="messages"):
        forward_layer(config, layer, hidden_states, block_states, positions, pass_index, given)
