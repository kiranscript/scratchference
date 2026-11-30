import pytest
import torch
from tiny import SEQUENCE_LENGTH, UNPADDED_VOCAB_SIZE, engine_config
from tolerances import LAYER_PARITY_MAX_ABS_DIFF

from scratchference.layer import forward_layer
from scratchference.loading import load_layer


def capture_layer_application(reference, layer_index):
    """Run the whole reference and keep what one physical layer received and returned on its first application."""
    captured = []

    def keep(module, args, kwargs, output):
        captured.append((args, kwargs, output))

    hook = reference.model.layers[layer_index].register_forward_hook(keep, with_kwargs=True)
    try:
        generator = torch.Generator().manual_seed(1)
        token_ids = torch.randint(0, UNPADDED_VOCAB_SIZE, (1, SEQUENCE_LENGTH), generator=generator)
        with torch.no_grad():
            reference(token_ids, use_cache=False)
    finally:
        hook.remove()
    (hidden_states, block_states), kwargs, output = captured[0]
    return hidden_states, block_states, kwargs["position_ids"][0], output


# Physical layer 0 opens a block and has no attention-input residual. Layer 1 has both residuals and adds its
# input. Layer 6, in the coda, opens a later block, so it has an attention-input residual and still saves its input.
@pytest.mark.parametrize("layer_index", [0, 1, 6])
def test_local_non_looped_layer_parity(reference, checkpoint, layer_index):
    hidden_states, block_states, positions, expected = capture_layer_application(reference, layer_index)
    config = engine_config()
    layer = load_layer(checkpoint, config, layer_index)

    actual = forward_layer(config, layer, hidden_states, block_states, positions, pass_index=0)

    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() <= LAYER_PARITY_MAX_ABS_DIFF


# The reference reads a gap as the start of another packed sequence, which the engine doesn't support.
@pytest.mark.parametrize("positions", [torch.arange(SEQUENCE_LENGTH) * 2, torch.arange(SEQUENCE_LENGTH - 1)])
def test_layer_rejects_positions_that_are_not_one_consecutive_run(reference, checkpoint, positions):
    hidden_states, block_states, _, _ = capture_layer_application(reference, 0)
    config = engine_config()
    layer = load_layer(checkpoint, config, 0)

    with pytest.raises(ValueError, match="consecutive"):
        forward_layer(config, layer, hidden_states, block_states, positions)
