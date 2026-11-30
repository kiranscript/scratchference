"""The model seam: token ids to logits, on the whole tiny config."""

import pytest
import torch
from tiny import BLOCKS_OF_THREE, engine_config, prompt, reference_model, save_checkpoint
from tolerances import MODEL_PARITY_MAX_ABS_DIFF

from scratchference.loading import load_model
from scratchference.model import forward_model


@pytest.fixture(scope="module", params=[{}, BLOCKS_OF_THREE], ids=["blocks-of-2", "blocks-of-3"])
def shape(request, tmp_path_factory):
    """A tiny config's shape, with the reference model of that shape and its checkpoint."""
    reference = reference_model(**request.param)
    return request.param, reference, save_checkpoint(reference, tmp_path_factory.mktemp("shape"))


# With one pass the prelude, the loop and the coda simply follow one another. Every further pass restarts from the
# prelude's output with messages from the pass before it. Only the config value changes: the weights stay the same.
@pytest.mark.parametrize("passes", [1, 2, 3, 4])
def test_prefill_parity(shape, monkeypatch, passes):
    overrides, reference, checkpoint = shape
    config = engine_config(loop_num_passes=passes, **overrides)
    monkeypatch.setattr(reference.config, "loop_num_passes", passes)
    token_ids = prompt()
    with torch.no_grad():
        expected = reference(token_ids, use_cache=False).logits

    actual = forward_model(config, load_model(checkpoint, config), token_ids)

    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF
