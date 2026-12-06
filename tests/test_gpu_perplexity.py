"""Perplexity as the GPU run measures it, at the model seam: the tiny config in the engine against the reference."""

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from tiny import engine_config, prompt
from tolerances import PERPLEXITY_PARITY_MAX_RELATIVE_DIFF

from gpu_run import perplexity as perplexity_mod
from gpu_run.perplexity import measure_perplexity, measure_unembedding_fp32_diff
from scratchference.loading import Placement, load_model
from scratchference.model import forward_model

# Smaller than the prompt, so that it takes several prefill chunks.
CONFIG = engine_config(prefill_chunk_size=5)


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, CONFIG)


@pytest.fixture(scope="module")
def reference_losses(reference):
    """The reference's negative log likelihood of every token after the first, from one pass over the whole prompt."""
    with torch.no_grad():
        logits = reference(prompt(), use_cache=False).logits
    return F.cross_entropy(logits[0, :-1], prompt()[0, 1:], reduction="none")


def test_perplexity_matches_the_references(model, reference_losses):
    measured = measure_perplexity(CONFIG, model, prompt()[0].tolist())

    expected = reference_losses.mean().exp().item()
    assert measured["perplexity"] == pytest.approx(expected, rel=PERPLEXITY_PARITY_MAX_RELATIVE_DIFF)
    assert (measured["tokens"], measured["predicted_tokens"]) == (12, 11)


# The long passage counts only what is predicted from the log-scaling floor on: position p predicts token p + 1.
def test_perplexity_from_a_position_on_counts_only_the_predictions_made_there(model, reference_losses):
    measured = measure_perplexity(CONFIG, model, prompt()[0].tolist(), from_position=7)

    from_there, everywhere = (losses.mean().exp().item() for losses in (reference_losses[7:], reference_losses))
    assert measured["perplexity"] == pytest.approx(from_there, rel=PERPLEXITY_PARITY_MAX_RELATIVE_DIFF)
    assert measured["predicted_tokens"] == 4
    assert measured["perplexity_all_positions"] == pytest.approx(everywhere, rel=PERPLEXITY_PARITY_MAX_RELATIVE_DIFF)


def test_a_passage_that_ends_before_the_position_is_an_error(model):
    with pytest.raises(ValueError, match="12 tokens"):
        measure_perplexity(CONFIG, model, prompt()[0].tolist(), from_position=11)


def test_unembedding_fp32_diff_is_zero_in_fp32(model):
    diff = measure_unembedding_fp32_diff(CONFIG, model, prompt()[0].tolist())

    assert diff == {
        "tokens": 12,
        "max_abs_difference": 0.0,
        "mean_abs_difference": 0.0,
        "top1_agreement": 1.0,
    }


def test_unembedding_fp32_diff_in_fp16_matches_running_model_with_fp32_unembedding(
    stored_precision_checkpoint, monkeypatch
):
    # Force multiple chunks over the tiny vocabulary (56 rows) to verify chunked max/argmax reduction.
    monkeypatch.setattr(perplexity_mod, "FP32_COMPARE_ROWS_PER_CHUNK", 16)
    tokens = prompt()
    fp16_model = load_model(stored_precision_checkpoint, CONFIG, Placement(compute_dtype=torch.float16))
    fp32_unembed_model = dataclasses.replace(fp16_model, unembedding=fp16_model.unembedding.float())
    with torch.no_grad():
        fp16_logits = forward_model(CONFIG, fp16_model, tokens)
        fp32_logits = forward_model(CONFIG, fp32_unembed_model, tokens)
    expected_diff = (fp16_logits - fp32_logits).abs()

    diff = measure_unembedding_fp32_diff(CONFIG, fp16_model, tokens[0].tolist())

    assert diff["tokens"] == 12
    assert diff["max_abs_difference"] > 0.0
    assert diff["max_abs_difference"] == pytest.approx(expected_diff.max().item(), rel=1e-5, abs=1e-6)
    assert diff["mean_abs_difference"] == pytest.approx(expected_diff.mean().item(), rel=1e-5, abs=1e-6)
    expected_top1 = (fp16_logits.argmax(-1) == fp32_logits.argmax(-1)).float().mean().item()
    assert diff["top1_agreement"] == pytest.approx(expected_top1)
