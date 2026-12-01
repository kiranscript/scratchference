"""The model seam with a KV cache: a sequence run in pieces matches the reference's one-shot prefill."""

import pytest
import torch
from tiny import engine_config, prompt
from tolerances import MODEL_PARITY_MAX_ABS_DIFF

from scratchference.cache import Cache
from scratchference.loading import load_model
from scratchference.model import forward_model, prefill


@pytest.fixture(scope="module")
def expected(reference):
    """The reference's logits at every position of the prompt, run in one go without a cache."""
    with torch.no_grad():
        return reference(prompt(), use_cache=False).logits


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, engine_config())


def run_in_pieces(config, model, token_ids, lengths):
    """Logits at every position, from successive pieces of `token_ids` that share one cache."""
    cache = Cache(config)
    pieces = token_ids.split(lengths, dim=1)
    return torch.cat([forward_model(config, model, piece, cache) for piece in pieces], dim=1)


def max_abs_diff(actual, expected):
    assert actual.shape == expected.shape
    return (actual - expected).abs().max().item()


# The prompt is 12 tokens, longer than the sliding window (4), the log-scaling floor (6) and the relative extent (6).
def test_token_by_token_decode_matches_prefill(model, expected):
    actual = run_in_pieces(engine_config(), model, prompt(), [1] * prompt().shape[1])

    assert max_abs_diff(actual, expected) <= MODEL_PARITY_MAX_ABS_DIFF


# Chunks shorter and longer than the short convolutions' 3 earlier tokens and the sliding window.
@pytest.mark.parametrize("lengths", [[2] * 6, [5, 1, 4, 2], [8, 4]])
def test_chunked_prefill_matches_one_shot_prefill(model, expected, lengths):
    actual = run_in_pieces(engine_config(), model, prompt(), lengths)

    assert max_abs_diff(actual, expected) <= MODEL_PARITY_MAX_ABS_DIFF


# The first 3 tokens stay within the sliding window and below the log-scaling floor. What follows crosses both.
def test_continuation_across_the_window_and_the_log_scaling_floor_matches_prefill(model, expected):
    config = engine_config()
    assert 3 < min(config.sliding_window_size, config.log_scaling_n_floor) < prompt().shape[1]

    actual = run_in_pieces(config, model, prompt(), [3, 6, 1, 1, 1])

    assert max_abs_diff(actual, expected) <= MODEL_PARITY_MAX_ABS_DIFF


@pytest.mark.parametrize("chunk_size", [1, 5, 12, 100])
def test_prefill_returns_the_last_positions_logits(model, expected, chunk_size):
    config = engine_config(prefill_chunk_size=chunk_size)

    actual = prefill(config, model, prompt(), Cache(config))

    assert max_abs_diff(actual, expected[:, -1:]) <= MODEL_PARITY_MAX_ABS_DIFF


# The cache has taken in the whole prompt, so decoding can carry on from it.
def test_decode_after_prefill_matches_one_shot_prefill(model, expected):
    config = engine_config(prefill_chunk_size=4)
    cache = Cache(config)
    prefill(config, model, prompt()[:, :7], cache)

    actual = torch.cat([forward_model(config, model, token, cache) for token in prompt()[:, 7:].split(1, dim=1)], dim=1)

    assert cache.length == prompt().shape[1]
    assert max_abs_diff(actual, expected[:, 7:]) <= MODEL_PARITY_MAX_ABS_DIFF


def test_prompt_up_to_the_context_cap_is_accepted(model, expected):
    config = engine_config(max_context_length=12, prefill_chunk_size=5)

    actual = prefill(config, model, prompt(), Cache(config))

    assert max_abs_diff(actual, expected[:, -1:]) <= MODEL_PARITY_MAX_ABS_DIFF


@pytest.mark.parametrize("cached", [0, 7])
def test_exceeding_the_context_cap_fails_with_a_clear_error(model, expected, cached):
    config = engine_config(max_context_length=11, prefill_chunk_size=2)
    cache = Cache(config)
    if cached:
        prefill(config, model, prompt()[:, :cached], cache)

    for run in (forward_model, prefill):
        with pytest.raises(ValueError, match=f"{cached} cached and {12 - cached} new tokens.*context cap of 11"):
            run(config, model, prompt()[:, cached:], cache)

    # Nothing was taken in, so the sequence can still go on up to the cap.
    assert cache.length == cached
    actual = forward_model(config, model, prompt()[:, cached:11], cache)
    assert max_abs_diff(actual, expected[:, cached:11]) <= MODEL_PARITY_MAX_ABS_DIFF


def test_context_cap_applies_without_a_cache(model):
    with pytest.raises(ValueError, match="context cap of 11"):
        forward_model(engine_config(max_context_length=11), model, prompt())


@pytest.mark.parametrize("asked, given", [(0, 0), (1, 1), (3, 3), (5, 5)])
def test_only_the_last_positions_asked_for_get_logits(model, expected, asked, given):
    config = engine_config()
    cache = Cache(config)
    forward_model(config, model, prompt()[:, :7], cache)

    actual = forward_model(config, model, prompt()[:, 7:], cache, logits_for_last=asked)

    assert actual.shape == (1, given, expected.shape[-1])
    if given:
        assert max_abs_diff(actual, expected[:, -given:]) <= MODEL_PARITY_MAX_ABS_DIFF


# v1 runs one sequence, but the cache keeps a batch dimension.
def test_cached_sequences_in_a_batch_do_not_mix(reference, model):
    token_ids = torch.cat([prompt(), prompt().flip(1)])
    with torch.no_grad():
        expected = reference(token_ids, use_cache=False).logits

    actual = run_in_pieces(engine_config(max_batch_size=2), model, token_ids, [3, 6, 1, 1, 1])

    assert max_abs_diff(actual, expected) <= MODEL_PARITY_MAX_ABS_DIFF


@pytest.mark.parametrize("run", [forward_model, prefill])
def test_more_sequences_than_the_batch_size_are_refused(model, expected, run):
    config = engine_config()
    cache = Cache(config)

    with pytest.raises(ValueError, match="2 sequences exceed the batch size of 1"):
        run(config, model, torch.cat([prompt(), prompt()]), cache)

    # Nothing was taken in.
    assert cache.length == 0
    assert max_abs_diff(prefill(config, model, prompt(), cache), expected[:, -1:]) <= MODEL_PARITY_MAX_ABS_DIFF


# Keeping more would not change any logit, as attention hides what is outside the window, but would cost memory: over
# the whole context in the real model. So this looks at what the cache hands the tokens that come next.
@pytest.mark.parametrize("pieces", [[1] * 11, [9, 1, 1]], ids=["token-by-token", "after-a-long-chunk"])
def test_a_local_layer_keeps_only_the_last_window_minus_one_positions(pieces):
    config = engine_config()
    assert config.sliding_window_size == 4 and 0 not in config.global_layers
    entry = Cache(config).layer_application(0, 0)
    # Each token's key and value hold its place in the sequence.
    places = torch.arange(11.0).view(1, 1, -1, 1)

    seen = 0
    for chunk in places.split(pieces, dim=2):
        keys, values = entry.extend_keys_values(chunk, -chunk)
        # The 3 tokens before the chunk, as far as there are any, then the chunk's own.
        expected = places[:, :, max(seen - 3, 0) : seen + chunk.shape[2]]
        assert torch.equal(keys, expected) and torch.equal(values, -expected)
        seen += chunk.shape[2]


def test_a_global_layer_keeps_every_position():
    config = engine_config()
    entry = Cache(config).layer_application(config.global_layers[0], 0)
    places = torch.arange(11.0).view(1, 1, -1, 1)

    for chunk in places.split(1, dim=2):
        keys, values = entry.extend_keys_values(chunk, -chunk)

    assert torch.equal(keys, places) and torch.equal(values, -places)
