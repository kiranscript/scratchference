"""Sampling: which tokens each setting may pick, on logits whose probabilities are written out by hand."""

import pytest
import torch
from tolerances import SAMPLING_MAX_FREQUENCY_DIFF

from scratchference.generation import Sampling, sample

# The probabilities of tokens 0 to 4, deliberately not in order.
PROBABILITIES = [0.15, 0.5, 0.05, 0.2, 0.1]
LOGITS = torch.tensor(PROBABILITIES).log()


def picked(sampling, logits=LOGITS, draws=2000):
    """How often each token came up, as a fraction of the draws."""
    generator = torch.Generator().manual_seed(0)
    tokens = torch.tensor([sample(logits, sampling, generator) for _ in range(draws)])
    return torch.bincount(tokens, minlength=logits.shape[0]) / draws


def seen(frequencies):
    return set(frequencies.nonzero().flatten().tolist())


def test_greedy_always_picks_the_most_likely_token():
    assert picked(Sampling(temperature=0), draws=20).tolist() == [0, 1, 0, 0, 0]


def test_top_k_picks_only_among_the_k_most_likely_tokens():
    assert seen(picked(Sampling(top_k=2))) == {1, 3}


# The smallest set of most likely tokens whose probabilities reach top-p: 0.5 falls short of 0.6, 0.5 + 0.2 reaches it.
@pytest.mark.parametrize("top_p, allowed", [(0.1, {1}), (0.45, {1}), (0.6, {1, 3}), (0.8, {0, 1, 3})])
def test_top_p_picks_only_in_the_smallest_set_that_reaches_it(top_p, allowed):
    assert seen(picked(Sampling(top_p=top_p))) == allowed


# Among the two that top-k keeps, 0.5 is 5/7 of the probability, so a top-p of 0.6 needs no other. Over all five tokens,
# as top-p would see it first, it would need both.
def test_top_p_applies_to_what_top_k_keeps():
    assert seen(picked(Sampling(top_k=2, top_p=0.6))) == {1}


def test_samples_by_probability():
    frequencies = picked(Sampling(), draws=20000)

    assert (frequencies - torch.tensor(PROBABILITIES)).abs().max() < SAMPLING_MAX_FREQUENCY_DIFF


# At temperature 0.5 the probabilities are squared, then made to sum to 1 again.
def test_temperature_sharpens_the_probabilities():
    squared = torch.tensor(PROBABILITIES) ** 2

    frequencies = picked(Sampling(temperature=0.5), draws=20000)

    assert (frequencies - squared / squared.sum()).abs().max() < SAMPLING_MAX_FREQUENCY_DIFF


# At temperature 0.5 the most likely token alone has 0.77 of the probability.
def test_top_p_applies_after_temperature():
    assert seen(picked(Sampling(temperature=0.5, top_p=0.6))) == {1}


def test_top_k_larger_than_the_vocabulary_allows_every_token():
    assert seen(picked(Sampling(top_k=100))) == {0, 1, 2, 3, 4}


# Left unset, transformers would cut to the 50 most likely tokens.
def test_the_defaults_allow_every_token():
    assert seen(picked(Sampling(), logits=torch.zeros(80))) == set(range(80))


def test_the_defaults_are_explicit():
    assert Sampling() == Sampling(temperature=1.0, top_p=1.0, top_k=None)


@pytest.mark.parametrize(
    "setting",
    [dict(temperature=-0.1), dict(top_k=0), dict(top_p=0.0), dict(top_p=1.1)],
    ids=lambda setting: str(setting),
)
def test_settings_out_of_range_are_refused(setting):
    with pytest.raises(ValueError, match=next(iter(setting))):
        Sampling(**setting)
