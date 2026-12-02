"""Generation at the model seam: a prompt in, new tokens out."""

import pytest
import torch
from tiny import engine_config, prompt

from scratchference.generation import Sampling, generate
from scratchference.loading import load_model

GREEDY = Sampling(temperature=0)


@pytest.fixture(scope="module")
def model(checkpoint):
    return load_model(checkpoint, engine_config())


def reference_greedy(reference, new_tokens):
    """The tokens the reference's own generation picks after the prompt."""
    output = reference.generate(
        prompt(), max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False, pad_token_id=0
    )
    return output[0, prompt().shape[1] :].tolist()


def prompt_ids():
    return prompt()[0].tolist()


def test_greedy_generation_matches_the_references(reference, model):
    result = generate(engine_config(), model, prompt_ids(), max_new_tokens=8, sampling=GREEDY)

    assert result.token_ids == reference_greedy(reference, 8)


def test_generation_stops_at_end_of_sequence(reference, model):
    tokens = reference_greedy(reference, 8)
    # One the reference first picks a few tokens in, so that stopping there shows.
    end_of_sequence = tokens[2]
    assert end_of_sequence not in tokens[:2]

    result = generate(engine_config(eos_token_id=end_of_sequence), model, prompt_ids(), 8, GREEDY)

    assert result.token_ids == tokens[:3]


def test_generation_stops_right_away_when_the_first_token_ends_the_sequence(reference, model):
    first = reference_greedy(reference, 1)[0]

    result = generate(engine_config(eos_token_id=first), model, prompt_ids(), 8, GREEDY)

    assert result.token_ids == [first]


@pytest.mark.parametrize("max_new_tokens", [1, 2, 5])
def test_generation_stops_at_the_max_new_tokens_limit(model, max_new_tokens):
    result = generate(engine_config(), model, prompt_ids(), max_new_tokens, GREEDY)

    assert len(result.token_ids) == max_new_tokens


def test_greedy_generation_is_deterministic(model):
    runs = [
        generate(engine_config(), model, prompt_ids(), 8, GREEDY, torch.Generator().manual_seed(seed)).token_ids
        for seed in (0, 0, 1)
    ]

    assert runs[0] == runs[1] == runs[2]


# Many of the tiny config's tokens have a real chance at this temperature.
def test_a_seed_repeats_sampled_generation(model):
    def run(seed):
        generator = torch.Generator().manual_seed(seed)
        return generate(engine_config(), model, prompt_ids(), 8, Sampling(temperature=2.0), generator).token_ids

    assert run(0) == run(0)
    assert run(0) != run(1)


def test_top_k_of_one_generates_what_greedy_does(reference, model):
    result = generate(engine_config(), model, prompt_ids(), 8, Sampling(top_k=1))

    assert result.token_ids == reference_greedy(reference, 8)


def test_a_chunked_prefill_does_not_change_the_generation(reference, model):
    result = generate(engine_config(prefill_chunk_size=5), model, prompt_ids(), 8, GREEDY)

    assert result.token_ids == reference_greedy(reference, 8)


# The sampled tokens count towards the cap along with the prompt.
def test_generation_may_fill_the_context_cap(reference, model):
    result = generate(engine_config(max_context_length=20), model, prompt_ids(), 8, GREEDY)

    assert result.token_ids == reference_greedy(reference, 8)


# Refused before anything runs, rather than when the sequence reaches the cap part-way through.
def test_asking_for_more_tokens_than_the_context_cap_leaves_room_for_is_refused(model):
    with pytest.raises(ValueError, match="12 prompt tokens and up to 8 new ones.*context cap of 19"):
        generate(engine_config(max_context_length=19), model, prompt_ids(), 8, GREEDY)


@pytest.mark.parametrize("prompt_length, max_new_tokens, message", [(0, 8, "prompt"), (12, 0, "max_new_tokens")])
def test_generation_refuses_nothing_to_do(model, prompt_length, max_new_tokens, message):
    with pytest.raises(ValueError, match=message):
        generate(engine_config(), model, prompt_ids()[:prompt_length], max_new_tokens, GREEDY)


# For tokens per second: the prefill covers the prompt, and the decode every new token after the first.
def test_generation_times_prefill_and_decode(model):
    several = generate(engine_config(), model, prompt_ids(), 4, GREEDY)
    one = generate(engine_config(), model, prompt_ids(), 1, GREEDY)

    assert several.prefill_seconds > 0 and several.decode_seconds > 0
    assert one.prefill_seconds > 0 and one.decode_seconds == 0


@pytest.mark.parametrize("sampling", [GREEDY, Sampling(temperature=1.0)], ids=["greedy", "sampled"])
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_decode_step_raises_non_finite_logits_error_before_softcap(checkpoint, sampling, value):
    from scratchference.cache import Cache
    from scratchference.generation import decode_step
    from scratchference.model import NonFiniteLogitsError, prefill

    config = engine_config()
    model = load_model(checkpoint, config)
    cache = Cache(config)
    prefill(config, model, prompt(), cache)
    model.unembedding = model.unembedding.clone()
    model.unembedding[3] = value
    token_buf = torch.empty((1, 1), dtype=torch.long)

    with pytest.raises(NonFiniteLogitsError, match="not all finite"):
        decode_step(config, model, cache, token_buf, prompt_ids()[-1], sampling)


def test_generate_supports_interventions_probe_and_explicit_eager_fallback_on_cpu(checkpoint):
    from scratchference.interventions import Interventions

    config = engine_config()
    model = load_model(checkpoint, config)
    tokens = prompt_ids()

    baseline = generate(config, model, tokens, max_new_tokens=4, sampling=GREEDY, use_cuda_graph=False)
    default = generate(config, model, tokens, max_new_tokens=4, sampling=GREEDY)
    assert default.token_ids == baseline.token_ids

    events = []

    class RecordingProbe:
        def on_attention_residual(self, layer_index, pass_index, name, weights):
            events.append(("res", layer_index, pass_index, name))

        def on_message_gate(self, layer_index, pass_index, channel, x, message, forget, gain):
            events.append(("gate", layer_index, pass_index, channel))

        def on_kv(self, layer_index, pass_index, k, v):
            events.append(("kv", layer_index, pass_index))

        def on_moe_routing(self, layer_index, pass_index, chosen, weights, num_experts):
            events.append(("moe", layer_index, pass_index))

    ablated = generate(
        config,
        model,
        tokens,
        max_new_tokens=4,
        sampling=GREEDY,
        interventions=Interventions(loop_top_k=(1, 1, 1)),
        probe=RecordingProbe(),
        use_cuda_graph=True,  # Interventions/probe force eager fallback even if graph is requested.
    )
    assert len(ablated.token_ids) == 4
    assert len(events) > 0

    with pytest.raises(RuntimeError, match="CUDA"):
        generate(config, model, tokens, max_new_tokens=2, sampling=GREEDY, use_cuda_graph=True)
