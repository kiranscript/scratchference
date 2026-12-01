"""The GPU run's transcript: the fixed prompts, and what generating them records. Here on the tiny config, with a
stand-in for the checkpoint's tokenizer, whose token ids the tiny vocabulary doesn't have.
"""

import torch
from tiny import engine_config, prompt

from gpu_run.transcript import PROMPTS, Prompt, fixed_prompts, tokens_per_second, write_transcript
from scratchference.generation import Sampling
from scratchference.loading import load_model

CONFIG = engine_config()
GREEDY = Sampling(temperature=0)


class Chat:
    """Every conversation encodes as the tiny prompt, and a token reads as its number."""

    def __init__(self):
        self.asked = []

    def encode_chat(self, messages, reasoning_effort=None):
        self.asked.append((messages, reasoning_effort))
        return prompt()[0].tolist()

    def decode(self, token_ids):
        return "".join(f"[{token_id}]" for token_id in token_ids)


# The settings #1's story 47 fixes.
def test_five_greedy_prompts_and_one_long_reasoning_prompt_are_fixed():
    prompts = fixed_prompts(PROMPTS)

    assert [p.name for p in prompts] == [
        "reasoning",
        "coding",
        "factual recall",
        "instruction following",
        "multilingual",
        "long reasoning",
    ]
    for greedy in prompts[:5]:
        assert (greedy.reasoning_effort, greedy.max_new_tokens, greedy.sampling.temperature) == (0.0, 512, 0)
    long = prompts[5]
    # The template's default effort, sampled with the engine's default sampling and a fixed seed.
    assert (long.reasoning_effort, long.max_new_tokens, long.sampling) == (None, 4096, Sampling())
    assert isinstance(long.seed, int)


def test_each_prompt_is_generated_and_recorded(checkpoint, reference, tmp_path):
    chat = Chat()
    asked = Prompt("arithmetic", "What is 2 + 2?", reasoning_effort=0.0, max_new_tokens=4, sampling=GREEDY)
    expected = reference.generate(prompt(), max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=0)
    expected = expected[0, 12:].tolist()
    # None of them ends the sequence, so the limit is what stops it.
    assert CONFIG.eos_token_id not in expected

    [entry] = write_transcript(CONFIG, load_model(checkpoint, CONFIG), chat, [asked], tmp_path / "transcript.md")

    assert chat.asked == [([{"role": "user", "content": "What is 2 + 2?"}], 0.0)]
    assert entry["token_ids"] == expected
    assert (entry["prompt_tokens"], entry["new_tokens"], entry["finish"]) == (12, 4, "token limit")
    assert entry["prefill_tokens_per_second"] > 0 and entry["decode_tokens_per_second"] > 0
    written = (tmp_path / "transcript.md").read_text()
    assert "What is 2 + 2?" in written and chat.decode(expected) in written


def test_a_prompt_that_ends_its_sequence_says_so(checkpoint, reference, tmp_path):
    first = reference.generate(prompt(), max_new_tokens=1, do_sample=False, pad_token_id=0)[0, -1].item()
    config = engine_config(eos_token_id=first)
    asked = Prompt("short", "Stop.", reasoning_effort=0.0, max_new_tokens=4, sampling=GREEDY)

    [entry] = write_transcript(config, load_model(checkpoint, config), Chat(), [asked], tmp_path / "transcript.md")

    assert (entry["finish"], entry["new_tokens"]) == ("end of sequence", 1)
    # Nothing was decoded after the first token, so there is no decode speed.
    assert entry["decode_tokens_per_second"] is None


def test_a_seeded_prompt_samples_the_same_tokens_whatever_ran_before_it(checkpoint, tmp_path):
    model = load_model(checkpoint, CONFIG)
    seeded = Prompt("seeded", "Think.", reasoning_effort=None, max_new_tokens=8, sampling=Sampling(), seed=3)

    [alone] = write_transcript(CONFIG, model, Chat(), [seeded], tmp_path / "alone.md")
    torch.manual_seed(1234)
    [_, after] = write_transcript(CONFIG, model, Chat(), [seeded, seeded], tmp_path / "twice.md")

    assert after["token_ids"] == alone["token_ids"]


def test_the_runs_speed_is_over_all_prompts_and_leaves_first_tokens_out_of_decoding():
    entries = [
        {"prompt_tokens": 10, "new_tokens": 5, "prefill_seconds": 1.0, "decode_seconds": 2.0},
        {"prompt_tokens": 30, "new_tokens": 3, "prefill_seconds": 1.0, "decode_seconds": 1.0},
    ]

    assert tokens_per_second(entries) == {"prefill": 20.0, "decode": 2.0}
