"""The golden test of prompt formatting, on the pinned checkpoint's own chat template and tokenizer."""

import json

import jinja2
import pytest
from pinned_files import pinned_files
from transformers import AutoTokenizer

from scratchference.chat import ChatTokenizer
from scratchference.config import Config
from scratchference.generation import Sampling

QUESTION = [{"role": "user", "content": "What is 17 * 23?"}]

CONVERSATIONS = {
    "one-question": QUESTION,
    # The template wraps assistant turns in its `{% generation %}` tag.
    "several-turns": [
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Name a prime."},
        {"role": "assistant", "reasoning_content": "Any prime will do.", "content": "7"},
        {"role": "user", "content": "Another."},
        {"role": "assistant", "content": "11"},
        {"role": "user", "content": "And one more."},
    ],
    "awkward-text": [
        {"role": "user", "content": "  Zwölf Boxkämpfer — 東京は晴れです 🌦️\n\n\tif a < b && c > d: print('{{ x }}')  \n"}
    ],
    "no-user-turn": [{"role": "system", "content": "Say hello."}],
}


@pytest.fixture(scope="module")
def files():
    return pinned_files()


@pytest.fixture(scope="module")
def chat(files):
    return ChatTokenizer(files)


@pytest.fixture(scope="module")
def reference_tokenizer(files):
    return AutoTokenizer.from_pretrained(files, local_files_only=True)


@pytest.mark.parametrize("reasoning_effort", [0.0, 0.9])
@pytest.mark.parametrize("messages", CONVERSATIONS.values(), ids=CONVERSATIONS.keys())
def test_prompt_tokens_match_transformers(chat, reference_tokenizer, messages, reasoning_effort):
    expected = reference_tokenizer.apply_chat_template(
        messages, reasoning_effort=reasoning_effort, add_generation_prompt=True, return_dict=False
    )

    assert chat.encode_chat(messages, reasoning_effort) == expected


# Written out by hand from the template, so that it shows if both renderings go wrong together. Even at 0 there is no
# header for the model to continue: it writes its own.
def test_a_prompt_reads_as_the_template_lays_it_out(chat):
    token_ids = chat.encode_chat(QUESTION, reasoning_effort=0.0)

    assert chat.decode(token_ids) == (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>What is 17 * 23?<|end_message|>"
    )
    # Each marker is a single token.
    assert token_ids[:2] == [200002, 200004] and token_ids[-1] == 200010


# What the GPU run measures perplexity on: a passage as it is, with no template around it.
def test_plain_text_encodes_as_transformers_encodes_it(chat, reference_tokenizer):
    text = CONVERSATIONS["awkward-text"][0]["content"]

    assert chat.encode(text) == reference_tokenizer.encode(text, add_special_tokens=False)


def test_the_reasoning_effort_defaults_to_the_templates(chat):
    assert chat.encode_chat(QUESTION) == chat.encode_chat(QUESTION, reasoning_effort=0.9)
    assert "Thinking effort level: 0.9<|end_message|>" in chat.decode(chat.encode_chat(QUESTION))


def test_a_reasoning_effort_the_template_rejects_is_an_error(chat):
    with pytest.raises(jinja2.TemplateError, match="reasoning_effort must be in"):
        chat.encode_chat(QUESTION, reasoning_effort=1.5)


# The engine's own defaults are written out in code. These are the ones the checkpoint states.
def test_the_engines_defaults_agree_with_the_checkpoints_generation_config(files):
    generation = json.loads((files / "generation_config.json").read_text())

    assert Sampling().temperature == generation["temperature"]
    assert Config().eos_token_id == generation["eos_token_id"]
