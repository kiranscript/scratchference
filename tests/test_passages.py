"""Token-count checks for the committed comparison passages."""

import pytest
from pinned_files import pinned_files

from gpu_run.job import PASSAGES
from scratchference.chat import ChatTokenizer

COMPARISON_PASSAGES = ("code.txt", "mathematics.txt", "non_english.txt")


@pytest.fixture(scope="module")
def chat():
    return ChatTokenizer(pinned_files())


@pytest.mark.parametrize("filename", COMPARISON_PASSAGES)
def test_comparison_passage_tokenizes_between_1000_and_2000_tokens(chat, filename):
    text = (PASSAGES / filename).read_text(encoding="utf-8")

    token_count = len(chat.encode(text))

    assert 1_000 <= token_count <= 2_000
