"""Text to token ids and back, with the checkpoint's own chat template and tokenizer."""

from os import PathLike
from pathlib import Path

from jinja2 import TemplateError, nodes
from jinja2.ext import Extension
from jinja2.parser import Parser
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class ChatTokenizer:
    """Loaded from a directory holding the checkpoint's `chat_template.jinja` and `tokenizer.json`."""

    def __init__(self, directory: str | PathLike):
        directory = Path(directory)
        # Sandboxed, as the template is downloaded code. Set up as transformers sets it up, which the whitespace in
        # the rendered prompt depends on.
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationTag])
        environment.globals["raise_exception"] = _raise_exception
        self._template = environment.from_string((directory / "chat_template.jinja").read_text(encoding="utf-8"))
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def encode_chat(self, messages: list[dict], reasoning_effort: float | str | None = None) -> list[int]:
        """The prompt's token ids for a conversation, oldest message first, each with a `role` and `content`.

        `reasoning_effort` is how long the model should think, from 0.0 to 0.99 or one of the template's names for a
        level. Left out, the template picks 0.9. The prompt ends with the last message: the model writes the header of
        its own answer.
        """
        prompt = self._template.render(messages=messages, reasoning_effort=reasoning_effort)
        # The template writes every special token itself.
        return self.encode(prompt)

    def encode(self, text: str) -> list[int]:
        """The token ids of plain text, with no chat template around it."""
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, token_ids: list[int]) -> str:
        """The text of token ids, special tokens included, as they show where thinking and answers start and end."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=False)


class _GenerationTag(Extension):
    """`{% generation %}` ... `{% endgeneration %}`, which marks what the model writes. Only training needs the mark,
    so the body renders as if the tags weren't there.
    """

    tags = {"generation"}

    def parse(self, parser: Parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _raise_exception(message: str) -> None:
    raise TemplateError(message)
