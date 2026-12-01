"""The transcript: what the model writes for the fixed prompts in `prompts.json`, for a person to read.

Five prompts are answered greedily at reasoning effort 0.0, and a long one at the chat template's default effort,
sampled from a fixed seed.
"""

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from scratchference.config import Config
from scratchference.generation import Sampling, generate
from scratchference.loading import Model

PROMPTS = Path(__file__).resolve().parent / "prompts.json"
LONG_REASONING_SEED = 0


@dataclass(frozen=True)
class Prompt:
    name: str
    content: str
    reasoning_effort: float | None  # None leaves it to the chat template
    max_new_tokens: int
    sampling: Sampling
    seed: int | None = None


def fixed_prompts(path: Path) -> list[Prompt]:
    """The fixed prompts, with the settings each is generated with."""
    prompts = json.loads(path.read_text(encoding="utf-8"))
    greedy = [
        Prompt(**prompt, reasoning_effort=0.0, max_new_tokens=512, sampling=Sampling(temperature=0))
        for prompt in prompts["greedy"]
    ]
    long = Prompt(
        **prompts["long_reasoning"],
        reasoning_effort=None,
        max_new_tokens=4096,
        sampling=Sampling(),
        seed=LONG_REASONING_SEED,
    )
    return [*greedy, long]


def write_transcript(
    config: Config,
    model: Model,
    chat,
    prompts: list[Prompt],
    path: Path,
    log: Callable[[str], None] = print,
    record: Callable[[list[dict]], None] = lambda entries: None,
) -> list[dict]:
    """Generate every prompt and write what came out to `path`, which is rewritten after each, so that a run that is
    cut off keeps what it had. `record` is given the entries so far after each, too. Returns one entry per prompt.
    `chat` is a `ChatTokenizer`.
    """
    entries = []
    for prompt in prompts:
        prompt_ids = chat.encode_chat([{"role": "user", "content": prompt.content}], prompt.reasoning_effort)
        generator = None if prompt.seed is None else torch.Generator().manual_seed(prompt.seed)
        result = generate(config, model, prompt_ids, prompt.max_new_tokens, prompt.sampling, generator)
        decoded = len(result.token_ids) - 1
        entries.append(
            asdict(prompt)
            | {
                "prompt_tokens": len(prompt_ids),
                "new_tokens": len(result.token_ids),
                "finish": "end of sequence" if result.token_ids[-1] == config.eos_token_id else "token limit",
                "prefill_seconds": result.prefill_seconds,
                "decode_seconds": result.decode_seconds,
                "prefill_tokens_per_second": len(prompt_ids) / result.prefill_seconds,
                "decode_tokens_per_second": decoded / result.decode_seconds if decoded else None,
                "text": chat.decode(result.token_ids),
                "token_ids": result.token_ids,
            }
        )
        path.write_text(markdown(entries), encoding="utf-8")
        record(entries)
        entry = entries[-1]
        log(
            f"{prompt.name}: {entry['new_tokens']} new tokens to the {entry['finish']}, prefill "
            f"{result.prefill_seconds:.1f} s, decode {result.decode_seconds:.1f} s"
        )
    return entries


def tokens_per_second(entries: list[dict]) -> dict[str, float | None]:
    """Prefill and decode speed over every prompt. A prompt's first new token comes out of its prefill."""
    decoded = sum(entry["new_tokens"] - 1 for entry in entries)
    decode_seconds = sum(entry["decode_seconds"] for entry in entries)
    return {
        "prefill": sum(e["prompt_tokens"] for e in entries) / sum(e["prefill_seconds"] for e in entries),
        "decode": decoded / decode_seconds if decoded else None,
    }


def markdown(entries: list[dict]) -> str:
    parts = ["# Transcript", "Special tokens are shown as written. A line break follows each `<|end_message|>`."]
    for entry in entries:
        sampling = entry["sampling"]
        if sampling["temperature"] == 0:
            picked = "greedy"
        else:
            picked = (
                f"temperature {sampling['temperature']}, top-p {sampling['top_p']}, top-k "
                f"{sampling['top_k'] or 'off'}, seed {entry['seed']}"
            )
        effort = "the template's default" if entry["reasoning_effort"] is None else entry["reasoning_effort"]
        parts += [
            f"## {entry['name']}",
            f"Reasoning effort {effort}, {picked}. {entry['prompt_tokens']} prompt tokens, {entry['new_tokens']} new "
            f"tokens (at most {entry['max_new_tokens']}), stopped by the {entry['finish']}.",
            "Prompt:",
            fenced(entry["content"]),
            "Output:",
            fenced(entry["text"].replace("<|end_message|>", "<|end_message|>\n").rstrip("\n")),
        ]
    return "\n\n".join(parts) + "\n"


def fenced(text: str) -> str:
    """`text` as a Markdown code block, in a fence longer than any inside it."""
    longest = max((len(run) for run in re.findall("`+", text)), default=0)
    fence = "`" * max(longest + 1, 3)
    return f"{fence}text\n{text}\n{fence}"
