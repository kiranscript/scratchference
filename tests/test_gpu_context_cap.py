"""The GPU run's smoke test at the context cap, here on the tiny config. Its memory figures only exist on a GPU."""

import torch
from tiny import engine_config, prompt
from tolerances import MODEL_PARITY_MAX_ABS_DIFF

from gpu_run.context_cap import prefill_to_cap
from scratchference.loading import load_model

CONFIG = engine_config(max_context_length=30, prefill_chunk_size=7)


def test_the_text_is_repeated_up_to_the_context_cap_and_the_last_logits_come_out(checkpoint, reference):
    text = prompt()[0].tolist()
    to_the_cap = torch.tensor([(text * 3)[:30]])
    with torch.no_grad():
        expected = reference(to_the_cap, use_cache=False).logits[0, -1]

    measured = prefill_to_cap(CONFIG, load_model(checkpoint, CONFIG), text)

    assert measured["tokens"] == 30
    assert measured["next_token_id"] == int(expected.argmax())
    assert abs(measured["next_token_logit"] - expected.max().item()) <= MODEL_PARITY_MAX_ABS_DIFF
    assert measured["tokens_per_second"] > 0
    assert measured["gpu_memory"] is None
