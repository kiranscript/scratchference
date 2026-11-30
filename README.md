# scratchference

A minimal from-scratch PyTorch inference engine for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), text only. The goals are full freedom to change any part of inference, minimal code and fast tests. Decisions are recorded in [docs/adr/](docs/adr/) and vocabulary in [GLOSSARY.md](GLOSSARY.md).

## Setup

You need [uv](https://docs.astral.sh/uv/). This installs everything, with CPU-only torch:

```sh
uv sync
uv run pytest
```

The tests build a tiny config in the reference, load its random weights into the engine and compare the two on the CPU. Tolerances are in [tests/tolerances.py](tests/tolerances.py).

The prompt-token test reads the checkpoint's tokenizer, chat template and configs (about 26 MB). The first run fetches them from Hugging Face, anonymously and at the revision pinned in [tests/fixtures/experts/manifest.json](tests/fixtures/experts/manifest.json), into `~/.cache/scratchference/`.

The expert-weight decoders are checked offline on small slices of the real checkpoint, whose byte ranges are pinned in [tests/fixtures/experts/manifest.json](tests/fixtures/experts/manifest.json). To fetch those ranges again and compare them with the committed slices:

```sh
REFETCH_FIXTURES=1 uv run pytest tests/test_expert_fixtures_live.py
```

## Generating text

`ChatTokenizer` reads `tokenizer.json` and `chat_template.jinja` from a directory, and `generate` continues the prompt until the end-of-sequence token or the max-new-tokens limit:

```python
config = Config()
chat = ChatTokenizer(files)
model = load_model(checkpoint, config)
prompt = chat.encode_chat([{"role": "user", "content": "Why is the sky blue?"}], reasoning_effort=0.0)
result = generate(config, model, prompt, max_new_tokens=512, sampling=Sampling(temperature=0))
print(chat.decode(result.token_ids))
```

`Sampling()` is temperature 1.0 with top-p and top-k off. Temperature 0 is greedy. For repeatable sampling, pass `generate` a seeded `torch.Generator`.

## Where it runs

Develop and run fast tests locally on CPU. Run the real checkpoint on **Kaggle 2×T4**, the default target. The text model needs about 18.9 GB, so its layers are split across the two GPUs. T4s have no BF16 support, so the engine computes in FP16 and keeps norms, softmax and softcaps in FP32. A Colab L4 or A100 also works, on one GPU. A single 16 GB T4 is too small.

## The model

Facts from the checkpoint, read on 2026-11-30:

- 24 physical layers. Layers 6–17 form a loop that runs 3 passes, giving 48 layer applications per token.
- 26.4B total parameters, 3.4B unique active weights per token.
- Hidden size 2304. 24 query heads and 8 KV heads (head dim 128). Layers 5, 11, 17 and 23 are global; the others use a 1024-token sliding window. Relative-position logits instead of RoPE.
- MoE: 128 experts, top-8, no shared experts.
- Checkpoint is 19.5 GB:
  - Experts: 15.7 GB, NVFP4 in layers 0–19 and MXFP8 in layers 20–23.
  - Embedding and unembedding: 0.93 GB each, BF16.
  - Other dense weights: 1.4 GB, BF16.
  - Vision tower: 0.64 GB, out of scope.

The reference implementation is [transformers `inkling2_loop`](https://github.com/huggingface/transformers/tree/main/src/transformers/models/inkling2_loop). It is the spec for everything this list leaves out.
