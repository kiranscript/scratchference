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

## The GPU run

The real checkpoint is checked on Kaggle 2×T4, from your terminal:

```sh
uv run python -m gpu_run
```

It uploads the working copy, uncommitted changes included, as a private Kaggle dataset, pushes a private kernel that asks for GPU T4×2 and internet access, waits, and fetches the report and logs into `gpu-runs/<run id>/`. The upload leaves out `.git`, everything git ignores and files that look like credentials. The job installs the project with `uv sync --no-group cpu --group gpu`, which swaps the CPU-only torch for the CUDA build, and runs its stages in order, stopping at the first failure:

1. preflights: free disk space, internet access, and FP8 converting correctly on the T4s;
2. download of the checkpoint at its pinned revision;
3. layer parity: the engine's FP16 layer applications on [a fixed passage](gpu_run/passages/layer_parity.txt), each against the reference's physical layer in FP32 on the CPU;
4. perplexity on a [passage of about 1k tokens](gpu_run/passages/perplexity_short.txt), and on [one of about 12k](gpu_run/passages/perplexity_long.txt) for the positions from 8,192 on;
5. a smoke test at the context cap: prefill 32,768 tokens, produce the last logits and record each GPU's peak memory. It fails if prefill needs more than 2.5 GiB of scratch memory on a GPU;
6. the transcript: [the fixed prompts](gpu_run/prompts.json), five greedy at reasoning effort 0.0 and a long one sampled at the template's default effort, written to `transcript.md` with prefill and decode speeds.

Every stage fails if a logit is not finite before the softcap. Layer parity and perplexity gate on the thresholds in [tests/tolerances.py](tests/tolerances.py) only once they are marked accepted. The measurements they were proposed from are in [docs/gpu-runs/](docs/gpu-runs/), and the passages' sources in [gpu_run/passages/SOURCES.md](gpu_run/passages/SOURCES.md).

You need the [`kaggle` command-line tool](https://github.com/Kaggle/kaggle-cli) (`uv tool install kaggle`), logged in with `kaggle auth login` or an API token in `~/.kaggle/`, and a phone-verified account with GPU quota. `--cpu` rehearses the job in FP32 on a Kaggle machine without a GPU, which uses no quota. It runs every stage on a little text.

## Where it runs

Develop and run fast tests locally on CPU. Run the real checkpoint on **Kaggle 2×T4**, the default target. The text model needs about 18.9 GB, so its layers are split across the two GPUs. T4s have no BF16 support, so the engine computes in FP16 and keeps norms, softmax and softcaps in FP32. A Colab L4 or A100 also works, on one GPU. A single 16 GB T4 is too small. A `Placement` tells `load_model` which devices to use and the compute precision, for 2×T4 `Placement("cuda:0", "cuda:1", compute_dtype=torch.float16)`; [precision.py](src/scratchference/precision.py) says what then stays in FP32.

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
