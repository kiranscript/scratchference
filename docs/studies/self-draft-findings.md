# Inkling 2 Mini self-speculative loop draft spike (#40)

Status: **Pending GPU run** (`uv run python -m gpu_run --study selfdraft`). Visual tables and charts: [self-draft-findings.html](self-draft-findings.html).

## Method

Teacher-forced pass over the five committed passages (`perplexity_short`, `code`, `mathematics`, `non_english`, `perplexity_long`, plus `perplexity_long` from position 8,192):

- **Acceptance:** compare 1-pass and 2-pass argmax against 3-pass argmax at every position (`dataclasses.replace(config, loop_num_passes=1|2)`). Simulate sequential verify rounds (`pos += accepted + 1`) for `k` in {2, 4, 8} on the actual agreement sequences, alongside the i.i.d. `sum_{j=1..k} p^j` reference.
- **Verification cost:** capture MoE `chosen` indices across all 48 layer applications (prelude 0–5, loop 6–17 × 3 passes, coda 18–23) and measure mean distinct experts per layer application across sliding `(k + 1)`-token windows against 8 for one token, split by format (NVFP4 layers 0–19 vs MXFP8 layers 20–23).
- **Speedup:** `tokens_per_round * B_3pass / (k * B_draft + B_verify(k + 1))` from exact loaded weight bytes (dense + experts + unembedding).
- **Draft cache options:** `separate` (24 or 36 extra entries) vs `shared_prelude_coda` (12 or 24 loop-only extra entries; prelude and loop passes `0..p-1` are identical to 3-pass on accepted tokens, while coda inputs differ).

## Real model (Inkling 2 Mini, 2×T4 FP16) — Pending GPU run

| Draft | k | Top-1 agree | E[accept] (actual / i.i.d.) | Verify distinct experts (vs 8) | Verify bytes / base | Expected speedup (total bytes) | Recommendation |
|---|---|---|---|---|---|---|---|
| 1-pass (24 apps) | 2 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |
| 1-pass (24 apps) | 4 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |
| 1-pass (24 apps) | 8 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |
| 2-pass (36 apps) | 2 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |
| 2-pass (36 apps) | 4 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |
| 2-pass (36 apps) | 8 | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | Pending GPU run | **Pending GPU run** |

Exact KV + short-conv cache footprint at `max_context_length=32768` (`Placement("cuda:0", "cuda:1", split=13, compute_dtype=torch.float16)`, 4-tap short convs):

| Model | Cache option | Extra entries | GPU 0 extra (combined) | GPU 1 extra (combined) | Total extra (combined) |
|---|---|---|---|---|---|
| 3-pass verifier | — | 48 base | 605.1 MiB | 580.8 MiB | 1,185.9 MiB |
| 1-pass draft | `separate` | +24 | +300.5 MiB (905.6 MiB) | +292.4 MiB (873.3 MiB) | +592.9 MiB (1,778.8 MiB) |
| 1-pass draft | `shared_prelude_coda` | +12 | +152.3 MiB (757.3 MiB) | +144.2 MiB (725.0 MiB) | +296.5 MiB (1,482.4 MiB) |
| 2-pass draft | `separate` | +36 | +452.8 MiB (1,057.8 MiB) | +436.6 MiB (1,017.5 MiB) | +889.4 MiB (2,075.3 MiB) |
| 2-pass draft | `shared_prelude_coda` | +24 | +304.5 MiB (909.6 MiB) | +288.4 MiB (869.2 MiB) | +592.9 MiB (1,778.8 MiB) |

## CPU tiny-config verification (random weights, FP32)

Verified end-to-end on the quantized tiny config (`8` layers, `6` experts top-`3`, NVFP4 layers `0..5`, MXFP8 layers `6..7`, `5 × 12 = 60` tokens via `Chat()`): 1-pass runs `8` layer applications (`0.452×` layer bytes, `0.458×` total bytes vs 3-pass); 2-pass runs `12` (`0.726×` layer, `0.729×` total).

| Draft | k | Top-1 agree | E[accept] (actual / i.i.d.) | Verify distinct experts (vs 3) | Verify bytes / base | Speedup (total / no unembed) |
|---|---|---|---|---|---|---|
| 1-pass | 2 | 0.583 | 1.200 / 0.924 | 4.64 | 1.073× | 1.105× / 1.112× |
| 1-pass | 4 | 0.583 | 1.750 / 1.238 | 5.17 | 1.097× | 0.939× / 0.946× |
| 1-pass | 8 | 0.583 | 2.000 / 1.381 | 5.59 | 1.116× | 0.627× / 0.634× |
| 2-pass | 2 | 0.500 | 0.714 / 0.750 | 4.64 | 1.073× | 0.677× / 0.678× |
| 2-pass | 4 | 0.500 | 0.800 / 0.938 | 5.17 | 1.097× | 0.449× / 0.450× |
| 2-pass | 8 | 0.500 | 2.000 / 0.996 | 5.59 | 1.116× | 0.432× / 0.433× |

_Tiny random-weight numbers validate the study harness only and do not predict Inkling 2 Mini._
