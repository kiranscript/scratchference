# GPU run measurements

Reports kept from GPU runs. A run writes its report and logs to `gpu-runs/`, which git ignores.

## Full run, 2026-11-30

The first run of every stage on 2×T4, from clean commit `5ba37e7`: FP16, split at layer 13, prefill chunks of 256. All stages passed and every logit was finite. Dates are UTC.

| File | What it is |
|---|---|
| [report](2026-11-30-full-run-t4.json) | The run's measurements |
| [transcript](2026-11-30-full-run-transcript.md) | What the model wrote. **Awaiting the developer's sign-off on its coherence.** |
| [CPU rehearsal](2026-11-30-full-run-cpu-rehearsal.json) | The same job on a Kaggle CPU machine, in FP32, on a little text |
| [long-passage diagnostic](2026-12-01-long-passage-diagnostic-t4.json) | A second T4 run, see below |

### Perplexity

| Passage | Predictions counted | Perplexity |
|---|---|---|
| short (Darwin, 1,074 tokens) | all 1,073 | 4.805 |
| long (Thoreau, 12,529 tokens) | the 4,336 from position 8,192 on | 13.876 |
| long, over all positions | all 12,528 | 13.931 |

### Context cap

Prefilling 32,768 tokens and producing the last logits took 1,484 s. In GiB:

| GPU | Weights | KV cache | Scratch | Peak allocated | Peak reserved | The GPU has |
|---|---|---|---|---|---|---|
| 0 | 8.54 | 0.60 | 1.99 | 11.12 | 14.43 | 14.56 |
| 1 | 9.14 | 0.57 | 1.99 | 11.70 | 14.42 | 14.56 |

Scratch is within the budget of 2.5 GiB. The reserved figure is what PyTorch's allocator held on to, fragmentation included. It nearly fills the GPU, though the tensors in use never pass 11.7 GiB.

### Speed

| Measurement | Tokens/s |
|---|---|
| Prefill, 32,768 tokens | 22.1 |
| Prefill, long passage with logits at every position | 23.6 |
| Decode, over the transcript | 0.77 |
| Prefill, over the transcript's prompts of 39–120 tokens | 6.4 |

The stages took 2.1 h of GPU quota, 82 minutes of it in the transcript. A transcript whose prompts all ran to their limits would take about 2.4 h by itself.

### Proposed perplexity thresholds

In [tests/tolerances.py](../../tests/tolerances.py), about 2% above what was measured. **They don't gate yet.** To accept them, set `PERPLEXITY_THRESHOLDS_ACCEPTED = True`.

| Passage | Measured | Proposed |
|---|---|---|
| `short` | 4.805 | 4.9 |
| `long_context` | 13.876 | 14.15 |

A second run on the same hardware reproduced the long passage's perplexity over all positions to 14 digits, so a difference comes from a change in the code or its libraries. On the rehearsal's few tokens, FP16 and FP32 differed by 2.0% (63 predictions), 0.01% (95) and about 1% (the last 31 of those).

### Why the long passage scores so much higher

13.9 against 4.8 could have been a fault past the sliding window or the log-scaling floor. The diagnostic run says it is the text:

- Perplexity is already 10–13 in the first 1,536 tokens, and varies between 9 and 18 from one stretch of 512 tokens to the next.
- Four stretches of 1,000 tokens, each run on its own and then compared on the same tokens within the whole passage:

| Tokens | On its own | In context | Without the first 200: on its own | in context |
|---|---|---|---|---|
| 2,000–3,000 | 20.8 | 17.7 | 18.8 | 16.3 |
| 6,000–7,000 | 15.9 | 14.1 | 15.2 | 14.4 |
| 9,000–10,000 | 16.5 | 14.5 | 17.1 | 15.4 |
| 11,500–12,500 | 12.1 | 10.6 | 10.7 | 10.1 |

  Earlier context lowers the perplexity everywhere, past position 8,192 too.
- Layer parity on the passage's first 1,500 tokens, past the window of 1,024: over layers 0, 1, 5, 7, 11, 18 and 23, the largest whole-tensor error was 4.3e-3, median position 4.6e-4 and worst position 0.12, all within the proposed layer-parity thresholds.

Layer parity has not been run past position 8,192 on the real weights: there log scaling is checked on the tiny config only.

That run's code was temporary and isn't committed.

### Layer parity in this run

All 21 cases measured exactly what the confirmation run below did.

## Layer parity, 2026-11-30

The first measurements, on [the fixed passage](../../gpu_run/passages/layer_parity.txt) (339 tokens). The passage has since been [checked against its source](../../gpu_run/passages/SOURCES.md) and is unchanged.

| Report | What it is |
|---|---|
| [first run](2026-11-30-layer-parity-t4-first-run.json) | The first run on 2×T4, from a clean commit: FP16 engine against the FP32 reference |
| [router diagnostic](2026-11-30-layer-parity-t4-router-diagnostic.json) | A second T4 run with an uncommitted change that also recorded which experts both sides chose |
| [confirmation](2026-11-30-layer-parity-t4-confirmation.json) | A third T4 run, from a clean commit with the proposed thresholds in place: none exceeded |
| [CPU rehearsal](2026-11-30-layer-parity-cpu-rehearsal.json) | The same job on a Kaggle CPU machine, with the engine in FP32 |

The later T4 runs repeated every one of the first run's measurements exactly. The median position was first recorded in the second.

All errors are relative L2 of the layer's output hidden states against the reference's. "Rerouted" counts positions whose top 8 experts differ from the reference's, and "margin" is the largest difference between their 8th and 9th router scores (typical positions differ by 3e-3 to 6e-2). "Elsewhere" is the worst error at positions that are neither rerouted nor among the 3 after one, which the MLP's convolution carries the difference into. The last column is the engine in FP32.

| Layer | Pass | Whole | Median position | Worst position | Top-1 | Rerouted | Margin | Elsewhere | Engine in FP32 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 4.7e-04 | 4.5e-04 | 8.6e-04 | 1.000 | 0 | – | 8.6e-04 | 2.2e-07 |
| 1 | 0 | 1.5e-03 | 3.3e-04 | 3.0e-02 | 0.994 | 1 | 1e-05 | 6.0e-04 | 1.9e-07 |
| 5 | 0 | 1.4e-03 | 2.2e-04 | 2.6e-02 | 1.000 | 1 | 5e-06 | 4.0e-04 | 1.5e-07 |
| 6 | 0 | 3.6e-03 | 3.3e-04 | 5.9e-02 | 0.997 | 1 | 1e-05 | 5.4e-04 | 2.1e-07 |
| 6 | 1 | 2.9e-04 | 2.8e-04 | 4.6e-04 | 1.000 | 0 | – | 4.6e-04 | 1.6e-07 |
| 6 | 2 | 2.8e-04 | 2.6e-04 | 5.0e-04 | 1.000 | 0 | – | 5.0e-04 | 1.6e-07 |
| 7 | 0 | 2.7e-03 | 3.2e-04 | 4.5e-02 | 1.000 | 1 | 5e-06 | 6.2e-04 | 2.1e-07 |
| 7 | 1 | 4.4e-03 | 2.2e-04 | 5.3e-02 | 1.000 | 2 | 2e-05 | 4.2e-04 | 1.5e-07 |
| 7 | 2 | 1.1e-03 | 2.0e-04 | 1.6e-02 | 1.000 | 1 | 5e-06 | 3.2e-04 | 1.4e-07 |
| 11 | 0 | 4.7e-03 | 3.5e-04 | 5.9e-02 | 1.000 | 2 | 3e-05 | 6.5e-04 | 2.5e-07 |
| 11 | 1 | 3.4e-04 | 3.3e-04 | 5.3e-04 | 1.000 | 0 | – | 5.3e-04 | 2.2e-07 |
| 11 | 2 | 2.7e-04 | 2.6e-04 | 5.0e-04 | 1.000 | 0 | – | 5.0e-04 | 1.8e-07 |
| 13 | 0 | 5.0e-04 | 4.6e-04 | 1.3e-03 | 1.000 | 0 | – | 1.3e-03 | 3.2e-07 |
| 13 | 1 | 4.3e-04 | 4.2e-04 | 6.1e-04 | 1.000 | 0 | – | 6.1e-04 | 2.9e-07 |
| 13 | 2 | 4.0e-04 | 3.8e-04 | 9.8e-04 | 0.997 | 0 | – | 9.8e-04 | 2.6e-07 |
| 17 | 0 | 1.7e-04 | 1.5e-04 | 3.4e-04 | 1.000 | 0 | – | 3.4e-04 | 1.3e-07 |
| 17 | 1 | 2.2e-03 | 1.9e-04 | 4.5e-02 | 0.997 | 1 | 4e-05 | 4.1e-04 | 1.4e-07 |
| 17 | 2 | 4.2e-03 | 2.8e-04 | 5.9e-02 | 1.000 | 2 | 5e-05 | 5.6e-04 | 1.9e-07 |
| 18 | 0 | 3.9e-03 | 5.7e-04 | 6.1e-02 | 1.000 | 1 | 3e-05 | 7.6e-04 | 4.1e-07 |
| 20 | 0 | 3.4e-04 | 3.3e-04 | 5.1e-04 | 1.000 | 0 | – | 5.1e-04 | 2.5e-07 |
| 23 | 0 | 2.2e-04 | 2.0e-04 | 6.5e-04 | 1.000 | 0 | – | 6.5e-04 | 1.7e-07 |

What they show:

- In FP32 the engine matches the reference on the real weights, NVFP4 and MXFP8 layers included.
- In FP16 the typical position differs by 2e-4 to 6e-4.
- Every position above 3e-3 is a rerouted one or among the next 3. FP16 rounding breaks near-ties between the 8th and 9th router scores the other way. Those positions differ by up to 6e-2.

The router diagnostic recomputed the engine's expert choice from each MoE input (`mlp.gate.weight`, sigmoid, top 8 with the bias), read the reference router's returned indices through a forward hook, and compared the two sets position by position.

## Proposed thresholds

In [tests/tolerances.py](../../tests/tolerances.py), about 3 times the largest value measured. **They don't gate yet.** To accept them, set `REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED = True`.

| Measurement | Largest measured | Proposed |
|---|---|---|
| `median_position_relative_l2` | 5.7e-4 | 2e-3 |
| `relative_l2` | 4.7e-3 | 1.5e-2 |
| `worst_position_relative_l2` | 6.1e-2 | 0.2 |

## Cost of a layer-parity run

The first run took 7.1 minutes of stages (install 108 s, download 100 s, layer parity 218 s, of which loading the model took 31 s), about 0.14 h of GPU quota. Peak GPU memory was 8.69 and 9.92 GiB.
