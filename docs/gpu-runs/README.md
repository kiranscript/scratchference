# GPU run measurements

Reports kept from GPU runs. A run writes its report and logs to `gpu-runs/`, which git ignores.

## Full run, 2026-12-01

The current measurements: every stage on 2×T4 from clean commit `baa813e`, FP16, split at layer 13, prefill chunks of 256. All stages passed and every logit was finite. Dates are UTC.

This is the first run since the engine began rounding states to FP16 where the reference casts them. The 2026-11-30 runs below measured the code before that, and are kept for comparison.

| File | What it is |
|---|---|
| [report](2026-12-01-full-run-t4.json) | The run's measurements |
| [transcript](2026-12-01-full-run-transcript.md) | What the model wrote. **Awaiting the developer's sign-off on its coherence.** |
| [CPU rehearsal](2026-12-01-full-run-cpu-rehearsal.json) | The same job on a Kaggle CPU machine, in FP32, on a little text |

### Perplexity

| Passage | Predictions counted | Perplexity | 2026-11-30 |
|---|---|---|---|
| short (Darwin, 1,074 tokens) | all 1,073 | 4.840 | 4.805 (+0.73%) |
| long (Thoreau, 12,529 tokens) | the 4,336 from position 8,192 on | 13.879 | 13.876 (+0.02%) |
| long, over all positions | all 12,528 | 13.942 | 13.931 (+0.08%) |

The CPU rehearsal, in FP32, gave the same tokens as the 2026-11-30 rehearsal and the same perplexities to within a relative 1e-7: the change is to FP16 only.

### Layer parity

The engine's FP16 layer applications against the reference's physical layers in FP32, on [the fixed passage](../../gpu_run/passages/layer_parity.txt) (339 tokens). Errors are relative L2 of the output hidden states.

| Layer | Pass | Whole | Median position | Worst position | Top-1 | Whole, 11-30 | Median, 11-30 | Worst, 11-30 | Top-1, 11-30 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 6.5e-04 | 6.2e-04 | 1.4e-03 | 1.000 | 4.7e-04 | 4.5e-04 | 8.6e-04 | 1.000 |
| 1 | 0 | 3.3e-03 | 4.9e-04 | 4.7e-02 | 0.997 | 1.5e-03 | 3.3e-04 | 3.0e-02 | 0.994 |
| 5 | 0 | 4.8e-04 | 3.6e-04 | 4.5e-03 | 1.000 | 1.4e-03 | 2.2e-04 | 2.6e-02 | 1.000 |
| 6 | 0 | 6.7e-03 | 5.0e-04 | 8.9e-02 | 0.997 | 3.6e-03 | 3.3e-04 | 5.9e-02 | 0.997 |
| 6 | 1 | 2.9e-03 | 4.2e-04 | 4.4e-02 | 1.000 | 2.9e-04 | 2.8e-04 | 4.6e-04 | 1.000 |
| 6 | 2 | 3.6e-03 | 4.1e-04 | 4.9e-02 | 1.000 | 2.8e-04 | 2.6e-04 | 5.0e-04 | 1.000 |
| 7 | 0 | 5.3e-04 | 5.1e-04 | 1.0e-03 | 1.000 | 2.7e-03 | 3.2e-04 | 4.5e-02 | 1.000 |
| 7 | 1 | 3.7e-04 | 3.7e-04 | 6.2e-04 | 1.000 | 4.4e-03 | 2.2e-04 | 5.3e-02 | 1.000 |
| 7 | 2 | 3.6e-04 | 3.5e-04 | 5.4e-04 | 1.000 | 1.1e-03 | 2.0e-04 | 1.6e-02 | 1.000 |
| 11 | 0 | 3.8e-03 | 5.3e-04 | 6.8e-02 | 1.000 | 4.7e-03 | 3.5e-04 | 5.9e-02 | 1.000 |
| 11 | 1 | 6.7e-03 | 4.6e-04 | 1.0e-01 | 1.000 | 3.4e-04 | 3.3e-04 | 5.3e-04 | 1.000 |
| 11 | 2 | 3.9e-04 | 3.8e-04 | 7.2e-04 | 1.000 | 2.7e-04 | 2.6e-04 | 5.0e-04 | 1.000 |
| 13 | 0 | 6.8e-03 | 7.0e-04 | 1.3e-01 | 1.000 | 5.0e-04 | 4.6e-04 | 1.3e-03 | 1.000 |
| 13 | 1 | 7.1e-03 | 5.7e-04 | 1.2e-01 | 0.997 | 4.3e-04 | 4.2e-04 | 6.1e-04 | 1.000 |
| 13 | 2 | 5.5e-04 | 5.3e-04 | 1.2e-03 | 1.000 | 4.0e-04 | 3.8e-04 | 9.8e-04 | 0.997 |
| 17 | 0 | 3.4e-04 | 3.1e-04 | 5.7e-04 | 1.000 | 1.7e-04 | 1.5e-04 | 3.4e-04 | 1.000 |
| 17 | 1 | 3.5e-04 | 3.3e-04 | 8.0e-04 | 0.997 | 2.2e-03 | 1.9e-04 | 4.5e-02 | 0.997 |
| 17 | 2 | 4.3e-04 | 4.2e-04 | 6.8e-04 | 1.000 | 4.2e-03 | 2.8e-04 | 5.9e-02 | 1.000 |
| 18 | 0 | 7.4e-04 | 7.3e-04 | 1.1e-03 | 0.997 | 3.9e-03 | 5.7e-04 | 6.1e-02 | 1.000 |
| 20 | 0 | 4.5e-04 | 4.4e-04 | 6.6e-04 | 1.000 | 3.4e-04 | 3.3e-04 | 5.1e-04 | 1.000 |
| 23 | 0 | 3.7e-04 | 3.5e-04 | 8.4e-04 | 1.000 | 2.2e-04 | 2.0e-04 | 6.5e-04 | 1.000 |

- The typical position is 1.3 to 2 times further from FP32 than before, in all 21 cases. More is rounded now, each layer application's output included, which the comparison sees directly.
- The largest errors grew: whole tensor from 4.7e-3 to 7.1e-3, and worst position from 0.061 to 0.13 (layer 13, pass 0). Which cases have far-off positions changed too.
- On the earlier code, a diagnostic traced such positions to tokens sent to a different 8th expert (see below). It wasn't repeated here, so that cause is inferred for these numbers.
- The reference ran in FP32 throughout. That the engine rounds where the reference does in FP16 is checked on the tiny config, in [tests/test_precision.py](../../tests/test_precision.py), not on the real weights.
- Layer parity has still not been run past position 8,192 on the real weights: there log scaling is checked on the tiny config only.

### Context cap

Prefilling 32,768 tokens and producing the last logits took 1,441 s (1,484 s before). In GiB:

| GPU | Weights | KV cache | Scratch | Peak allocated | Peak reserved | The GPU has |
|---|---|---|---|---|---|---|
| 0 | 8.54 | 0.60 | 1.61 | 10.75 | 14.43 | 14.56 |
| 1 | 9.14 | 0.57 | 1.62 | 11.33 | 14.42 | 14.56 |

Scratch is within the budget of 2.5 GiB, and down from 1.99: attention's logits now stay in FP16 until the softmax. The reserved figure is what PyTorch's allocator held on to, fragmentation included. It nearly fills the GPU, though the tensors in use never pass 11.4 GiB. The next token is the same as before (id 11), with a logit of 29.33 against 29.28.

### Speed

| Measurement | Tokens/s | 2026-11-30 |
|---|---|---|
| Prefill, 32,768 tokens | 22.7 | 22.1 |
| Prefill, long passage with logits at every position | 24.1 | 23.6 |
| Prefill, short passage with logits at every position | 20.8 | 20.4 |
| Prefill, layer-parity passage of 339 tokens in one go | 26.9 | not recorded |
| Decode, over the transcript | 0.78 | 0.77 |
| Prefill, over the transcript's prompts of 39–120 tokens | 6.5 | 6.4 |

The stages took 2.6 h of GPU quota, 116 minutes of it in the transcript, whose long prompt ran to 3,883 of its 4,096 tokens (2,315 before). A transcript whose prompts all ran to their limits would take about 2.4 h by itself.

### Transcript

All six prompts ended by themselves. The reasoning and instruction-following outputs are token for token those of 2026-11-30. The other four start the same and diverge later; the long one, which is sampled, after 47 tokens.

### Proposed thresholds

In [tests/tolerances.py](../../tests/tolerances.py). **They don't gate.** To accept them, set `REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED = True` and `PERPLEXITY_THRESHOLDS_ACCEPTED = True`. This run stayed within the previous proposals too, which it ran against.

Layer parity, about 3 times the largest value measured:

| Measurement | Largest measured | Proposed | Previously proposed |
|---|---|---|---|
| `median_position_relative_l2` | 7.3e-4 | 2.5e-3 | 2e-3 |
| `relative_l2` | 7.1e-3 | 2.2e-2 | 1.5e-2 |
| `worst_position_relative_l2` | 0.13 | 0.4 | 0.2 |

Perplexity, about 2% above what was measured:

| Passage | Measured | Proposed | Previously proposed |
|---|---|---|---|
| `short` | 4.840 | 4.94 | 4.9 |
| `long_context` | 13.879 | 14.15 | 14.15 |

## Earlier runs, before the casts followed the reference

Everything below measured the engine as it was up to 2026-12-01, when it kept FP32 states unrounded between matmuls. It no longer describes the code.

### Full run, 2026-11-30

The first run of every stage on 2×T4, from clean commit `5ba37e7`: FP16, split at layer 13, prefill chunks of 256. All stages passed and every logit was finite. Dates are UTC.

| File | What it is |
|---|---|
| [report](2026-11-30-full-run-t4.json) | The run's measurements |
| [transcript](2026-11-30-full-run-transcript.md) | What the model wrote then |
| [CPU rehearsal](2026-11-30-full-run-cpu-rehearsal.json) | The same job on a Kaggle CPU machine, in FP32, on a little text |
| [long-passage diagnostic](2026-12-01-long-passage-diagnostic-t4.json) | A second T4 run, see below |

#### Perplexity

| Passage | Predictions counted | Perplexity |
|---|---|---|
| short (Darwin, 1,074 tokens) | all 1,073 | 4.805 |
| long (Thoreau, 12,529 tokens) | the 4,336 from position 8,192 on | 13.876 |
| long, over all positions | all 12,528 | 13.931 |

#### Context cap

Prefilling 32,768 tokens and producing the last logits took 1,484 s. In GiB:

| GPU | Weights | KV cache | Scratch | Peak allocated | Peak reserved | The GPU has |
|---|---|---|---|---|---|---|
| 0 | 8.54 | 0.60 | 1.99 | 11.12 | 14.43 | 14.56 |
| 1 | 9.14 | 0.57 | 1.99 | 11.70 | 14.42 | 14.56 |

Scratch is within the budget of 2.5 GiB. The reserved figure is what PyTorch's allocator held on to, fragmentation included. It nearly fills the GPU, though the tensors in use never pass 11.7 GiB.

#### Speed

| Measurement | Tokens/s |
|---|---|
| Prefill, 32,768 tokens | 22.1 |
| Prefill, long passage with logits at every position | 23.6 |
| Decode, over the transcript | 0.77 |
| Prefill, over the transcript's prompts of 39–120 tokens | 6.4 |

The stages took 2.1 h of GPU quota, 82 minutes of it in the transcript. A transcript whose prompts all ran to their limits would take about 2.4 h by itself.

#### Why the long passage scores so much higher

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
- Layer parity on the passage's first 1,500 tokens, past the window of 1,024: over layers 0, 1, 5, 7, 11, 18 and 23, the largest whole-tensor error was 4.3e-3, median position 4.6e-4 and worst position 0.12, all within the layer-parity thresholds proposed then.

Layer parity has not been run past position 8,192 on the real weights: there log scaling is checked on the tiny config only.

That run's code was temporary and isn't committed.

#### Layer parity in this run

All 21 cases measured exactly what the confirmation run below did.

### Layer parity, 2026-11-30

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

### Cost of a layer-parity run

The first run took 7.1 minutes of stages (install 108 s, download 100 s, layer parity 218 s, of which loading the model took 31 s), about 0.14 h of GPU quota. Peak GPU memory was 8.69 and 9.92 GiB.
