# GPU run measurements

Reports kept from GPU runs. A run writes its report and logs to `gpu-runs/`, which git ignores.

## Layer parity, 2026-11-30

The first measurements, on [the fixed passage](../../gpu_run/passages/layer_parity.txt) (339 tokens).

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

## Cost of a run

The first run took 7.1 minutes of stages (install 108 s, download 100 s, layer parity 218 s, of which loading the model took 31 s), about 0.14 h of GPU quota. Peak GPU memory was 8.69 and 9.92 GiB.
