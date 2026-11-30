# Prove correctness by parity with transformers on a tiny config

Correctness means parity with the reference. Most tests use a tiny config with random weights, not the real checkpoint, so they run in seconds on a laptop CPU. The real checkpoint needs a cloud GPU and a 19.5 GB download.

Tiers:
1. Tiny-config parity for prefill. Token-by-token decode with the KV cache must match prefill.
2. Expert-weight decoding checked against the reference's own decoder and hand-computed values, on small committed slices of real checkpoint tensors.
3. A GPU run on Kaggle, started from the command line. Layer parity comes first: no full-size reference fits in memory, so the engine's FP16 layer applications on the GPU are compared with the reference's FP32 layers on the CPU, one at a time. Then perplexity on fixed passages, then a transcript. Its thresholds are set from the first run and accepted by a person.

transformers is a test dependency only, never an inference-time one.
