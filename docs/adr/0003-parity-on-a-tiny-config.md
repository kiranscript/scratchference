# Prove correctness by parity with transformers on a tiny config

Correctness means parity with the reference. Most tests use a tiny config with random weights, not the real checkpoint, so they run in seconds on a laptop CPU. The real checkpoint needs a cloud GPU and a 19.5 GB download.

Tiers:
1. Tiny-config parity for prefill. Token-by-token decode with the KV cache must match prefill.
2. Expert-weight decoding checked on single real tensors, fetched with HTTP range requests.
3. Full checkpoint on a cloud GPU, then evals.

transformers is a test dependency only, never an inference-time one.
