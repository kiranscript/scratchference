# Own the forward pass, borrow everything else

We write only what decides how inference runs: the forward pass, the KV cache, decoding the expert weights, sampling and scheduling. Everything else is borrowed, but only if it connects at a standard interface outside the model, so it can be swapped without touching engine code:

- Evals: the engine serves an OpenAI-compatible API, and EvalScope (`--eval-type openai_api`) or lm-evaluation-harness evaluates it. EvalScope's built-in local-model mode would evaluate transformers' implementation, not our engine.
- Tokenizer and chat template: the checkpoint's own `tokenizer.json` and `chat_template.jinja`.
- Weights: the `safetensors` library with memory mapping.

If a tool would need hooks inside the model, we write that part ourselves.
