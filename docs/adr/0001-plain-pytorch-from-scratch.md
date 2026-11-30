# Write the engine from scratch in plain PyTorch

The engine is a few hundred lines of our own PyTorch, built for one model. We aren't extending llama.cpp/ggml, vLLM, SGLang or transformers' model classes. The goal is freedom to change any part of inference with minimal code and edit-and-run iteration. Each of those projects would mean working around large abstractions built for many models. A custom kernel (for example Triton) is added only when profiling shows a need, and it must keep a pure-PyTorch fallback.
