# Headline Comparison (#39, #42)

- Report (charts & tables): [index.html](index.html)
- JSON report: [report.json](report.json)
- 2×T4 same-session run (`20261206-170735-1093`, commit `e050351`): **GOAL MET**
  - Pooled decode (64 + 2,048 tok prompts, 128 new tokens each): **scratchference (FP16) `23.96` tok/s** (`24.35` @ 64 tok, `23.58` @ 2,048 tok) vs **`llama.cpp` NVFP4 `18.17` tok/s** (`llama-bench tg32`: **`22.81` tok/s**) and **`llama.cpp` IQ4_NL `19.66` tok/s** (`tg32`: **`22.80` tok/s**).
  - Parity & quality in the same run: greedy tokens match `100%` (128/128) on the 2,048-token prompt and match through token 12 on the 64-token prompt (`first_diff_index: 12`); layer parity (`21` layer/pass checks) and perplexity (`4.8118` short, `13.866` long context) pass within thresholds.
  - Code size: `3,352` lines across `src/scratchference/*.py` (`+991` vs pre-`#42` `2,361` lines).
