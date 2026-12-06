# Decode benchmark (#34, #36, #38, #35, #37)

- Report (tables & charts): [index.html](index.html)
- Local RTX 3050 "before" JSON (#34): [2026-12-02-local-rtx3050-before.json](2026-12-02-local-rtx3050-before.json)
- Local RTX 3050 "after #36" JSON: [2026-12-02-local-rtx3050-after-36.json](2026-12-02-local-rtx3050-after-36.json)
- Local RTX 3050 "after #38" JSON: [2026-12-02-local-rtx3050-ticket-38.json](2026-12-02-local-rtx3050-ticket-38.json)
- Local RTX 3050 "after #35" JSON: [2026-12-02-local-rtx3050-after-35.json](2026-12-02-local-rtx3050-after-35.json)
- Local RTX 3050 "after #37" JSON: [2026-12-02-local-rtx3050-after-37.json](2026-12-02-local-rtx3050-after-37.json)
- Local RTX 3050 "after #37 (graph reuse, capture excluded from `decode_seconds`)" JSON: [2026-12-02-local-rtx3050-after-37-reuse.json](2026-12-02-local-rtx3050-after-37-reuse.json)
- 2×T4 Step 1 profile (#42, Kaggle run `20261203-094029-68aa`): [2026-12-03-t4-profile.json](2026-12-03-t4-profile.json)
  - Tiny-width CUDA graph replay: `12,221` kernels in `29.62 ms` (`2.42 µs/node`) baseline → `9,658` kernels in `23.93 ms` (`-2,563` nodes, `-5.69 ms`) with Step 2 `F.rms_norm` → `8,441` kernels in `20.56 ms` (`-3,780` nodes, `-9.06 ms`) with Step 4 partial; 2-GPU split (`13`) adds `+0.41 ms` (`20.97 ms`).
  - Real-size NVFP4 (1 token, 8/128 experts): read-only floor `0.134 ms` (W13) + `0.071 ms` (W2) = `0.205 ms`; baseline `FUSED_ACT` `0.371 + 0.224 = 0.595 ms` (`2.90×` floor, `26.2 ms` over 44 calls); Step 3 `EPILOGUE_ACT` best tile `(16, 128, 4)` = `0.373 + 0.192 = 0.566 ms` (`24.9 ms` over 44 calls).
  - Real-size MXFP8 (1 token, 8/128 experts): read-only floor `0.216 + 0.111 = 0.327 ms`; baseline `0.383 + 0.242 = 0.625 ms`; Step 3 `EPILOGUE_ACT` best tile `(16, 128, 4)` = `0.355 + 0.185 = 0.540 ms` (`2.16 ms` over 4 calls).
  - Interconnect: P2P disabled (`False`), single `cuda:0→cuda:1` hop `29–48 µs`; T4 boost clocks held `1590 MHz` / `5000 MHz` with zero throttling during replay (`0x4` power cap only during 922 MB unembedding at end).
- 2×T4 Step 5/7 profile (#42, Kaggle run `20261203-102933-1042`): [2026-12-03-t4-profile-after.json](2026-12-03-t4-profile-after.json)
  - Tiny-width CUDA graph replay: `11,581` kernels (`28.7919 ms` min) baseline → `9,018` (`22.966 ms`) with `F.rms_norm` → `3,239` kernels (`9.3436 ms` min, `9.3937 ms` median) with decode kernels + Step 4 cuts; 2-GPU split (`13`) is `3,347` kernels (`10.9048 ms` min, `13.1184 ms` median).
  - Real-size NVFP4 (1 token, 8/128 experts): `u64_lut64` `m32_k128_w4` `0.2733 + 0.1348 = 0.4081 ms` (vs `m32_k128_w2` `0.5021 ms`, `m16_k128_w4` `0.4733 ms`); exhaustive 16×256 check `0` mismatches (`max_rel = 0.0`).
  - Dense / unembedding microbench: `unembed_2304_200058` `3.6894 ms` min (`5.2415 ms` median) vs `split_unembed_2gpu` `2.5298 ms` min (`2.56 ms` median).
- 2×T4 same-session headline (#39 / #42, Kaggle run `20261206-170735-1093`): see [../headline/](../headline/) — `23.96` tok/s pooled FP16 decode (`24.35` @ 64 tok, `23.58` @ 2,048 tok) vs `llama.cpp` NVFP4 `18.17` tok/s prompt / `22.81` tok/s `tg32`.
