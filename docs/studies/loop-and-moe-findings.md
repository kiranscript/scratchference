# Inkling 2 Mini loop ablations and MoE routing

Both Kaggle 2×T4 jobs passed with finite logits. Track 1 evaluated 12 conditions in run `20261202-061613-4db4`. Track 3 evaluated seven in run `20261202-100833-3932`. Both runs used the pinned Inkling 2 Mini checkpoint at `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` and engine commit `f68efd2860d5a04dc5397c8a360c3e022cdc0f86`. [Track 1 results](2026-12-02-loop-ablations-t4.json) · [Track 3 results](2026-12-02-moe-routing-t4.json)

## How to read the measurements

The baseline and every intervention ran the model in FP16. KL uses the full vocabulary in FP32, with the baseline as the reference distribution. Top-1 agreement compares the most likely token with the baseline. Positive perplexity deltas mean the intervention assigned less probability to the passage's observed tokens on average.

Tier A combines predicted-token-weighted means across the prose, code, mathematics, and non-English passages. Tier B scores the long prose passage from position 8,192. Confidence intervals use paired resamples of contiguous token blocks within each passage. They characterize variability within these passages.

## Track 1 findings

**KV sharing.** Reusing pass 2's KV in pass 3 on global loop layers was the lowest-KL sharing condition on every passage. On long prose it had mean KL of 0.0235 (95% CI 0.0225–0.0250), 92.4% top-1 agreement, and a 1.81% perplexity increase. It removes 25% of the model's global KV entries. Reusing pass 1 on both later passes at those layers removes 50%, with a 4.02% long-prose perplexity increase. Broad sharing across both local and global loop layers raised long-prose perplexity by 35.55%. The pass 2→3 global-only option is the clearest candidate for a serving engine to evaluate against its quality budget. These KV savings describe cache entries.

**Message gates.** Bypassing the key gate had the smallest KL among individual channels on all four Tier A passages. The value and MLP gates had the largest aggregate KL, at 0.161 and 0.165 respectively, with their order varying by passage. Turning all gates off raised long-prose perplexity by 82.22% and cut top-1 agreement to 60.7%. The individual key-gate result supports testing selective changes while retaining the value and MLP gates. The study tested individual gate ablations on Tier A.

**Block attention residuals.** Dropping prelude reads on their own gave Tier A mean KL of 0.0401. Keeping only the latest loop boundary and the current partial state gave 0.6647 and raised long-prose perplexity by 74.14%. Broader removal of saved-state reads deserves caution when simplifying loop execution.

## Track 3 findings

**Routing overlap.** Baseline routing selected a mean of 13.53–14.12 distinct experts per token and loop layer across the three passes, with a per-passage p95 of 18–19. Pass 1 and pass 3 had the lowest Jaccard overlap on all passages. Pass 2's expert IDs covered 61.3–67.7% of pass 3's selected routing weight, compared with 50.5–60.3% for pass 1's IDs. Normalized expert-use entropy ranged from 0.511 to 0.924 across passages, loop layers, and passes. Long-prose telemetry covers the full passage.

**Pass-wise top-k.** The `6/6/6` schedule had the lowest mean KL among the schedules on every Tier A passage and used 25% fewer loop expert slots than `8/8/8`. At the equal-budget reduction of one third, `4/6/6` had the lowest mean KL across all Tier A passages. The long passage compared `4/4/8` with `8/4/4`. They had similar mean KL, and their perplexity increases were 3.51% and 5.54%, respectively. `4/4/4` halved the loop expert slots and raised long-prose perplexity by 7.01%. The slot counts approximate expert matmul work. Serving engines can use `6/6/6` as the first candidate at a moderate budget and validate `4/6/6` past position 8,192 before adopting the larger reduction.

| Schedule | Loop expert slots saved | Tier A mean KL | Tier A top-1 | Long-prose perplexity change |
| --- | --- | --- | --- | --- |
| `6/6/6` | 25% | 0.02031 | 94.4% | — |
| `4/6/6` | 33⅓% | 0.03177 | 93.3% | — |
| `4/4/8` | 33⅓% | 0.04254 | 92.2% | +3.51% |
| `8/4/4` | 33⅓% | 0.05668 | 90.4% | +5.54% |
| `4/4/4` | 50% | 0.07417 | 89.4% | +7.01% |

**Expert reuse.** Reusing pass 2's expert IDs in pass 3 incurred less KL than pinning both later passes to pass 1 on every passage. On long prose, pass 2→3 reuse had 89.8% top-1 agreement and raised perplexity by 4.00%. Pinning to pass 1 gave 84.5% agreement and raised perplexity by 7.48%. From the baseline set sizes, pass 2→3 reuse reduces the mean number of distinct experts per token and layer by 19.0–21.5% across passages. Reusing pass 1 for both later passes reduces the union to eight experts, or roughly 41–43% below baseline. The estimates assume reuse across passes. Actual bandwidth depends on expert residency and batching. Pass 2→3 is the lower-drift policy to test for expert offloading.

## Per-passage evidence

Each table reports mean and p99 KL, top-1 agreement, and absolute perplexity delta. Brackets contain the per-passage 95% confidence intervals. Long prose includes the conditions selected for Tier B.

<details>
<summary>perplexity_short</summary>

| Condition | Mean KL [95% CI] | p99 KL | Top-1 [95% CI] | ΔPPL [95% CI] |
| --- | --- | --- | --- | --- |
| `kv_p1_to_p23_all` | 0.4063 [0.3728, 0.4421] | 2.104 | 0.731 [0.702, 0.759] | +3.08 [+2.51, +3.77] |
| `kv_p1_to_p23_local` | 0.2514 [0.2258, 0.2794] | 1.421 | 0.789 [0.760, 0.819] | +1.85 [+1.46, +2.36] |
| `kv_p1_to_p23_global` | 0.07123 [0.06309, 0.07953] | 0.421 | 0.880 [0.862, 0.897] | +0.549 [+0.398, +0.728] |
| `kv_p2_to_p3_all` | 0.1449 [0.1298, 0.1605] | 0.7692 | 0.838 [0.815, 0.862] | +0.955 [+0.704, +1.24] |
| `kv_p2_to_p3_global` | 0.02824 [0.02505, 0.03147] | 0.1917 | 0.925 [0.911, 0.938] | +0.188 [+0.0971, +0.293] |
| `bypass_gate_attn` | 0.07045 [0.06219, 0.08041] | 0.4381 | 0.883 [0.860, 0.903] | +0.505 [+0.366, +0.677] |
| `bypass_gate_k` | 0.03166 [0.02591, 0.03912] | 0.2118 | 0.919 [0.903, 0.935] | +0.225 [+0.0971, +0.365] |
| `bypass_gate_v` | 0.1845 [0.1656, 0.2039] | 1.068 | 0.821 [0.800, 0.843] | +1.19 [+0.937, +1.47] |
| `bypass_gate_mlp` | 0.223 [0.2074, 0.2393] | 1.197 | 0.783 [0.758, 0.808] | +1.58 [+1.27, +1.93] |
| `bypass_gate_all` | 0.7744 [0.7166, 0.8368] | 3.694 | 0.619 [0.584, 0.652] | +7.1 [+5.86, +8.56] |
| `block_res_drop_prelude` | 0.06671 [0.04807, 0.08811] | 0.6166 | 0.899 [0.879, 0.919] | +0.492 [+0.3, +0.699] |
| `block_res_latest_only` | 0.8354 [0.783, 0.8995] | 3.275 | 0.603 [0.570, 0.633] | +7.88 [+6.76, +9.32] |
| `topk_8_4_4` | 0.0784 [0.07089, 0.08806] | 0.5283 | 0.867 [0.849, 0.884] | +0.296 [+0.162, +0.445] |
| `topk_4_4_8` | 0.0588 [0.05053, 0.06925] | 0.5037 | 0.894 [0.872, 0.914] | +0.389 [+0.256, +0.561] |
| `topk_4_6_6` | 0.04008 [0.03473, 0.04596] | 0.2706 | 0.914 [0.899, 0.928] | +0.109 [+0.031, +0.189] |
| `topk_6_6_6` | 0.02964 [0.02568, 0.03409] | 0.1988 | 0.933 [0.918, 0.946] | -0.00871 [-0.0873, +0.0784] |
| `topk_4_4_4` | 0.1039 [0.09019, 0.1197] | 0.7952 | 0.859 [0.837, 0.881] | +0.59 [+0.364, +0.856] |
| `route_p1_to_p23` | 0.1249 [0.1124, 0.1388] | 0.7442 | 0.828 [0.803, 0.853] | +0.873 [+0.686, +1.1] |
| `route_p2_to_p3` | 0.05829 [0.05361, 0.06414] | 0.3073 | 0.883 [0.860, 0.905] | +0.359 [+0.255, +0.48] |

</details>

<details>
<summary>code</summary>

| Condition | Mean KL [95% CI] | p99 KL | Top-1 [95% CI] | ΔPPL [95% CI] |
| --- | --- | --- | --- | --- |
| `kv_p1_to_p23_all` | 0.3452 [0.3137, 0.3833] | 2.812 | 0.807 [0.784, 0.829] | +1.18 [+0.917, +1.5] |
| `kv_p1_to_p23_local` | 0.1436 [0.1253, 0.1643] | 1.387 | 0.875 [0.853, 0.896] | +0.43 [+0.295, +0.604] |
| `kv_p1_to_p23_global` | 0.03387 [0.02992, 0.03782] | 0.253 | 0.947 [0.935, 0.959] | +0.115 [+0.069, +0.178] |
| `kv_p2_to_p3_all` | 0.0974 [0.08439, 0.1108] | 0.748 | 0.910 [0.892, 0.929] | +0.299 [+0.192, +0.428] |
| `kv_p2_to_p3_global` | 0.01347 [0.01181, 0.01523] | 0.09278 | 0.966 [0.956, 0.976] | +0.0368 [+0.00574, +0.0795] |
| `bypass_gate_attn` | 0.03625 [0.02962, 0.0435] | 0.442 | 0.940 [0.928, 0.953] | +0.0638 [+0.0277, +0.108] |
| `bypass_gate_k` | 0.0167 [0.01409, 0.01971] | 0.1389 | 0.960 [0.950, 0.970] | +0.0472 [+0.0155, +0.0756] |
| `bypass_gate_v` | 0.1193 [0.1036, 0.1369] | 1.133 | 0.895 [0.876, 0.914] | +0.332 [+0.212, +0.475] |
| `bypass_gate_mlp` | 0.09084 [0.07673, 0.1057] | 0.6914 | 0.901 [0.882, 0.921] | +0.233 [+0.151, +0.34] |
| `bypass_gate_all` | 0.6043 [0.5571, 0.6509] | 2.977 | 0.713 [0.684, 0.745] | +2.32 [+1.77, +3.08] |
| `block_res_drop_prelude` | 0.02378 [0.01724, 0.03178] | 0.2247 | 0.952 [0.940, 0.963] | +0.0529 [+0.0208, +0.0941] |
| `block_res_latest_only` | 0.5541 [0.4901, 0.6135] | 3.035 | 0.744 [0.712, 0.779] | +2.15 [+1.55, +2.86] |
| `topk_8_4_4` | 0.03538 [0.02933, 0.04192] | 0.3626 | 0.940 [0.925, 0.953] | +0.0934 [+0.0437, +0.147] |
| `topk_4_4_8` | 0.02895 [0.02281, 0.03539] | 0.3236 | 0.951 [0.935, 0.965] | +0.0173 [-0.023, +0.0611] |
| `topk_4_6_6` | 0.02115 [0.01741, 0.02513] | 0.2276 | 0.957 [0.945, 0.967] | -0.00724 [-0.0411, +0.0252] |
| `topk_6_6_6` | 0.01414 [0.01149, 0.01719] | 0.16 | 0.960 [0.948, 0.971] | +0.00746 [-0.0219, +0.0354] |
| `topk_4_4_4` | 0.04763 [0.03862, 0.05707] | 0.4248 | 0.933 [0.918, 0.948] | +0.0978 [+0.0459, +0.156] |
| `route_p1_to_p23` | 0.06034 [0.05068, 0.06975] | 0.4462 | 0.924 [0.909, 0.939] | +0.175 [+0.101, +0.254] |
| `route_p2_to_p3` | 0.02541 [0.02091, 0.03028] | 0.1909 | 0.960 [0.950, 0.970] | +0.0932 [+0.048, +0.148] |

</details>

<details>
<summary>mathematics</summary>

| Condition | Mean KL [95% CI] | p99 KL | Top-1 [95% CI] | ΔPPL [95% CI] |
| --- | --- | --- | --- | --- |
| `kv_p1_to_p23_all` | 0.3758 [0.325, 0.4306] | 3.828 | 0.801 [0.776, 0.826] | +1.73 [+1.3, +2.26] |
| `kv_p1_to_p23_local` | 0.1468 [0.1274, 0.166] | 1.257 | 0.872 [0.853, 0.891] | +0.615 [+0.421, +0.838] |
| `kv_p1_to_p23_global` | 0.03959 [0.03504, 0.0444] | 0.3444 | 0.937 [0.925, 0.949] | +0.121 [+0.0536, +0.192] |
| `kv_p2_to_p3_all` | 0.1197 [0.09879, 0.1416] | 1.035 | 0.891 [0.870, 0.910] | +0.473 [+0.323, +0.643] |
| `kv_p2_to_p3_global` | 0.01785 [0.01561, 0.02024] | 0.1509 | 0.961 [0.951, 0.970] | +0.0499 [+0.00748, +0.0939] |
| `bypass_gate_attn` | 0.03687 [0.03169, 0.04263] | 0.3449 | 0.936 [0.923, 0.948] | +0.134 [+0.0673, +0.224] |
| `bypass_gate_k` | 0.01725 [0.01429, 0.02105] | 0.1421 | 0.953 [0.943, 0.962] | +0.0389 [-0.00793, +0.0892] |
| `bypass_gate_v` | 0.134 [0.1172, 0.1516] | 1.205 | 0.883 [0.867, 0.900] | +0.511 [+0.349, +0.697] |
| `bypass_gate_mlp` | 0.1127 [0.09829, 0.1278] | 0.9102 | 0.886 [0.866, 0.904] | +0.336 [+0.222, +0.481] |
| `bypass_gate_all` | 0.7305 [0.6548, 0.8123] | 5.771 | 0.699 [0.671, 0.727] | +3.91 [+3.06, +5.03] |
| `block_res_drop_prelude` | 0.03121 [0.01949, 0.04772] | 0.3393 | 0.945 [0.930, 0.960] | +0.0858 [+0.02, +0.162] |
| `block_res_latest_only` | 0.5404 [0.4872, 0.5882] | 2.86 | 0.746 [0.719, 0.776] | +2.57 [+1.96, +3.32] |
| `topk_8_4_4` | 0.04263 [0.03682, 0.04904] | 0.3738 | 0.929 [0.913, 0.944] | +0.138 [+0.0818, +0.211] |
| `topk_4_4_8` | 0.02839 [0.02417, 0.03334] | 0.2986 | 0.945 [0.934, 0.957] | +0.0253 [-0.038, +0.0847] |
| `topk_4_6_6` | 0.02457 [0.01994, 0.03033] | 0.2338 | 0.951 [0.939, 0.962] | +0.0173 [-0.0393, +0.0661] |
| `topk_6_6_6` | 0.01478 [0.01245, 0.01769] | 0.1472 | 0.960 [0.951, 0.970] | +0.0229 [-0.0172, +0.064] |
| `topk_4_4_4` | 0.05275 [0.04513, 0.06151] | 0.555 | 0.918 [0.900, 0.935] | +0.109 [+0.0382, +0.191] |
| `route_p1_to_p23` | 0.06622 [0.05949, 0.07333] | 0.512 | 0.909 [0.890, 0.924] | +0.231 [+0.147, +0.33] |
| `route_p2_to_p3` | 0.02957 [0.02529, 0.03387] | 0.2261 | 0.943 [0.930, 0.955] | +0.0958 [+0.0425, +0.155] |

</details>

<details>
<summary>non_english</summary>

| Condition | Mean KL [95% CI] | p99 KL | Top-1 [95% CI] | ΔPPL [95% CI] |
| --- | --- | --- | --- | --- |
| `kv_p1_to_p23_all` | 0.6798 [0.6401, 0.7217] | 3.23 | 0.618 [0.598, 0.637] | +7.35 [+6.41, +8.47] |
| `kv_p1_to_p23_local` | 0.2972 [0.2705, 0.3282] | 1.713 | 0.761 [0.739, 0.782] | +2.61 [+2.09, +3.27] |
| `kv_p1_to_p23_global` | 0.1014 [0.09451, 0.1098] | 0.4762 | 0.859 [0.842, 0.876] | +0.839 [+0.671, +1.04] |
| `kv_p2_to_p3_all` | 0.2158 [0.2005, 0.2347] | 1.108 | 0.793 [0.776, 0.812] | +1.76 [+1.46, +2.13] |
| `kv_p2_to_p3_global` | 0.04586 [0.04292, 0.04928] | 0.2309 | 0.899 [0.885, 0.913] | +0.419 [+0.307, +0.538] |
| `bypass_gate_attn` | 0.07752 [0.06755, 0.08994] | 0.5261 | 0.870 [0.850, 0.887] | +0.467 [+0.213, +0.766] |
| `bypass_gate_k` | 0.03132 [0.02761, 0.03545] | 0.2165 | 0.917 [0.902, 0.930] | +0.179 [+0.07, +0.303] |
| `bypass_gate_v` | 0.2159 [0.2017, 0.2305] | 1.048 | 0.773 [0.754, 0.792] | +1.71 [+1.34, +2.09] |
| `bypass_gate_mlp` | 0.2534 [0.2291, 0.2792] | 1.546 | 0.762 [0.738, 0.783] | +2.15 [+1.73, +2.69] |
| `bypass_gate_all` | 1.104 [1.053, 1.157] | 4.393 | 0.500 [0.477, 0.524] | +14.8 [+13.1, +17.1] |
| `block_res_drop_prelude` | 0.04816 [0.04031, 0.05783] | 0.4447 | 0.904 [0.887, 0.920] | +0.301 [+0.172, +0.463] |
| `block_res_latest_only` | 0.7932 [0.7297, 0.8606] | 3.491 | 0.583 [0.554, 0.612] | +9.75 [+7.86, +11.9] |
| `topk_8_4_4` | 0.07824 [0.06893, 0.09122] | 0.5564 | 0.868 [0.852, 0.883] | +0.437 [+0.271, +0.637] |
| `topk_4_4_8` | 0.06017 [0.05236, 0.07042] | 0.5257 | 0.888 [0.872, 0.902] | +0.298 [+0.113, +0.546] |
| `topk_4_6_6` | 0.04436 [0.03888, 0.05004] | 0.364 | 0.901 [0.884, 0.917] | +0.178 [+0.0469, +0.317] |
| `topk_6_6_6` | 0.02613 [0.02281, 0.03021] | 0.1795 | 0.920 [0.905, 0.933] | +0.11 [+0.00822, +0.22] |
| `topk_4_4_4` | 0.1035 [0.09198, 0.1177] | 0.7759 | 0.852 [0.834, 0.870] | +0.566 [+0.33, +0.887] |
| `route_p1_to_p23` | 0.1239 [0.1154, 0.1329] | 0.6816 | 0.827 [0.810, 0.847] | +0.764 [+0.525, +1.04] |
| `route_p2_to_p3` | 0.04835 [0.04407, 0.05369] | 0.2652 | 0.897 [0.881, 0.912] | +0.192 [+0.0351, +0.359] |

</details>

<details>
<summary>perplexity_long</summary>

| Condition | Mean KL [95% CI] | p99 KL | Top-1 [95% CI] | ΔPPL [95% CI] |
| --- | --- | --- | --- | --- |
| `kv_p1_to_p23_all` | 0.3513 [0.3394, 0.3641] | 1.686 | 0.711 [0.696, 0.724] | +4.93 [+4.36, +5.59] |
| `kv_p1_to_p23_local` | 0.1964 [0.1888, 0.2041] | 1.002 | 0.786 [0.771, 0.800] | +2.29 [+1.93, +2.72] |
| `kv_p1_to_p23_global` | 0.05649 [0.05411, 0.05885] | 0.2908 | 0.881 [0.871, 0.891] | +0.558 [+0.428, +0.706] |
| `kv_p2_to_p3_all` | 0.1198 [0.1157, 0.1243] | 0.5642 | 0.837 [0.826, 0.848] | +1.43 [+1.2, +1.68] |
| `kv_p2_to_p3_global` | 0.02355 [0.0225, 0.02496] | 0.1258 | 0.924 [0.916, 0.932] | +0.252 [+0.156, +0.346] |
| `bypass_gate_all` | 0.6557 [0.6352, 0.6767] | 2.824 | 0.607 [0.591, 0.620] | +11.4 [+10.4, +12.7] |
| `block_res_latest_only` | 0.6156 [0.5985, 0.6353] | 2.568 | 0.614 [0.599, 0.629] | +10.3 [+9.28, +11.4] |
| `topk_8_4_4` | 0.06365 [0.06024, 0.06738] | 0.3887 | 0.862 [0.850, 0.874] | +0.769 [+0.567, +0.97] |
| `topk_4_4_8` | 0.06275 [0.0584, 0.06804] | 0.4829 | 0.864 [0.852, 0.876] | +0.487 [+0.296, +0.715] |
| `topk_4_4_4` | 0.09551 [0.08963, 0.1019] | 0.6946 | 0.840 [0.827, 0.853] | +0.973 [+0.732, +1.26] |
| `route_p1_to_p23` | 0.09707 [0.09196, 0.1038] | 0.527 | 0.845 [0.832, 0.857] | +1.04 [+0.824, +1.3] |
| `route_p2_to_p3` | 0.04287 [0.04109, 0.04484] | 0.2238 | 0.898 [0.887, 0.908] | +0.555 [+0.424, +0.703] |

</details>
