"""Every tolerance and accepted baseline lives here."""

import torch

# Layer parity on the tiny config: max absolute difference, FP32 on CPU.
LAYER_PARITY_MAX_ABS_DIFF = 1e-4

# Messages on the tiny config: max absolute difference, FP32 on CPU.
MESSAGE_PARITY_MAX_ABS_DIFF = 1e-4

# Whole-model logits on the tiny config, run in one go or in pieces through the cache: max absolute difference, FP32
# on CPU.
MODEL_PARITY_MAX_ABS_DIFF = 1e-4

# Whole-model logits on the tiny config in a lower compute precision, against the FP32 reference. Measured: 0.77 in
# FP16 and 0.94 in BF16, whose rounding is enough to change which experts a token goes to. The reference's own runs in
# those precisions differ from its FP32 one by as much: 0.78 and 0.94.
LOW_PRECISION_MODEL_MAX_ABS_DIFF = 1.5

# Layer parity on the tiny config with the engine and the reference both in FP16, or both in BF16: max absolute
# difference of a layer application that rounds where the reference rounds, far below the rounding of either precision
# (about 5e-4 in FP16 near 1).
SAME_PRECISION_MAX_ABS_DIFF = 1e-5
# How many layer applications may be further off than that. The two add up in FP32 in different orders, and a value
# within that noise of halfway between two FP16 numbers then rounds the other way (1 of the 16 measured in FP16). A
# cast the engine lacks puts most of them off.
SAME_PRECISION_MAX_TIE_BREAKS = 2
# The whole model on the tiny config with both in the same precision, the engine's unembedding in FP32: max absolute
# logit difference. Measured: 0.0035 in FP16, from one such tie-break, and none in BF16, where a final norm left
# unrounded moves it by 0.005. Decoding through the cache adds its matmuls up in other pieces: 0.0035 in FP16 and
# 0.013 in BF16.
SAME_PRECISION_MODEL_MAX_ABS_DIFF = {torch.float16: 0.05, torch.bfloat16: 1e-3}
DECODE_SAME_PRECISION_MAX_ABS_DIFF = 0.05

# The GPU run's perplexity measurement on the tiny config against the reference's, FP32: max relative difference.
PERPLEXITY_PARITY_MAX_RELATIVE_DIFF = 1e-4

# The GPU run's layer parity on the tiny config, as relative L2. An engine in FP16 drifts from the FP32 reference by more
# than the first value and less than the second. A layer with a wrong weight is further off than the third.
TINY_FP16_RELATIVE_L2_RANGE = (1e-6, 1e-2)
TINY_WRONG_WEIGHT_MIN_RELATIVE_L2 = 1e-3

# Sampling: max absolute difference between how often a token came up in 20,000 draws and its probability.
SAMPLING_MAX_FREQUENCY_DIFF = 0.01

# Expert-weight decoding against the reference's decoder and hand-computed values, FP32: max relative difference.
DECODER_MAX_RELATIVE_DIFF = 1e-6

# Layer parity on the real checkpoint, in the GPU run: the engine's FP16 layer applications on a T4 against the
# reference's FP32 layers on the CPU. Largest allowed value of each measurement, over every case. The run gates on
# them only once the developer has accepted them, by setting the flag below. Until then it records and reports.
#
# PROPOSED from the first GPU run, about 3 times the largest value it measured (docs/gpu-runs/):
#
# - median position: measured up to 5.7e-4. Plain FP16 rounding, which a mistake in the wiring would dwarf.
# - whole tensor: measured up to 4.7e-3, and up to 5.0e-4 in the cases where every token kept its experts.
# - worst position: measured up to 6.1e-2. FP16 rounding sends a few tokens to a different 8th expert than FP32 does,
#   when the 8th and 9th router scores all but tie. Elsewhere the worst position was 1.3e-3.
REAL_LAYER_PARITY_THRESHOLDS = {
    "median_position_relative_l2": 2e-3,
    "relative_l2": 1.5e-2,
    "worst_position_relative_l2": 0.2,
}
REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED = False

# Scratch memory the GPU run's prefill to the context cap may take on each GPU, beyond the weights and the KV cache,
# in GiB. `Config.prefill_chunk_size` is chosen to keep within it.
SCRATCH_BUDGET_GIB = 2.5

# Perplexity of the fixed passages in the GPU run, the long one's over the predictions from position 8,192 on: the
# largest allowed value of each. The run gates on them only once the developer has accepted them, by setting the flag
# below. Until then it records and reports.
#
# PROPOSED from the first full GPU run, about 2% above what it measured, 4.805 and 13.876 (docs/gpu-runs/).
PERPLEXITY_THRESHOLDS = {"short": 4.9, "long_context": 14.15}
PERPLEXITY_THRESHOLDS_ACCEPTED = False
