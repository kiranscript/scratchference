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
# (about 5e-4 in FP16 near 1). The unembedding of the same final states is held to it too.
SAME_PRECISION_MAX_ABS_DIFF = 1e-5
# How many of the 16 layer applications may be further off than that. The engine and the reference add up in FP32 in
# different orders, and a value within that noise of halfway between two of the lower precision's numbers then rounds
# the other way. Measured over 20 sets of random weights: up to 4 in FP16 and 1 in BF16. A cast the engine lacks puts 7
# or more off.
SAME_PRECISION_MAX_TIE_BREAKS = 5
# The whole model on the tiny config, in one go or decoded through the cache, with the engine and the reference in the
# same precision: max absolute logit difference. Measured over 20 sets of random weights: up to 0.065, from such
# tie-breaks. An embedding left unrounded moves the logits by 0.8.
SAME_PRECISION_MODEL_MAX_ABS_DIFF = 0.2

# The Triton decode kernels against plain PyTorch, as absolute and relative tolerance: where both round the result to
# FP16, where they compute in FP32 and add up in different orders, and where the result is stored in FP16.
DECODE_KERNEL_ROUNDED_TOLERANCE = 1e-6
DECODE_KERNEL_FP32_TOLERANCE = 1e-5
DECODE_KERNEL_FP16_TOLERANCE = 1e-3

# `F.rms_norm` on CUDA against the formula written out, relative to the largest value: an FP32 step.
RMS_NORM_CUDA_MAX_RELATIVE_DIFF = 2**-22

# The GPU run's perplexity measurement on the tiny config against the reference's, FP32: max relative difference.
PERPLEXITY_PARITY_MAX_RELATIVE_DIFF = 1e-4

# The GPU run's layer parity on the tiny config, as relative L2. An engine in FP16 drifts from the FP32 reference by
# more than the first value and less than the second. A layer with a wrong weight is further off than the third.
TINY_FP16_RELATIVE_L2_RANGE = (1e-6, 1e-2)
TINY_WRONG_WEIGHT_MIN_RELATIVE_L2 = 1e-3

# Sampling: max absolute difference between how often a token came up in 20,000 draws and its probability.
SAMPLING_MAX_FREQUENCY_DIFF = 0.01

# Expert-weight decoding against the reference's decoder and hand-computed values, FP32: max relative difference.
DECODER_MAX_RELATIVE_DIFF = 1e-6

# Fused Triton MoE kernel (FP16 compute) against `Experts.float_weights` + `linear` + softcap/sigmoid/mix: max
# relative L2 difference. Measured over 10 random trials (including duplicate expert indices) on RTX 3050 in FP16:
# 1.48e-4 (NVFP4 real), 1.01e-4 (MXFP8 real), 2.92e-5 (NVFP4 tiny), 4.41e-8 (MXFP8 tiny). Three times the worst
# measured value.
EXPERT_KERNEL_MAX_REL_L2 = 5e-4

# Layer parity on the real checkpoint, in the GPU run: the engine's FP16 layer applications on a T4 against the
# reference's FP32 layers on the CPU. Largest allowed value of each measurement, over every case. The run gates on
# them only once the developer has accepted them, by setting the flag below. Until then it records and reports.
#
# Accepted by the developer on 2026-12-01. Set from that day's GPU run, about 3 times the largest value it measured
# (docs/gpu-runs/):
#
# - median position: measured up to 7.3e-4. Plain FP16 rounding, which a mistake in the wiring would dwarf.
# - whole tensor: measured up to 7.1e-3, and up to 7.4e-4 in the cases whose worst position stayed within 5e-3.
# - worst position: measured up to 0.13, and up to 4.5e-3 in those cases. An earlier run, on older casts, traced
#   positions this far off to FP16 rounding sending a token to a different 8th expert than FP32 does, when the 8th and
#   9th router scores all but tie. This run didn't repeat that diagnostic.
REAL_LAYER_PARITY_THRESHOLDS = {
    "median_position_relative_l2": 2.5e-3,
    "relative_l2": 2.2e-2,
    "worst_position_relative_l2": 0.4,
}
REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED = True

# Scratch memory the GPU run's prefill to the context cap may take on each GPU, beyond the weights and the KV cache,
# in GiB. `Config.prefill_chunk_size` is chosen to keep within it.
SCRATCH_BUDGET_GIB = 2.5

# Perplexity of the fixed passages in the GPU run, the long one's over the predictions from position 8,192 on: the
# largest allowed value of each. The run gates on them only once the developer has accepted them, by setting the flag
# below. Until then it records and reports.
#
# Accepted by the developer on 2026-12-01. Set from that day's GPU run, about 2% above what it measured, 4.840 and
# 13.879 (docs/gpu-runs/).
PERPLEXITY_THRESHOLDS = {"short": 4.94, "long_context": 14.15}
PERPLEXITY_THRESHOLDS_ACCEPTED = True
