"""Every tolerance and accepted baseline lives here."""

import torch

# Layer parity on the tiny config: max absolute difference, FP32 on CPU.
LAYER_PARITY_MAX_ABS_DIFF = 1e-4

# Messages on the tiny config: max absolute difference, FP32 on CPU.
MESSAGE_PARITY_MAX_ABS_DIFF = 1e-4

# Whole-model logits on the tiny config, run in one go or in pieces through the cache: max absolute difference, FP32
# on CPU.
MODEL_PARITY_MAX_ABS_DIFF = 1e-4

# Whole-model logits on the tiny config with the large matmuls in a lower precision, against the FP32 reference.
# Measured: 0.023 in FP16 and 0.97 in BF16, whose rounding is enough to change which experts a token goes to. The
# reference's own BF16 run differs from its FP32 one by 0.94.
LOW_PRECISION_MODEL_MAX_ABS_DIFF = {torch.float16: 0.1, torch.bfloat16: 1.5}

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
