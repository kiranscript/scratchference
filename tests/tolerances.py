"""Every tolerance and accepted baseline lives here."""

# Layer parity on the tiny config: max absolute difference, FP32 on CPU.
LAYER_PARITY_MAX_ABS_DIFF = 1e-4

# Messages on the tiny config: max absolute difference, FP32 on CPU.
MESSAGE_PARITY_MAX_ABS_DIFF = 1e-4

# Whole-model logits on the tiny config, run in one go or in pieces through the cache: max absolute difference, FP32
# on CPU.
MODEL_PARITY_MAX_ABS_DIFF = 1e-4

# Expert-weight decoding against the reference's decoder and hand-computed values, FP32: max relative difference.
DECODER_MAX_RELATIVE_DIFF = 1e-6
