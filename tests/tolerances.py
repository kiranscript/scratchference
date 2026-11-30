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
