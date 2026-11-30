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
REAL_LAYER_PARITY_THRESHOLDS: dict[str, float] | None = None
REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED = False
