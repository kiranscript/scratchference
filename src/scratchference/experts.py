"""Expert weights: the only place that knows how they are stored and how gate and up rows are laid out.

The checkpoint also declares activation quantization. Like the reference, the engine ignores it.
"""

from dataclasses import dataclass, field

import torch
from torch import Tensor

# The 4-bit float E2M1, indexed by its code. The top bit is the sign.
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@dataclass
class PlainWeight:
    """[experts, rows, columns] plain floats."""

    weight: Tensor

    def decode(self, experts: list[int] | Tensor) -> Tensor:
        return self.weight[experts]


@dataclass
class NVFP4Weight:
    """E2M1 codes, one FP8 E4M3 scale per 16 values of a row, and one factor per expert."""

    weight: Tensor  # [experts, rows, columns / 2] bytes: two codes each, the even column in the low nibble
    scale: Tensor  # [experts, rows, columns / 16] FP8 E4M3
    amax: Tensor  # [experts]
    outer_scale_denominator: Tensor  # [1]
    _e2m1: Tensor | None = field(default=None, init=False, repr=False)

    def decode(self, experts: list[int] | Tensor) -> Tensor:
        packed = self.weight[experts]
        codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
        if self._e2m1 is None or self._e2m1.device != packed.device:
            self._e2m1 = torch.tensor(E2M1_VALUES, device=packed.device)
        values = self._e2m1[codes.long()]
        values = values.unflatten(-1, (-1, 16)) * self.scale[experts].float().unsqueeze(-1)
        factor = self.amax[experts].float() / self.outer_scale_denominator.float()
        return values.flatten(-2) * factor[:, None, None]


@dataclass
class MXFP8Weight:
    """FP8 E4M3 values with one power-of-two scale, 2^(scale - 127), per block of 1 row x 32 columns.

    The checkpoint's quantization config says the blocks are 32 x 32, but a scale is stored for every row.
    """

    weight: Tensor  # [experts, rows, columns] FP8 E4M3
    scale: Tensor  # [experts, rows, columns / 32] bytes

    def decode(self, experts: list[int] | Tensor) -> Tensor:
        values = self.weight[experts].float().unflatten(-1, (-1, 32))
        # To float before subtracting, as the stored bytes are unsigned.
        scale = torch.exp2(self.scale[experts].float() - 127)
        return (values * scale.unsqueeze(-1)).flatten(-2)


Weight = PlainWeight | NVFP4Weight | MXFP8Weight


@dataclass
class Experts:
    """The expert weights of one physical layer, kept as stored and decoded only for the experts asked for.

    `w13` is [experts, 2 * intermediate, hidden], with gate and up rows alternating as in the checkpoint.
    `w2` is [experts, hidden, intermediate].
    """

    w13: Weight
    w2: Weight
    # The precision the decoded weights come in. Decoding itself is in FP32 for the quantized formats.
    dtype: torch.dtype = torch.float32

    @classmethod
    def take(cls, weights: dict[str, Tensor], dtype: torch.dtype = torch.float32) -> "Experts":
        """Remove the expert tensors from a layer's checkpoint tensors and wrap them."""
        w13 = _take_weight(weights, "mlp.experts.w13_weight")
        return cls(w13, _take_weight(weights, "mlp.experts.w2_weight"), dtype)

    def float_weights(self, experts: list[int] | Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Gate and up [chosen, intermediate, hidden] and down [chosen, hidden, intermediate] weights."""
        if not isinstance(experts, Tensor) and self.w13.weight.device.type == "cuda":
            experts = torch.tensor(experts, dtype=torch.long, device=self.w13.weight.device)
        w13 = self.w13.decode(experts).to(self.dtype)
        return w13[:, 0::2], w13[:, 1::2], self.w2.decode(experts).to(self.dtype)


def _take_weight(weights: dict[str, Tensor], name: str) -> Weight:
    """The format shows in which tensors come with the weight, as in the reference's loader."""
    weight, scale = weights.pop(name), weights.pop(f"{name}_scale", None)
    if scale is None:
        return PlainWeight(weight)
    if f"{name}_amax" not in weights:
        return MXFP8Weight(weight, scale)
    return NVFP4Weight(weight, scale, weights.pop(f"{name}_amax"), weights.pop(f"{name}_outer_scale_denominator"))
