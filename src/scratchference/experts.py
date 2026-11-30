"""Expert weights: the only place that knows how they are stored and how gate and up rows are laid out."""

from torch import Tensor


class PlainExperts:
    """The expert weights of one physical layer, stored as plain floats.

    `w13` is [experts, 2 * intermediate, hidden], with gate and up rows alternating as in the checkpoint.
    `w2` is [experts, hidden, intermediate].
    """

    def __init__(self, w13: Tensor, w2: Tensor):
        self.w13 = w13
        self.w2 = w2

    @classmethod
    def take(cls, weights: dict[str, Tensor]) -> "PlainExperts":
        """Remove the expert tensors from a layer's checkpoint tensors and wrap them."""
        if "mlp.experts.w13_weight_scale" in weights:
            raise NotImplementedError("quantized expert weights are not supported")
        return cls(weights.pop("mlp.experts.w13_weight"), weights.pop("mlp.experts.w2_weight"))

    def float_weights(self, experts: list[int]) -> tuple[Tensor, Tensor, Tensor]:
        """Gate and up [chosen, intermediate, hidden] and down [chosen, hidden, intermediate] weights."""
        w13 = self.w13[experts]
        return w13[:, 0::2], w13[:, 1::2], self.w2[experts]
