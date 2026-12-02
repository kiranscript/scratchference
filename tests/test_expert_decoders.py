"""The decoder seam, on real slices of the checkpoint.

Each fixture holds checkpoint experts 3 and 7 (here experts 0 and 1), w13 rows 10-13 and w2 rows 10-11. So w13 rows
alternate gate, up, gate, up, and row 0 of the engine's gate and up weights is fixture w13 row 0 and row 1.
"""

import pytest
import torch
from expert_fixtures import DIRECTORY
from safetensors.torch import load_file
from tolerances import DECODER_MAX_RELATIVE_DIFF
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave

from scratchference.experts import Experts

NVFP4 = ("nvfp4_layer0.safetensors", 0)
MXFP8 = ("mxfp8_layer20.safetensors", 20)


def layer_tensors(filename, layer_index):
    """A fixture's tensors as the loader hands them over: without the layer's prefix."""
    prefix = f"model.llm.layers.{layer_index}."
    return {name.removeprefix(prefix): tensor for name, tensor in load_file(DIRECTORY / filename).items()}


def reference_weight(tensors, name):
    """The reference's decoder on one of `w13_weight` and `w2_weight`, with an FP32 target instead of its BF16
    default."""
    names = [f"mlp.experts.{name}{suffix}" for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")]
    sources = {source: tensors[source] for source in names if source in tensors}
    # The decoder takes its target dtype from this model parameter.
    fp32_target = torch.nn.Linear(1, 1, dtype=torch.float32)
    converted = Inkling2LoopDequantizeExperts().convert(
        sources, names, [name], model=fp32_target, full_layer_name="weight"
    )
    return converted[name]


def reference_weights(tensors):
    """Gate, up and down as the reference's loader makes them: decoded, then gate and up rows de-interleaved."""
    w13 = {"w13": reference_weight(tensors, "w13_weight")}
    gate_up = Interleave(dim=1).convert(w13, ["w13"], ["gate_up"])["gate_up"]
    return *gate_up.chunk(2, dim=1), reference_weight(tensors, "w2_weight")


def assert_matches(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=DECODER_MAX_RELATIVE_DIFF, atol=0)


# Worked by hand from the fixture's bytes. A value is E2M1 x FP8 block scale x amax / outer_scale_denominator.
# A byte holds two E2M1 codes, the even column in the low nibble: 0x98 is codes 8 (-0.0) then 9 (-0.5). The scale
# byte 0x6e is FP8 E4M3 with exponent 13 and mantissa 6: 2^(13 - 7) x (1 + 6/8) = 112.
EXPERT_3_W13 = 0.1644812822341919 / 2688
EXPERT_7_W13 = 0.1875051110982895 / 2688
EXPERT_3_W2 = 0.3085438907146454 / 2688
EXPERT_7_W2 = 0.20269085466861725 / 2688
# (weight, expert, first column, scale x factor, E2M1 values), all from row 0 of that weight.
NVFP4_BY_HAND = [
    ("gate", 0, 0, 112 * EXPERT_3_W13, [-0.0, -0.5, -1.0, 0.5]),  # bytes 98 1a, scale 6e
    ("gate", 0, 16, 96 * EXPERT_3_W13, [2.0, -3.0]),  # byte d4 in the second block, scale 6c
    ("up", 0, 0, 120 * EXPERT_3_W13, [-2.0, 0.5, -1.5, 4.0]),  # bytes 1c 6b, scale 6f
    ("gate", 1, 0, 96 * EXPERT_7_W13, [-3.0, 1.5, -2.0, -0.5]),  # bytes 3d 9c, scale 6c
    ("up", 1, 0, 104 * EXPERT_7_W13, [-0.0, 2.0, -1.5, 1.5]),  # bytes 48 3b, scale 6d
    ("down", 0, 0, 80 * EXPERT_3_W2, [1.0, -6.0, -0.5, -4.0]),  # bytes f2 e9, scale 6a
    ("down", 1, 0, 104 * EXPERT_7_W2, [3.0, 6.0, 4.0, 1.5]),  # bytes 75 36, scale 6d
]

# A value is FP8 E4M3 x 2^(scale - 127), with one scale byte per 32 columns of a row: 0x72 is 2^-13, 0x73 is 2^-12.
# The weight byte 0xd3 is negative with exponent 10 and mantissa 3: -(2^(10 - 7) x (1 + 3/8)) = -11.
MXFP8_BY_HAND = [
    ("gate", 0, 0, 2**-13, [96, 80, 6, -11]),  # bytes 6c 6a 4c d3, scale 72
    ("up", 0, 0, 2**-12, [104, -22, -144, 80]),  # bytes 6d db f1 6a, scale 73
    ("gate", 1, 0, 2**-13, [-72, -32, 80, -144]),  # bytes e9 e0 6a f1, scale 72
    ("gate", 1, 32, 2**-12, [-44, -96]),  # bytes e3 ec in the second block, scale 73
    ("up", 1, 0, 2**-13, [56, 88, 208, 20]),  # bytes 66 6b 75 5a, scale 72
    ("down", 0, 0, 2**-13, [-176, 36, -2.5, 240]),  # bytes f3 61 c2 77, scale 72
    ("down", 1, 0, 2**-12, [60, -6.5, -80, 64]),  # bytes 67 cd ea 68, scale 73
]


@pytest.mark.parametrize("fixture, by_hand", [(NVFP4, NVFP4_BY_HAND), (MXFP8, MXFP8_BY_HAND)], ids=["nvfp4", "mxfp8"])
def test_decoded_weights_match_hand_computed_values(fixture, by_hand):
    gate, up, down = Experts.take(layer_tensors(*fixture)).float_weights([0, 1])
    decoded = {"gate": gate, "up": up, "down": down}

    for weight, expert, column, factor, values in by_hand:
        actual = decoded[weight][expert, 0, column : column + len(values)]
        assert_matches(actual, torch.tensor([value * factor for value in values]))


# One expert at a time, as the model asks for them, and both in the reverse of their stored order.
@pytest.mark.parametrize("experts", [[0], [1], [1, 0]])
@pytest.mark.parametrize("fixture", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
def test_decoded_weights_match_the_reference_decoder(fixture, experts):
    tensors = layer_tensors(*fixture)
    expected = reference_weights(tensors)

    actual = Experts.take(dict(tensors)).float_weights(experts)

    for actual_weight, expected_weight in zip(actual, expected, strict=True):
        assert_matches(actual_weight, expected_weight[experts])


# The T4 computes the expert matmuls in FP16. Decoding itself stays in FP32, and only its result is rounded.
@pytest.mark.parametrize("fixture", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
def test_decoded_weights_come_in_the_compute_precision(fixture):
    tensors = layer_tensors(*fixture)
    expected = reference_weights(tensors)

    actual = Experts.take(dict(tensors), torch.float16).float_weights([0, 1])

    for actual_weight, expected_weight in zip(actual, expected, strict=True):
        assert torch.equal(actual_weight, expected_weight.half())


@pytest.mark.parametrize("fixture", [NVFP4, MXFP8], ids=["nvfp4", "mxfp8"])
def test_tensor_indexed_weights_match_list_indexed_weights(fixture):
    experts = Experts.take(layer_tensors(*fixture), torch.float16)
    expected = experts.float_weights([1, 0])
    actual = experts.float_weights(torch.tensor([1, 0]))

    for actual_weight, expected_weight in zip(actual, expected, strict=True):
        assert torch.equal(actual_weight, expected_weight)
