"""The layer seam as the GPU run checks it: layer applications captured from the engine's own run, each repeated by the
reference's physical layer in FP32, loaded by the reference's loader from the same checkpoint.

Here on the tiny config, with the experts packed as in the real checkpoint.
"""

import pytest
import torch
from tiny import engine_config, prompt, reference_model, save_checkpoint, save_quantized_checkpoint
from tolerances import LAYER_PARITY_MAX_ABS_DIFF, TINY_FP16_RELATIVE_L2_RANGE, TINY_WRONG_WEIGHT_MIN_RELATIVE_L2

from gpu_run.layer_parity import Case, measure_layer_parity
from scratchference.loading import Placement, load_model

CONFIG = engine_config()
# Local and global layers, outside the loop and inside it on a first and on a later pass, with both packed formats:
# layers 6 and 7 are MXFP8, the others NVFP4.
CASES = [Case(0, 0), Case(1, 0), Case(2, 0), Case(2, 2), Case(3, 0), Case(3, 1), Case(6, 0), Case(7, 0)]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The reference's config for a tiny checkpoint with packed experts, and the checkpoint."""
    reference = reference_model(moe_intermediate_size=32)
    checkpoint = save_checkpoint(reference, tmp_path_factory.mktemp("plain"))
    return reference.config, save_quantized_checkpoint(checkpoint, tmp_path_factory.mktemp("packed"))


def measure(tiny, placement=Placement(), cases=CASES, change=lambda model: None):
    reference_config, checkpoint = tiny
    model = load_model(checkpoint, CONFIG, placement)
    change(model)
    return measure_layer_parity(CONFIG, model, checkpoint, reference_config, prompt(), cases)


def test_every_case_matches_the_reference_layer_in_fp32(tiny):
    results = measure(tiny)

    assert [(result["layer"], result["pass"]) for result in results] == [(c.layer_index, c.pass_index) for c in CASES]
    for result in results:
        assert result["max_abs_difference"] <= LAYER_PARITY_MAX_ABS_DIFF, result
        assert result["top1_agreement"] == 1.0, result


def test_fp16_shows_up_as_drift(tiny):
    results = measure(tiny, Placement(compute_dtype=torch.float16))

    lowest, highest = TINY_FP16_RELATIVE_L2_RANGE
    for result in results:
        assert lowest < result["relative_l2"] < highest, result
        # The typical position, which a few tokens sent to other experts can't move.
        assert lowest < result["median_position_relative_l2"] <= result["worst_position_relative_l2"], result


# A mistake in one layer's weights shows in that layer's cases only: every reference layer gets the engine's own inputs,
# so nothing carries over.
def test_a_wrong_weight_shows_up_in_its_layer_alone(tiny):
    def swap_two_projections(model):
        weights = model.layers[2].weights
        weights["attn.wk_dv.weight"] = weights["attn.wk_dv.weight"].flip(0)

    results = measure(tiny, change=swap_two_projections)

    for metric in ("relative_l2", "median_position_relative_l2"):
        far = [result for result in results if result[metric] > TINY_WRONG_WEIGHT_MIN_RELATIVE_L2]
        wrong = [(result["layer"], result["pass"]) for result in far]
        assert wrong == [(2, 0), (2, 2)], metric


# The GPU run records the engine's speed on the passage even if the comparison that follows never finishes.
def test_the_engines_time_on_the_passage_is_told_before_the_reference_is_loaded(tiny, tmp_path):
    reference_config, checkpoint = tiny
    model = load_model(checkpoint, CONFIG)
    seconds = []

    with pytest.raises(FileNotFoundError):
        measure_layer_parity(
            CONFIG, model, tmp_path / "gone", reference_config, prompt(), CASES, engine_ran=seconds.append
        )

    assert len(seconds) == 1 and seconds[0] > 0


def test_a_case_the_model_never_runs_is_an_error(tiny):
    with pytest.raises(ValueError, match="layer 0 on pass 1"):
        measure(tiny, cases=[Case(0, 1)])
