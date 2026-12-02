"""The model seam with weights in the checkpoint's own dtypes, and in the compute precisions the engine runs in."""

import pytest
import torch
from tiny import engine_config, prompt, run_reference
from tolerances import (
    LOW_PRECISION_MODEL_MAX_ABS_DIFF,
    MODEL_PARITY_MAX_ABS_DIFF,
    SAME_PRECISION_MAX_ABS_DIFF,
    SAME_PRECISION_MAX_TIE_BREAKS,
    SAME_PRECISION_MODEL_MAX_ABS_DIFF,
)
from transformers import Inkling2LoopForCausalLM

from scratchference.cache import Cache
from scratchference.layer import forward_layer
from scratchference.loading import Placement, load_layer, load_model
from scratchference.model import NonFiniteLogitsError, forward_model, prefill, unembed


@pytest.fixture(scope="module")
def reference_logits(stored_precision_checkpoint):
    """The reference in FP32 on the tiny checkpoint as stored."""
    model = Inkling2LoopForCausalLM.from_pretrained(stored_precision_checkpoint.parent, dtype=torch.float32).eval()
    with torch.no_grad():
        return model(prompt(), use_cache=False).logits


def test_a_checkpoint_in_its_stored_dtypes_matches_the_reference_in_fp32(stored_precision_checkpoint, reference_logits):
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config)

    logits = forward_model(config, model, prompt())

    assert logits.dtype == torch.float32
    assert (logits - reference_logits).abs().max().item() <= MODEL_PARITY_MAX_ABS_DIFF


# FP16 is what the T4 runs, BF16 the L4 and A100.
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_a_lower_compute_precision_stays_close_to_the_reference(
    stored_precision_checkpoint, reference_logits, compute_dtype
):
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=compute_dtype))

    logits = forward_model(config, model, prompt())

    difference = (logits - reference_logits).abs().max().item()
    assert logits.dtype == torch.float32
    # More than FP32 rounding, so the precision setting did reach the matmuls.
    assert MODEL_PARITY_MAX_ABS_DIFF < difference <= LOW_PRECISION_MODEL_MAX_ABS_DIFF


# Overflow must not pass as plausible output: the softcap would turn an infinite logit into an ordinary one.
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_the_model_fails_if_a_logit_is_not_finite_before_the_softcap(checkpoint, value):
    config = engine_config()
    model = load_model(checkpoint, config)
    model.unembedding = model.unembedding.clone()
    model.unembedding[3] = value

    with pytest.raises(NonFiniteLogitsError):
        forward_model(config, model, prompt())


def test_unembed_fails_when_fp16_projection_overflows_before_the_softcap(stored_precision_checkpoint):
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=torch.float16))
    model.norm = torch.ones_like(model.norm)
    model.unembedding = torch.full_like(model.unembedding, 3000.0)
    states = torch.ones(1, 2, config.hidden_size)

    with pytest.raises(NonFiniteLogitsError):
        unembed(config, model, states)


# The T4 split (story 27) in small. "meta" stands in for the second device: it holds no values, but shows where a
# weight was put.
def test_the_split_puts_each_physical_layer_on_its_device(checkpoint):
    config = engine_config()
    placement = Placement(first_device="cpu", second_device="meta", split=5)

    model = load_model(checkpoint, config, placement)

    assert [layer.device.type for layer in model.layers] == ["cpu"] * 5 + ["meta"] * 3
    for layer in model.layers:
        expected = layer.device.type
        assert {tensor.device.type for tensor in layer.weights.values()} == {expected}
        assert layer.experts.w13.weight.device.type == layer.experts.w2.weight.device.type == expected
        queries = [layer.attn_query, layer.message_queries]
        assert all(query is None or query.device.type == expected for query in queries)
    assert model.embedding.device.type == model.embed_norm.device.type == "cpu"
    assert model.output_query.device.type == model.norm.device.type == model.unembedding.device.type == "meta"


# Story 29: only the large matmuls' weights follow the compute precision. What the checkpoint stores in FP32 stays
# there, and what the reference computes in FP32 is held in FP32.
def test_only_matmul_weights_follow_the_compute_precision(stored_precision_checkpoint):
    config = engine_config()

    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=torch.float16))

    global_layer = model.layers[3]
    for name in ["attn.wq_du.weight", "attn.wo_ud.weight", "attn.k_sconv.weight_proj", "controllers.k.down_weight"]:
        assert global_layer.weights[name].dtype == torch.float16, name
    for name in ["q_input_norm.weight", "mlp.gate.weight", "mlp.gate.bias", "attn_sconv.weight"]:
        assert global_layer.weights[name].dtype == torch.float32, name
    for name in ["attn.k_sconv.static_w", "attn.q_l2_clip.scale", "controllers.k.forget_weight"]:
        assert global_layer.weights[name].dtype == torch.float32, name
    for query in [global_layer.attn_query, global_layer.mlp_query, global_layer.message_queries, model.output_query]:
        assert query.dtype == torch.float32
    assert model.unembedding.dtype == torch.float16
    assert {weight.dtype for weight in global_layer.experts.float_weights([0])} == {torch.float16}


def test_loading_fails_if_the_unembedding_overflows_the_compute_precision(stored_precision_checkpoint, tmp_path):
    from safetensors.torch import load_file, save_file

    tensors = load_file(stored_precision_checkpoint)
    tensors["model.llm.unembed.weight"] = tensors["model.llm.unembed.weight"].clone()
    # Finite in BF16, above FP16's 65504 finite range.
    tensors["model.llm.unembed.weight"][0, 0] = 65536.0
    bad_checkpoint = tmp_path / "model.safetensors"
    save_file(tensors, bad_checkpoint, metadata={"format": "pt"})

    with pytest.raises(ValueError, match="unembedding"):
        load_model(bad_checkpoint, engine_config(), Placement(compute_dtype=torch.float16))


# The cache keeps keys and values in the compute precision, which is what makes a long context fit.
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_cached_keys_and_values_are_in_the_compute_precision(stored_precision_checkpoint, compute_dtype):
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=compute_dtype))
    cache = Cache(config)

    prefill(config, model, prompt(), cache)

    for layer_index, pass_index in [(0, 0), (3, 2)]:
        entry = cache.layer_application(layer_index, pass_index)
        new = torch.zeros(1, 2, 0, config.head_dim, dtype=compute_dtype)
        assert {x.dtype for x in entry.extend_keys_values(new, new)} == {compute_dtype}


@pytest.fixture(scope="module", params=[torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def reference_in_low_precision(request, stored_precision_checkpoint):
    """The reference itself running in a lower precision, which shows where it casts."""
    dtype = request.param
    return dtype, Inkling2LoopForCausalLM.from_pretrained(stored_precision_checkpoint.parent, dtype=dtype).eval()


# Story 29: the casts are the reference's. Given the same inputs in the same precision, a physical layer then rounds
# what the reference rounds, and nothing else.
def test_layer_parity_with_the_reference_in_the_same_precision(reference_in_low_precision, stored_precision_checkpoint):
    dtype, reference = reference_in_low_precision
    config = engine_config()
    calls_by_layer = run_reference(reference, list(reference.model.layers))
    differences = {}

    for layer_index, calls in enumerate(calls_by_layer):
        layer = load_layer(stored_precision_checkpoint, config, layer_index, Placement(compute_dtype=dtype))
        for pass_index, (args, kwargs, expected) in enumerate(calls):
            # The reference passes messages as a third argument, from the second pass on.
            hidden_states, block_states, messages = args if len(args) == 3 else (*args, None)

            actual = forward_layer(
                config,
                layer,
                hidden_states.float(),
                block_states.float(),
                kwargs["position_ids"][0],
                pass_index,
                messages,
            )

            differences[layer_index, pass_index] = (actual - expected.float()).abs().max().item()

    off = {case: difference for case, difference in differences.items() if difference > SAME_PRECISION_MAX_ABS_DIFF}
    assert len(off) <= SAME_PRECISION_MAX_TIE_BREAKS, f"(layer, pass) cases away from the reference: {off}"


# The final norm's output is rounded, and the unembedding's projection follows the compute precision.
def test_the_unembedding_rounds_the_final_norms_output_as_the_reference_does(
    reference_in_low_precision, stored_precision_checkpoint
):
    dtype, reference = reference_in_low_precision
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=dtype))
    # In FP32, as the final attention residual leaves them.
    states = torch.randn(1, 5, config.hidden_size, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        normed = reference.model.norm(states).to(dtype)
        expected = reference.logit_softcap(reference.lm_head(normed).float())

    logits = unembed(config, model, states)

    assert (logits - expected).abs().max().item() <= SAME_PRECISION_MAX_ABS_DIFF


# The same, over the whole model, the embedding's norm included.
def test_the_model_matches_the_references_states_in_the_same_precision(
    reference_in_low_precision, stored_precision_checkpoint
):
    dtype, reference = reference_in_low_precision
    config = engine_config()
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=dtype))

    logits = forward_model(config, model, prompt())

    with torch.no_grad():
        expected = reference(prompt(), use_cache=False).logits
    assert (logits - expected).abs().max().item() <= SAME_PRECISION_MODEL_MAX_ABS_DIFF


def test_decoding_in_a_lower_precision_matches_the_references_states(
    reference_in_low_precision, stored_precision_checkpoint
):
    dtype, reference = reference_in_low_precision
    config = engine_config(prefill_chunk_size=5)
    model = load_model(stored_precision_checkpoint, config, Placement(compute_dtype=dtype))
    cache = Cache(config)
    first = prefill(config, model, prompt()[:, :7], cache)

    rest = [forward_model(config, model, token, cache) for token in prompt()[:, 7:].split(1, dim=1)]

    logits = torch.cat([first, *rest], dim=1)
    with torch.no_grad():
        expected = reference(prompt(), use_cache=False).logits[:, 6:]
    assert (logits - expected).abs().max().item() <= SAME_PRECISION_MODEL_MAX_ABS_DIFF
