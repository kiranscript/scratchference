"""The offline checkpoint-mapping check: sentinel values under the original checkpoint names, loaded by the engine and
by the reference's pinned converters.

Layer parity can't catch a mapping mistake in the message queries, as both of its sides get messages the engine made.
"""

import pytest
import torch
from safetensors.torch import load_file, save_file
from tiny import GLOBAL_LAYERS, UNPADDED_VOCAB_SIZE, engine_config
from transformers import Inkling2LoopForCausalLM

from scratchference.loading import load_model

CONFIG = engine_config()
LAYERS = range(CONFIG.num_hidden_layers)
LOOP_LAYERS = range(CONFIG.loop_layer_index_start, CONFIG.loop_layer_index_end)


def sentinels(tensors):
    """The same names, shapes and dtypes, with a different whole number in every element of the file."""
    replaced, start = {}, 1
    for name, tensor in tensors.items():
        replaced[name] = torch.arange(start, start + tensor.numel(), dtype=tensor.dtype).reshape(tensor.shape)
        start += tensor.numel()
    # FP32 holds every whole number only up to here.
    assert start < 2**24
    return replaced


@pytest.fixture(scope="module")
def loaded(reference, checkpoint, tmp_path_factory):
    """One sentinel checkpoint, loaded by the reference and by the engine."""
    directory = tmp_path_factory.mktemp("sentinels")
    save_file(sentinels(load_file(checkpoint)), directory / "model.safetensors", metadata={"format": "pt"})
    reference.config.save_pretrained(directory)
    expected, info = Inkling2LoopForCausalLM.from_pretrained(directory, output_loading_info=True)
    # Otherwise a weight the reference didn't find would be compared with a random one.
    assert not any(info.values()), info
    return expected, load_model(directory / "model.safetensors", CONFIG)


def test_embedding_and_final_norm(loaded):
    reference, model = loaded

    assert torch.equal(model.embedding, reference.model.embed_tokens.weight)
    assert torch.equal(model.embed_norm, reference.model.embed_tokens.embed_norm.weight)
    assert torch.equal(model.norm, reference.model.norm.weight)


# The checkpoint's unembedding has more rows than the real vocabulary.
def test_unembedding_is_sliced_to_the_real_vocabulary(loaded):
    reference, model = loaded

    assert model.unembedding.shape[0] == UNPADDED_VOCAB_SIZE
    assert torch.equal(model.unembedding, reference.lm_head.weight)


# The checkpoint's `attn_queries.{i}` belongs to physical layer i + 1, and holds three queries for a global layer.
@pytest.mark.parametrize("layer_index", LAYERS[1:])
def test_attention_input_queries(loaded, layer_index):
    reference, model = loaded

    actual = model.layers[layer_index].attn_query

    assert actual.dim() == (2 if layer_index in GLOBAL_LAYERS else 1)
    assert torch.equal(actual, reference.model.layers[layer_index].attention_input.query)


def test_first_layer_has_no_attention_input_query(loaded):
    reference, model = loaded

    assert reference.model.layers[0].attention_input is None
    assert model.layers[0].attn_query is None


def test_mlp_and_output_queries(loaded):
    reference, model = loaded

    for layer, expected in zip(model.layers, reference.model.layers, strict=True):
        assert torch.equal(layer.mlp_query, expected.mlp_input.query)
    assert torch.equal(model.output_query, reference.model.final_input.query)


# Two checkpoint arrays make each loop layer's four queries.
def test_message_queries(loaded):
    reference, model = loaded

    actual = torch.stack([model.layers[index].message_queries for index in LOOP_LAYERS])

    assert torch.equal(actual, reference.model.message_input.query)
    assert all(model.layers[index].message_queries is None for index in LAYERS if index not in LOOP_LAYERS)


@pytest.mark.parametrize("layer_index", LAYERS)
def test_expert_weights_are_deinterleaved(loaded, layer_index):
    reference, model = loaded
    expected = reference.model.layers[layer_index].mlp.experts
    experts = list(range(expected.down_proj.shape[0]))

    gate, up, down = model.layers[layer_index].experts.float_weights(experts)

    # The reference holds all gate rows, then all up rows.
    assert torch.equal(torch.cat([gate, up], dim=1), expected.gate_up_proj)
    assert torch.equal(down, expected.down_proj)
