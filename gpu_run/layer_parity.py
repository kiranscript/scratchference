"""Layer parity: the engine's layer applications against the reference's physical layers, on the same weights.

The inputs of each layer application are captured from the engine's own run: hidden state, block states, messages and
positions. The reference's physical layer repeats it in FP32 on the CPU, with the weights its own loader reads from the
checkpoint and with its own attention mask and relative distances. No full-size reference model fits in memory, so one
physical layer is loaded at a time.
"""

import time
from collections.abc import Callable
from os import PathLike
from typing import NamedTuple

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
from transformers.conversion_mapping import get_model_conversion_mapping
from transformers.core_model_loading import convert_and_load_state_dict_in_model
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_utils import LoadStateDictConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

from scratchference.config import Config
from scratchference.loading import Model
from scratchference.model import LayerApplication, forward_model, unembed


class Case(NamedTuple):
    """One layer application to check."""

    layer_index: int
    pass_index: int


def measure_layer_parity(
    config: Config,
    model: Model,
    checkpoint: str | PathLike,
    reference_config: Inkling2LoopTextConfig,
    token_ids: Tensor,
    cases: list[Case],
    log: Callable[[str], None] = print,
    engine_ran: Callable[[float], None] = lambda seconds: None,
) -> list[dict]:
    """How far the engine's `cases` are from the reference's, on `token_ids` [1, sequence]. One result per case.

    `checkpoint` is the single file that `model` was loaded from. `engine_ran` is told how many seconds the engine took
    over the tokens, before the reference runs.
    """
    started = time.monotonic()
    applications = capture(config, model, token_ids, cases)
    seconds = time.monotonic() - started
    log(f"the engine ran the passage in {seconds:.0f} s")
    engine_ran(seconds)
    results = {}
    for layer_index in dict.fromkeys(case.layer_index for case in cases):
        started = time.monotonic()
        reference = load_reference_layer(checkpoint, reference_config, layer_index)
        log(f"reference layer {layer_index} loaded in {time.monotonic() - started:.0f} s")
        for case in (case for case in cases if case.layer_index == layer_index):
            application = applications[case]
            started = time.monotonic()
            expected = run_reference_layer(reference, application)
            reference_seconds = round(time.monotonic() - started, 2)
            result = {"layer": case.layer_index, "pass": case.pass_index}
            result |= hidden_state_errors(application.output, expected)
            # Whether the difference would change the next token, were this the last layer.
            top1 = [unembed(config, model, states).argmax(-1).cpu() for states in (application.output, expected)]
            result["top1_agreement"] = (top1[0] == top1[1]).float().mean().item()
            result["reference_seconds"] = reference_seconds
            results[case] = result
            log(
                f"layer {case.layer_index} pass {case.pass_index}: relative L2 {result['relative_l2']:.3g}, "
                f"worst position {result['worst_position_relative_l2']:.3g}, "
                f"top-1 agreement {result['top1_agreement']:.3f}"
            )
        del reference
    return [results[case] for case in cases]


def capture(config: Config, model: Model, token_ids: Tensor, cases: list[Case]) -> dict[Case, LayerApplication]:
    """Run the engine on `token_ids` and keep the `cases`' layer applications, in FP32 on the CPU."""
    kept: dict[Case, LayerApplication] = {}

    def keep(application: LayerApplication) -> None:
        case = Case(application.layer_index, application.pass_index)
        if case in cases:
            states = ("hidden_states", "block_states", "output", "messages")
            copies = {name: getattr(application, name) for name in states}
            copies = {name: None if x is None else x.float().cpu() for name, x in copies.items()}
            kept[case] = application._replace(positions=application.positions.cpu(), **copies)

    with torch.inference_mode():
        forward_model(config, model, token_ids, observe=keep)
    for case in cases:
        if case not in kept:
            raise ValueError(f"the model never applies layer {case.layer_index} on pass {case.pass_index}")
    return kept


def load_reference_layer(
    checkpoint: str | PathLike, reference_config: Inkling2LoopTextConfig, layer_index: int
) -> Inkling2LoopForCausalLM:
    """The reference model with one physical layer's real weights, in FP32 on the CPU. Nothing else is materialized.

    The reference's own loader reads, renames and decodes the tensors.
    """
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(reference_config).eval()
    # The layer's own tensors, and those the checkpoint keeps at model level. The message queries are all in two
    # arrays, which only loop layers use.
    names = {f"model.llm.attn_res.mlp_queries.{layer_index}"}
    if layer_index > 0:
        names.add(f"model.llm.attn_res.attn_queries.{layer_index - 1}")
    if reference_config.loop_layer_index_start <= layer_index < reference_config.loop_layer_index_end:
        names |= {"model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"}
    with safe_open(checkpoint, framework="pt") as file:
        prefix = f"model.llm.layers.{layer_index}."
        names |= {name for name in file.keys() if name.startswith(prefix)}
        state_dict = {name: file.get_tensor(name) for name in sorted(names)}
    load_config = LoadStateDictConfig(
        dtype=torch.float32, weight_mapping=get_model_conversion_mapping(model), device_map={"": "cpu"}
    )
    info, _ = convert_and_load_state_dict_in_model(model, state_dict, load_config)

    layer = model.model.layers[layer_index]
    unread = [name for name, tensor in [*layer.named_parameters(), *layer.named_buffers()] if tensor.is_meta]
    if unread or info.unexpected_keys or info.conversion_errors:
        raise RuntimeError(
            f"the reference didn't load physical layer {layer_index} as expected: missing {unread}, unexpected "
            f"{sorted(info.unexpected_keys)}, conversion errors {info.conversion_errors}"
        )
    return model


def run_reference_layer(reference: Inkling2LoopForCausalLM, application: LayerApplication) -> Tensor:
    """The reference's physical layer on the inputs of one of the engine's layer applications."""
    config = reference.model.config
    layer_index, hidden_states = application.layer_index, application.hidden_states
    positions = application.positions[None]
    is_sliding = config.layer_types[layer_index] == "hybrid_sliding"
    mask_kwargs = dict(
        config=config, inputs_embeds=hidden_states, attention_mask=None, cache=None, position_ids=positions
    )
    create_mask = create_sliding_window_causal_mask if is_sliding else create_causal_mask
    # Only loop layers take messages, and only after the first pass.
    messages = () if application.messages is None else (application.messages,)
    with torch.inference_mode():
        return reference.model.layers[layer_index](
            hidden_states,
            application.block_states,
            *messages,
            attention_mask=create_mask(**mask_kwargs),
            relative_distance=get_relative_distance(hidden_states, None, is_sliding=is_sliding),
            conv_mask=create_recurrent_attention_mask(**mask_kwargs),
            cache=None,
            position_ids=positions,
        )


def hidden_state_errors(actual: Tensor, expected: Tensor) -> dict[str, float]:
    """How far hidden states [batch, sequence, hidden] are from the expected ones."""
    actual, expected = actual.double(), expected.double()
    error = torch.linalg.vector_norm(actual - expected)
    per_position = torch.linalg.vector_norm(actual - expected, dim=-1) / torch.linalg.vector_norm(expected, dim=-1)
    return {
        "relative_l2": (error / torch.linalg.vector_norm(expected)).item(),
        # The typical position: a mistake in the wiring moves it, a few tokens sent to other experts don't.
        "median_position_relative_l2": per_position.median().item(),
        "worst_position_relative_l2": per_position.max().item(),
        "max_abs_difference": (actual - expected).abs().max().item(),
        "reference_rms": expected.square().mean().sqrt().item(),
        "min_cosine": torch.cosine_similarity(actual, expected, dim=-1).min().item(),
    }
