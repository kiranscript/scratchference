"""The tiny config: random weights, built in the reference and loaded by the engine."""

import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig

from scratchference.config import Config

# Longer than the sliding window, the log-scaling floor and the relative extent.
SEQUENCE_LENGTH = 12

# Smaller than the padded `vocab_size` of 64, as in the real checkpoint.
UNPADDED_VOCAB_SIZE = 56

# Physical layers 3, 5 and 7 are global: both blocks inside the loop have a local and a global layer.
GLOBAL_LAYERS = (3, 5, 7)

# Settings that the engine and the reference name alike.
SHARED: dict[str, Any] = dict(
    num_hidden_layers=8,
    unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
    final_logit_softcapping=2.0,  # small enough that it changes the logits
    eos_token_id=1,
    loop_num_passes=3,
    hidden_size=32,
    head_dim=12,
    d_rel=4,
    # Small enough that clipping and the softcaps change the values.
    qk_l2_clip_threshold=1.0,
    rel_l2_clip_threshold=0.5,
    mlp_gate_softcap=0.5,
    mlp_up_softcap=0.7,
    # Far from the default, so it shows if the attention residuals' fixed epsilon is mixed up with this one.
    rms_norm_eps=1e-3,
    num_experts_per_tok=3,  # fewer than the 6 experts
    route_scale=3.0,
    n_layers_per_attn_res_block=2,
    loop_layer_index_start=2,
    loop_layer_index_end=6,
    sliding_window_size=4,
    log_scaling_n_floor=6,
    log_scaling_alpha=0.7,  # far from the default, so log-scaling changes the values
)
HEADS, KV_HEADS = 4, 2

# A second shape for the whole model, with blocks of three. In the one above, every local layer in the loop opens a
# block. Here layers 4 and 7 are local and add their input, like most of the real loop. Layers 5, 8 and 11 are global.
BLOCKS_OF_THREE: dict[str, Any] = dict(
    num_hidden_layers=12,
    n_layers_per_attn_res_block=3,
    loop_layer_index_start=3,
    loop_layer_index_end=9,
    global_layers=(5, 8, 11),
)


def engine_config(**overrides: Any) -> Config:
    settings = SHARED | {"global_layers": GLOBAL_LAYERS} | overrides
    return Config(num_attention_heads=HEADS, num_key_value_heads=KV_HEADS, **settings)


def reference_model(**overrides: Any) -> Inkling2LoopForCausalLM:
    shared = SHARED | overrides
    global_layers = shared.pop("global_layers", GLOBAL_LAYERS)
    shared = {"moe_intermediate_size": 24} | shared
    config = Inkling2LoopTextConfig(
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        swa_num_attention_heads=HEADS,
        swa_num_key_value_heads=KV_HEADS,
        swa_head_dim=shared["head_dim"],
        layer_types=["hybrid" if i in global_layers else "hybrid_sliding" for i in range(shared["num_hidden_layers"])],
        vocab_size=64,
        rel_extent=6,
        n_routed_experts=6,
        loop_gate_rank=4,
        initializer_range=0.2,
        **shared,
    )
    torch.manual_seed(0)
    model = Inkling2LoopForCausalLM(config).eval()
    _randomize_constant_weights(model)
    return model


def prompt() -> torch.Tensor:
    """Random token ids [1, sequence] from the real vocabulary."""
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, UNPADDED_VOCAB_SIZE, (1, SEQUENCE_LENGTH), generator=generator)


class Chat:
    """A stand-in for the checkpoint's tokenizer, whose token ids the tiny vocabulary doesn't have: every text and
    conversation encodes as the tiny prompt, and a token reads as its number. It notes the conversations it was `asked`
    to encode.
    """

    def __init__(self):
        self.asked = []

    def encode(self, text: str) -> list[int]:
        return prompt()[0].tolist()

    def encode_chat(self, messages: list[dict], reasoning_effort: float | None = None) -> list[int]:
        self.asked.append((messages, reasoning_effort))
        return prompt()[0].tolist()

    def decode(self, token_ids: list[int]) -> str:
        return "".join(f"[{token_id}]" for token_id in token_ids)


def save_checkpoint(model: Inkling2LoopForCausalLM, directory: Path) -> Path:
    """The reference's weights, saved under the original checkpoint's tensor names."""
    model.save_pretrained(directory)
    return directory / "model.safetensors"


def save_quantized_checkpoint(checkpoint: Path, directory: Path, first_mxfp8_layer: int = 6) -> Path:
    """A tiny checkpoint whose experts are packed as in the real one: NVFP4 in the early layers and MXFP8 from
    `first_mxfp8_layer` on, holding random values. Its model must have a multiple of 32 as `moe_intermediate_size`."""
    generator = torch.Generator().manual_seed(2)
    tensors = {}
    for name, tensor in load_file(checkpoint).items():
        if not name.endswith(("mlp.experts.w13_weight", "mlp.experts.w2_weight")):
            tensors[name] = tensor
            continue
        experts, rows, columns = tensor.shape
        if int(name.split("layers.")[1].split(".")[0]) < first_mxfp8_layer:
            packed = torch.randint(0, 256, (experts, rows, columns // 2), dtype=torch.uint8, generator=generator)
            scales = 0.5 + torch.rand(experts, rows, columns // 16, generator=generator)
            tensors[name] = packed
            tensors[f"{name}_scale"] = scales.to(torch.float8_e4m3fn)
            tensors[f"{name}_amax"] = 100 + 200 * torch.rand(experts, generator=generator)
            tensors[f"{name}_outer_scale_denominator"] = torch.tensor([2688.0])
        else:
            tensors[name] = torch.randn(tensor.shape, generator=generator).to(torch.float8_e4m3fn)
            tensors[f"{name}_scale"] = torch.randint(
                123, 126, (experts, rows, columns // 32), dtype=torch.uint8, generator=generator
            )
    save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
    shutil.copy(checkpoint.parent / "config.json", directory)
    return directory / "model.safetensors"


def run_reference(model: torch.nn.Module, modules: list[torch.nn.Module], first_position: int = 0) -> list[list]:
    """Run the whole reference on a prompt and keep every call of each of its `modules`: (args, kwargs, output)."""
    calls: list[list] = [[] for _ in modules]
    hooks = [
        module.register_forward_hook(lambda _, *call, kept=kept: kept.append(call), with_kwargs=True)
        for module, kept in zip(modules, calls)
    ]
    try:
        position_ids = first_position + torch.arange(SEQUENCE_LENGTH)[None]
        with torch.no_grad():
            model(prompt(), position_ids=position_ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return calls


@torch.no_grad()
def _randomize_constant_weights(model: torch.nn.Module) -> None:
    """The reference starts some weights at all zeros or all ones, which would hide a missing or misplaced one."""
    for tensor in [*model.parameters(), *model.buffers()]:
        if torch.all(tensor == 0):
            tensor.normal_(0.0, 0.2)
        elif torch.all(tensor == 1):
            tensor.normal_(1.0, 0.5)


def save_stored_precision_checkpoint(checkpoint: Path, directory: Path) -> Path:
    """A tiny checkpoint in the dtypes of the real one: dense weights in BF16, a few tensors in F32."""
    f32 = ("model.llm.attn_res.", "model.llm.middle_cycle_cross_pass", ".mlp.gate.bias")
    tensors = {
        name: tensor if any(part in name for part in f32) else tensor.bfloat16()
        for name, tensor in load_file(checkpoint).items()
    }
    save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
    shutil.copy(checkpoint.parent / "config.json", directory)
    return directory / "model.safetensors"
