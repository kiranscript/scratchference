from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """The defaults are Inkling 2 Mini. Tests override them with the tiny config. Names follow the reference's."""

    num_hidden_layers: int = 24
    # The rows of the unembedding that are tokens. The checkpoint pads it with more.
    unpadded_vocab_size: int = 200058
    final_logit_softcapping: float = 30.0
    # The token a sequence ends with. Generation stops there.
    eos_token_id: int = 200006
    loop_num_passes: int = 3
    hidden_size: int = 2304
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    d_rel: int = 16
    sliding_window_size: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    global_layers: tuple[int, ...] = (5, 11, 17, 23)
    n_layers_per_attn_res_block: int = 6
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    rms_norm_eps: float = 1e-6
    num_experts_per_tok: int = 8
    route_scale: float = 8.0
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    # The engine's own limits, which the reference's config lacks.
    # The batch size: the most sequences run at once. v1 runs one, though the cache keeps a batch dimension.
    max_batch_size: int = 1
    # The most tokens a sequence may have. Global layers set aside cache room for this many.
    max_context_length: int = 32768
    # The most tokens `prefill` runs through the model at once, which bounds its scratch memory. The budget at the
    # context cap is 2.5 GiB per GPU beyond the weights and the cache. A global layer's attention needs the most:
    # about 1.6 GiB for a chunk of 256 in FP32. On two T4s in FP16, prefill to the cap took 1.62 GiB on each.
    prefill_chunk_size: int = 256

    def __post_init__(self):
        block = self.n_layers_per_attn_res_block
        start, end = self.loop_layer_index_start, self.loop_layer_index_end
        # Messages are made from block states picked by position, which assumes the loop spans whole blocks.
        if not 0 < start < end <= self.num_hidden_layers or start % block or end % block:
            raise ValueError(
                f"the loop, layers {start} up to {end}, must come after a prelude, lie within the "
                f"{self.num_hidden_layers} layers and start and end on a block boundary (every {block} layers)"
            )
        if self.loop_num_passes < 1:
            raise ValueError(f"loop_num_passes must be at least 1, not {self.loop_num_passes}")
