from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """The defaults are Inkling 2 Mini. Tests override them with the tiny config. Names follow the reference's."""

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
