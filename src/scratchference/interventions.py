"""Surgical interventions inside the loop for ablation and routing studies."""

from dataclasses import dataclass
from typing import Literal, Protocol

from torch import Tensor

from scratchference.config import Config

MESSAGE_GATE_CHANNELS = frozenset({"attn", "k", "v", "mlp"})
KVShareScope = Literal["all", "local", "global"]
LoopBlockResidual = Literal["none", "drop_prelude", "latest_only"]


def _validate_pass_map(name: str, pairs: tuple[tuple[int, int], ...]) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for target_pass, source_pass in pairs:
        if source_pass < 0 or source_pass >= target_pass:
            raise ValueError(
                f"{name} entry ({target_pass}, {source_pass}) must satisfy 0 <= source_pass < target_pass"
            )
        if target_pass in mapping:
            raise ValueError(f"{name} specifies pass {target_pass} more than once")
        mapping[target_pass] = source_pass
    chained = set(mapping.values()) & set(mapping.keys())
    if chained:
        raise ValueError(f"{name} must not chain shared passes: {sorted(chained)}")
    return mapping


@dataclass(frozen=True)
class Interventions:
    """What to alter inside the loop during a forward pass. Default is the unmodified model.

    All interventions scope strictly to loop physical layers (`loop_layer_index_start` up to `loop_layer_index_end`).
    Prelude and coda layers always run unmodified.
    """

    # Cross-pass KV sharing: `(target_pass, source_pass)` pairs (0-indexed). Target pass skips K/V projection and
    # KV-cache allocation and attends over the source pass's keys and values instead.
    kv_share_source: tuple[tuple[int, int], ...] = ()
    kv_share_scope: KVShareScope = "all"

    # Message-gate channels to bypass on passes after the first: subset of `("attn", "k", "v", "mlp")`.
    # A bypassed channel returns its input unchanged (`forget = 0, gain = 0`).
    bypass_message_gates: frozenset[str] = frozenset()

    # Block attention-residual read mask inside the loop. Saved block states passed to messages and the coda stay full.
    # - "none": unmodified
    # - "drop_prelude": hide prelude block states from loop attention residuals
    # - "latest_only": keep only the most recent saved block state (cuts cross-block reads while keeping block anchors)
    loop_block_residual: LoopBlockResidual = "none"

    # Per-pass MoE top-k inside the loop, length `config.loop_num_passes`. None uses `config.num_experts_per_tok`.
    loop_top_k: tuple[int, ...] | None = None

    # Cross-pass MoE routing reuse: `(target_pass, source_pass)` pairs. Target pass reuses source pass's chosen expert
    # indices while re-scoring their router weights with the current pass's router probabilities.
    route_reuse_source: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        _validate_pass_map("kv_share_source", self.kv_share_source)
        if self.kv_share_scope not in ("all", "local", "global"):
            raise ValueError(f"kv_share_scope must be 'all', 'local' or 'global', not {self.kv_share_scope!r}")
        unknown = self.bypass_message_gates - MESSAGE_GATE_CHANNELS
        if unknown:
            raise ValueError(f"unknown message-gate channels: {sorted(unknown)}")
        if self.loop_block_residual not in ("none", "drop_prelude", "latest_only"):
            raise ValueError(
                f"loop_block_residual must be 'none', 'drop_prelude' or 'latest_only', not {self.loop_block_residual!r}"
            )
        route_map = _validate_pass_map("route_reuse_source", self.route_reuse_source)
        if self.loop_top_k is not None:
            if any(k < 1 for k in self.loop_top_k):
                raise ValueError(f"loop_top_k values must be at least 1, not {self.loop_top_k}")
            for target_pass, source_pass in route_map.items():
                if target_pass < len(self.loop_top_k) and self.loop_top_k[target_pass] != self.loop_top_k[source_pass]:
                    raise ValueError(
                        f"route_reuse_source ({target_pass} <- {source_pass}) conflicts with differing loop_top_k "
                        f"({self.loop_top_k[target_pass]} != {self.loop_top_k[source_pass]})"
                    )

    def validate_for(self, config: Config) -> None:
        """Check pass indices and tuple lengths against `config`."""
        for name, pairs in (("kv_share_source", self.kv_share_source), ("route_reuse_source", self.route_reuse_source)):
            for target_pass, _ in pairs:
                if target_pass >= config.loop_num_passes:
                    raise ValueError(f"{name} target pass {target_pass} is outside {config.loop_num_passes} passes")
        if self.loop_top_k is not None and len(self.loop_top_k) != config.loop_num_passes:
            raise ValueError(
                f"loop_top_k must have {config.loop_num_passes} entries (one per pass), not {len(self.loop_top_k)}"
            )

    @staticmethod
    def in_loop(config: Config, layer_index: int) -> bool:
        return config.loop_layer_index_start <= layer_index < config.loop_layer_index_end

    def kv_applies(self, config: Config, layer_index: int) -> bool:
        if not self.in_loop(config, layer_index):
            return False
        if self.kv_share_scope == "all":
            return True
        is_global = layer_index in config.global_layers
        return is_global if self.kv_share_scope == "global" else not is_global

    def kv_source_for(self, config: Config, layer_index: int, pass_index: int) -> int | None:
        if not self.kv_applies(config, layer_index):
            return None
        for target_pass, source_pass in self.kv_share_source:
            if target_pass == pass_index:
                return source_pass
        return None

    def kv_needed_by_later_pass(self, config: Config, layer_index: int, pass_index: int) -> bool:
        return self.kv_applies(config, layer_index) and any(src == pass_index for _, src in self.kv_share_source)

    def route_source_for(self, config: Config, layer_index: int, pass_index: int) -> int | None:
        if not self.in_loop(config, layer_index):
            return None
        for target_pass, source_pass in self.route_reuse_source:
            if target_pass == pass_index:
                return source_pass
        return None

    def route_needed_by_later_pass(self, config: Config, layer_index: int, pass_index: int) -> bool:
        return self.in_loop(config, layer_index) and any(src == pass_index for _, src in self.route_reuse_source)

    def top_k_for(self, config: Config, layer_index: int, pass_index: int) -> int:
        if self.loop_top_k is not None and self.in_loop(config, layer_index):
            return self.loop_top_k[pass_index]
        return config.num_experts_per_tok

    def visible_block_states(self, config: Config, layer_index: int, block_states: Tensor) -> Tensor:
        if self.loop_block_residual == "none" or not self.in_loop(config, layer_index):
            return block_states
        if self.loop_block_residual == "drop_prelude":
            prelude_blocks = config.loop_layer_index_start // config.n_layers_per_attn_res_block
            return block_states[..., prelude_blocks:, :]
        return block_states[..., -1:, :]


class Probe(Protocol):
    """Read-only diagnostic probe for loop layer applications.

    Implementations must not mutate the tensors they receive and should avoid retaining GPU tensors across layers.
    """

    def on_attention_residual(self, layer_index: int, pass_index: int, name: str, weights: Tensor) -> None: ...

    def on_message_gate(
        self,
        layer_index: int,
        pass_index: int,
        channel: str,
        x: Tensor,
        message: Tensor,
        forget: Tensor,
        gain: Tensor,
    ) -> None: ...

    def on_kv(self, layer_index: int, pass_index: int, k: Tensor, v: Tensor) -> None: ...

    def on_moe_routing(
        self, layer_index: int, pass_index: int, chosen: Tensor, weights: Tensor, num_experts: int
    ) -> None: ...
