"""CUDA-graph capture and replay for batch-1 decode, per device segment and global length bucket."""

from dataclasses import dataclass, field

import torch
from torch import Tensor

from scratchference.cache import Cache, LayerApplicationCache
from scratchference.config import Config
from scratchference.layer import attention_residual, block_states_after, forward_layer, loop_messages, rms_norm
from scratchference.loading import Model, PhysicalLayer
from scratchference.model import States, unembed
from scratchference.precision import rounded


def bucket_length(needed: int, max_context_length: int) -> int:
    """Smallest power-of-two global attention bucket (>= 64) covering `needed`, capped at `max_context_length`."""
    return min(max(64, 1 << (max(needed, 1) - 1).bit_length()), max_context_length)


@dataclass
class _Segment:
    device: torch.device
    group: tuple[torch.device, int]
    ops: list[tuple]
    reads: set[str] = field(default_factory=set)
    sources: dict[str, int] = field(default_factory=dict)
    live_outs: set[str] = field(default_factory=set)
    in_bufs: dict[str, tuple[Tensor, ...]] = field(default_factory=dict)
    out_bufs: dict[str, tuple[Tensor, ...]] = field(default_factory=dict)


def _copy_tuple(dst: tuple[Tensor, ...], src: tuple[Tensor, ...]) -> None:
    for d, s in zip(dst, src):
        d.copy_(s)


def _layer_group(layer: PhysicalLayer, split_layer: int | None) -> tuple[torch.device, int]:
    return (layer.device, 1 if (split_layer is not None and layer.index >= split_layer) else 0)


def _build_segments(config: Config, model: Model, split_layer: int | None) -> list[_Segment]:
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    raw_ops: list[tuple[tuple[torch.device, int], tuple]] = [((model.embedding.device, 0), ("embed",))]
    for layer in model.layers[:start]:
        raw_ops.append((_layer_group(layer, split_layer), ("layer", layer, 0, False, layer.index == start - 1, False)))
    for p in range(config.loop_num_passes):
        for layer in model.layers[start:end]:
            raw_ops.append((
                _layer_group(layer, split_layer),
                ("layer", layer, p, p > 0 and layer.index == start, False, layer.index == end - 1),
            ))
    for layer in model.layers[end:]:
        raw_ops.append((_layer_group(layer, split_layer), ("layer", layer, 0, False, False, False)))
    raw_ops.append(((model.output_query.device, 1 if split_layer is not None else 0), ("unembed",)))

    segments: list[_Segment] = []
    for group, op in raw_ops:
        if not segments or segments[-1].group != group:
            segments.append(_Segment(device=group[0], group=group, ops=[op]))
        else:
            segments[-1].ops.append(op)

    last_producer: dict[str, int] = {}
    for idx, seg in enumerate(segments):
        defined: set[str] = set()
        for op in seg.ops:
            kind = op[0]
            if kind == "embed":
                defined.add("state")
            elif kind == "layer":
                _, _, p, is_pass_start, is_prelude_end, is_pass_end = op
                need = "after_prelude" if is_pass_start else "state"
                if need not in defined:
                    seg.reads.add(need)
                if p > 0 and f"after_pass_{p - 1}" not in defined:
                    seg.reads.add(f"after_pass_{p - 1}")
                defined.add("state")
                if is_prelude_end:
                    defined.add("after_prelude")
                if is_pass_end and p < config.loop_num_passes - 1:
                    defined.add(f"after_pass_{p}")
            else:
                if "state" not in defined:
                    seg.reads.add("state")
                defined.add("output")
        for key in seg.reads:
            prod = last_producer[key]
            segments[prod].live_outs.add(key)
            seg.sources[key] = prod
        for key in defined:
            last_producer[key] = idx
    segments[-1].live_outs.add("output")
    return segments


def _sconv_taps(layer: PhysicalLayer, name: str, is_global: bool) -> int:
    if name in ("attn", "mlp"):
        return layer.weights[f"{name}_sconv.weight"].shape[2]
    if is_global:
        return layer.weights[f"attn.{name}.static_w"].shape[0]
    return layer.weights[f"attn.{name}.weight"].shape[2]


class CudaGraphDecoder:
    """Captures and replays static-shape batch-1 decode graphs keyed by global attention length bucket."""

    def __init__(
        self,
        config: Config,
        model: Model,
        token_buf: Tensor | None = None,
        split_layer: int | None = None,
    ):
        self.config = config
        self.model = model
        self.token_buf = (
            token_buf
            if token_buf is not None
            else torch.empty((1, 1), dtype=torch.long, device=model.embedding.device)
        )
        self._segments = _build_segments(config, model, split_layer)
        self._apps = [(op[1], op[2]) for seg in self._segments for op in seg.ops if op[0] == "layer"]
        self._streams: dict[torch.device, torch.cuda.Stream] = {}
        self._pools: dict[torch.device, object] = {}
        self._pos_bufs: dict[torch.device, Tensor] = {}
        for dev in {seg.device for seg in self._segments}:
            with torch.cuda.device(dev):
                self._streams[dev] = torch.cuda.Stream(device=dev)
                self._pools[dev] = torch.cuda.graph_pool_handle()
                self._pos_bufs[dev] = torch.empty((1,), dtype=torch.long, device=dev)
        self._buckets: dict[int, list[torch.cuda.CUDAGraph]] = {}
        self._zeroed_global_len = 0

    def step(self, cache: Cache, token_id: int) -> tuple[Tensor, Tensor, Tensor]:
        """Run one batch-1 decode step via captured CUDA graph(s), returning `(logits, finite, greedy_pair)`."""
        pos_val = cache.length
        bucket_len = bucket_length(pos_val + 1, self.config.max_context_length)
        graphs = self._buckets.get(bucket_len)
        if graphs is None:
            graphs = self._capture_bucket(cache, bucket_len, pos_val, token_id)
            self._buckets[bucket_len] = graphs

        self.token_buf.fill_(token_id)
        for dev, buf in self._pos_bufs.items():
            with torch.cuda.device(dev):
                buf.fill_(pos_val)

        for seg, graph in zip(self._segments, graphs):
            self._copy_cross_group_inputs(seg)
            with torch.cuda.device(seg.device):
                graph.replay()

        for entry in cache._layer_applications.values():
            entry.length += 1
        return self._segments[-1].out_bufs["output"]  # type: ignore[return-value]

    def _ensure_cache_buffers(self, cache: Cache, bucket_len: int) -> list[LayerApplicationCache]:
        entries: list[LayerApplicationCache] = []
        kv_heads, head_dim = self.config.num_key_value_heads, self.config.head_dim
        kv_channels = kv_heads * head_dim
        for layer, pass_index in self._apps:
            entry = cache.layer_application(layer.index, pass_index)
            entries.append(entry)
            dev, dtype = layer.device, layer.compute_dtype
            if entry._keys_values is None:
                width = self.config.max_context_length if entry.window is None else entry.window
                entry._keys_values = (
                    torch.zeros(1, kv_heads, width, head_dim, dtype=dtype, device=dev),
                    torch.zeros(1, kv_heads, width, head_dim, dtype=dtype, device=dev),
                )
                entry._ring = entry.window is not None
            elif entry.window is not None:
                entry.to_static_ring()
            elif bucket_len > self._zeroed_global_len:
                start_zero = max(entry.length, self._zeroed_global_len)
                if start_zero < bucket_len:
                    for room in entry._keys_values:
                        room[:, :, start_zero:bucket_len].zero_()
            is_global = layer.index in self.config.global_layers
            for name, channels in (
                ("k_sconv", kv_channels),
                ("v_sconv", kv_channels),
                ("attn", self.config.hidden_size),
                ("mlp", self.config.hidden_size),
            ):
                if name not in entry._convolution_inputs:
                    taps = _sconv_taps(layer, name, is_global)
                    entry._convolution_inputs[name] = torch.zeros(1, taps - 1, channels, dtype=torch.float32, device=dev)
        self._zeroed_global_len = max(self._zeroed_global_len, bucket_len)
        return entries

    def _copy_cross_group_inputs(self, seg: _Segment) -> None:
        for key, prod_idx in seg.sources.items():
            prod = self._segments[prod_idx]
            if prod.group == seg.group:
                continue
            src = prod.out_bufs[key]
            dst = seg.in_bufs.get(key)
            if dst is None:
                seg.in_bufs[key] = tuple(t.to(seg.device).detach().clone() for t in src)
            else:
                _copy_tuple(dst, src)

    def _run_segment(self, seg: _Segment, cache: Cache, pos_buf: Tensor, bucket_len: int) -> None:
        env: dict[str, tuple[Tensor, ...]] = {}
        for key, prod_idx in seg.sources.items():
            prod = self._segments[prod_idx]
            env[key] = seg.in_bufs[key] if prod.group != seg.group else prod.out_bufs[key]

        eps = self.config.rms_norm_eps
        model, config = self.model, self.config
        for op in seg.ops:
            kind = op[0]
            if kind == "embed":
                embedded = rms_norm(model.embedding[self.token_buf].float(), eps) * model.embed_norm
                embedded = rounded(embedded, model.layers[0].compute_dtype)
                env["state"] = (embedded, embedded.unsqueeze(-2)[..., :0, :])
            elif kind == "layer":
                _, layer, p, is_pass_start, is_prelude_end, is_pass_end = op
                state = env["after_prelude"] if is_pass_start else env["state"]
                prev = env[f"after_pass_{p - 1}"] if p > 0 else None
                messages = None if prev is None else loop_messages(config, layer, prev[1], prev[0])
                output = forward_layer(
                    config,
                    layer,
                    state[0],
                    state[1],
                    pos_buf,
                    p,
                    messages,
                    cache,
                    check_positions=False,
                    bucket_len=bucket_len,
                )
                state = (output, block_states_after(config, layer.index, state[1], state[0]))
                env["state"] = state
                if is_prelude_end:
                    env["after_prelude"] = state
                if is_pass_end and p < config.loop_num_passes - 1:
                    env[f"after_pass_{p}"] = state
            else:
                state = env["state"]
                hidden = attention_residual(model.output_query, state[1], state[0])
                logits, finite = unembed(config, model, hidden, return_finite=True)
                greedy_pair = torch.stack([logits[0, -1].argmax(), finite.to(torch.long)])
                env["output"] = (logits, finite, greedy_pair)

        for key in seg.live_outs:
            val = env[key]
            if key not in seg.out_bufs:
                seg.out_bufs[key] = tuple(t.detach().clone() for t in val)
            else:
                _copy_tuple(seg.out_bufs[key], val)

    def _capture_bucket(
        self, cache: Cache, bucket_len: int, pos_val: int, token_id: int
    ) -> list[torch.cuda.CUDAGraph]:
        entries = self._ensure_cache_buffers(cache, bucket_len)

        # Snapshot mutable cache state before running a single warmup pass to initialize Triton/cuBLAS/pools.
        saved_convs = [(buf, buf.clone()) for entry in entries for buf in entry._convolution_inputs.values()]
        saved_kv = []
        for entry in entries:
            slot = pos_val % entry.window if entry.window is not None else pos_val
            k_room, v_room = entry._keys_values  # type: ignore[misc]
            saved_kv.append((k_room, v_room, slot, k_room[:, :, slot : slot + 1].clone(), v_room[:, :, slot : slot + 1].clone()))

        self.token_buf.fill_(token_id)
        for dev, buf in self._pos_bufs.items():
            with torch.cuda.device(dev):
                buf.fill_(pos_val)

        for seg in self._segments:
            stream = self._streams[seg.device]
            with torch.cuda.device(seg.device):
                stream.wait_stream(torch.cuda.current_stream(seg.device))
                for prod_idx in seg.sources.values():
                    prod_dev = self._segments[prod_idx].device
                    if prod_dev != seg.device:
                        stream.wait_stream(self._streams[prod_dev])
                with torch.cuda.stream(stream):
                    self._copy_cross_group_inputs(seg)
                    self._run_segment(seg, cache, self._pos_bufs[seg.device], bucket_len)
        for dev, stream in self._streams.items():
            with torch.cuda.device(dev):
                stream.synchronize()

        for buf, orig in saved_convs:
            buf.copy_(orig)
        for k_room, v_room, slot, k_orig, v_orig in saved_kv:
            k_room[:, :, slot : slot + 1].copy_(k_orig)
            v_room[:, :, slot : slot + 1].copy_(v_orig)

        graphs: list[torch.cuda.CUDAGraph] = []
        for seg in self._segments:
            self._copy_cross_group_inputs(seg)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.device(seg.device),
                torch.cuda.graph(graph, pool=self._pools[seg.device], stream=self._streams[seg.device]),
            ):
                self._run_segment(seg, cache, self._pos_bufs[seg.device], bucket_len)
            graphs.append(graph)
        return graphs
