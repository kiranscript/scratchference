"""CUDA-graph capture and replay for batch-1 decode, per device segment and global length bucket."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from time import perf_counter
import weakref

import torch
from torch import Tensor

from scratchference import decode_kernels
from scratchference.cache import Cache, _write_ring
from scratchference.config import Config
from scratchference.layer import attention_residual, block_states_after, forward_layer, loop_messages, softcap
from scratchference.loading import Model, PhysicalLayer
from scratchference.model import States, embed, unembed
from scratchference.precision import linear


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


def _build_segments(config: Config, model: Model, split_layer: int | None, split_unembed: bool = False) -> list[_Segment]:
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
    out_group = (model.output_query.device, 1 if split_layer is not None else 0)
    if split_unembed:
        raw_ops.append((out_group, ("unembed_norm",)))
        raw_ops.append(((model.embedding.device, 2), ("unembed_shard0",)))
        raw_ops.append(((model.output_query.device, 3), ("unembed_shard1",)))
        raw_ops.append(((model.output_query.device, 4), ("unembed_merge",)))
    else:
        raw_ops.append((out_group, ("unembed",)))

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
                if start == 0:
                    defined.add("after_prelude")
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
            elif kind == "unembed_norm":
                if "state" not in defined:
                    seg.reads.add("state")
                defined.add("normed")
            elif kind == "unembed_shard0":
                seg.reads.add("normed")
                defined.add("shard0")
            elif kind == "unembed_shard1":
                seg.reads.add("normed")
                defined.add("shard1")
            elif kind == "unembed_merge":
                seg.reads.update(("shard0", "shard1"))
                defined.add("output")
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
        split_unembed: bool | None = None,
    ):
        self.config = config
        self.model = model
        self.token_buf = (
            token_buf
            if token_buf is not None
            else torch.empty((1, 1), dtype=torch.long, device=model.embedding.device)
        )
        if split_unembed is None:
            split_unembed = model.embedding.device != model.output_query.device and model.unembedding.shape[0] >= 2
        self._split_unembed = split_unembed
        if split_unembed:
            half = model.unembedding.shape[0] // 2
            self._unembed_half = half
            self._unembed_shard0 = model.unembedding[:half].to(model.embedding.device).detach()
            self._unembed_shard1 = model.unembedding[half:]
            self._unembed_sig = (model.unembedding.data_ptr(), model.unembedding._version)
        self._segments = _build_segments(config, model, split_layer, split_unembed=split_unembed)
        self._apps = [(op[1], op[2]) for seg in self._segments for op in seg.ops if op[0] == "layer"]
        self._streams: dict[torch.device, torch.cuda.Stream] = {}
        self._pools: dict[torch.device, object] = {}
        self._pos_bufs: dict[torch.device, Tensor] = {}
        self._cross_events: dict[tuple[torch.device, torch.device], torch.cuda.Event] = {}
        for dev in {seg.device for seg in self._segments}:
            with torch.cuda.device(dev):
                self._streams[dev] = torch.cuda.Stream(device=dev)
                self._pools[dev] = torch.cuda.graph_pool_handle()
                self._pos_bufs[dev] = torch.empty((1,), dtype=torch.long, device=dev)
        self._buckets: dict[int, list[torch.cuda.CUDAGraph]] = {}
        self._zeroed_global_len = 0
        self._loaded_cache_ref: weakref.ref[Cache] | None = None
        self._loaded_length = -1
        self.capture_seconds = 0.0
        self._static_cache = self._init_static_cache()

    def _init_static_cache(self) -> Cache:
        static = Cache(self.config)
        kv_heads, head_dim = self.config.num_key_value_heads, self.config.head_dim
        kv_channels = kv_heads * head_dim
        for layer, pass_index in self._apps:
            entry = static.layer_application(layer.index, pass_index)
            dev, dtype = layer.device, layer.compute_dtype
            width = self.config.max_context_length if entry.window is None else entry.window
            entry._keys_values = (
                torch.zeros(1, kv_heads, width, head_dim, dtype=dtype, device=dev),
                torch.zeros(1, kv_heads, width, head_dim, dtype=dtype, device=dev),
            )
            entry._ring = entry.window is not None
            is_global = layer.index in self.config.global_layers
            for name, channels in (
                ("k_sconv", kv_channels),
                ("v_sconv", kv_channels),
                ("attn", self.config.hidden_size),
                ("mlp", self.config.hidden_size),
            ):
                taps = _sconv_taps(layer, name, is_global)
                entry._convolution_inputs[name] = torch.zeros(1, taps - 1, channels, dtype=torch.float32, device=dev)
        return static

    def _zero_global_tail(self, start: int, end: int) -> None:
        if start >= end:
            return
        for layer, pass_index in self._apps:
            entry = self._static_cache.layer_application(layer.index, pass_index)
            if entry.window is None and entry._keys_values is not None:
                for room in entry._keys_values:
                    room[:, :, start:end].zero_()

    def _flush_cache(self, cache: Cache) -> None:
        if self._loaded_cache_ref is None or self._loaded_cache_ref() is not cache:
            cache._flush_graph = None  # type: ignore[attr-defined]
            return
        kv_heads, head_dim = self.config.num_key_value_heads, self.config.head_dim
        for layer, pass_index in self._apps:
            src = self._static_cache.layer_application(layer.index, pass_index)
            dst = cache.layer_application(layer.index, pass_index)
            dst.length = src.length
            assert src._keys_values is not None
            if dst.window is None:
                if dst._keys_values is None or dst._keys_values[0].shape[2] < src.length:
                    cap = max(dst.capacity, src.length)
                    dst._keys_values = tuple(
                        s.new_empty(1, kv_heads, cap, head_dim) for s in src._keys_values
                    )
                if src.length > 0:
                    for d_room, s_room in zip(dst._keys_values, src._keys_values):
                        d_room[:, :, : src.length].copy_(s_room[:, :, : src.length])
            else:
                if dst._keys_values is None:
                    dst._keys_values = tuple(
                        s.new_zeros(1, kv_heads, dst.window, head_dim) for s in src._keys_values
                    )
                    dst._ring = True
                else:
                    dst.to_static_ring()
                _copy_tuple(dst._keys_values, src._keys_values)
            for name, s_buf in src._convolution_inputs.items():
                d_buf = dst._convolution_inputs.get(name)
                if d_buf is None:
                    dst._convolution_inputs[name] = s_buf.clone()
                else:
                    d_buf.copy_(s_buf)
        cache._flush_graph = None  # type: ignore[attr-defined]
        self._loaded_cache_ref = None
        self._loaded_length = -1

    def _bind_cache(self, cache: Cache, bucket_len: int) -> None:
        active = None if self._loaded_cache_ref is None else self._loaded_cache_ref()
        if active is cache and cache.length == self._loaded_length:
            if bucket_len > self._zeroed_global_len:
                self._zero_global_tail(self._zeroed_global_len, bucket_len)
                self._zeroed_global_len = bucket_len
            return
        if active is not None and active is not cache:
            self._flush_cache(active)

        for layer, pass_index in self._apps:
            src = cache.layer_application(layer.index, pass_index)
            dst = self._static_cache.layer_application(layer.index, pass_index)
            dst.length = src.length
            assert dst._keys_values is not None
            if dst.window is None:
                if src._keys_values is not None and src.length > 0:
                    for d_room, s_room in zip(dst._keys_values, src._keys_values):
                        d_room[:, :, : src.length].copy_(s_room[:, :, : src.length])
                for d_room in dst._keys_values:
                    if src.length < bucket_len:
                        d_room[:, :, src.length : bucket_len].zero_()
            else:
                if src._keys_values is None:
                    for d_room in dst._keys_values:
                        d_room.zero_()
                elif src._ring:
                    _copy_tuple(dst._keys_values, src._keys_values)
                else:
                    for d_room, s_room in zip(dst._keys_values, src._keys_values):
                        d_room.zero_()
                        _write_ring(d_room, s_room, src.length - s_room.shape[2], dst.window)
            for name, d_buf in dst._convolution_inputs.items():
                if name in src._convolution_inputs:
                    d_buf.copy_(src._convolution_inputs[name])
                else:
                    d_buf.zero_()
        self._zeroed_global_len = bucket_len
        self._loaded_cache_ref = weakref.ref(cache)
        self._loaded_length = cache.length
        cache._flush_graph = lambda c=cache: self._flush_cache(c)  # type: ignore[attr-defined]

    def _record_capture(self, bucket_len: int, pos_val: int, token_id: int) -> list[torch.cuda.CUDAGraph]:
        t0 = perf_counter()
        graphs = self._capture_bucket(self._static_cache, bucket_len, pos_val, token_id)
        self.capture_seconds += perf_counter() - t0
        self._buckets[bucket_len] = graphs
        return graphs

    def warm_buckets(self, bucket_lengths: Iterable[int]) -> None:
        """Capture missing length buckets ahead of timing without altering caller caches."""
        active = None if self._loaded_cache_ref is None else self._loaded_cache_ref()
        if active is not None:
            self._flush_cache(active)
        for layer, pass_index in self._apps:
            self._static_cache.layer_application(layer.index, pass_index).length = 0
        for bucket_len in sorted(set(bucket_lengths)):
            if bucket_len not in self._buckets:
                if bucket_len > self._zeroed_global_len:
                    self._zero_global_tail(self._zeroed_global_len, bucket_len)
                    self._zeroed_global_len = bucket_len
                self._record_capture(bucket_len, 0, 0)
                self._loaded_cache_ref = None
                self._loaded_length = -1

    def step(self, cache: Cache, token_id: int) -> tuple[Tensor, Tensor, Tensor]:
        """Run one batch-1 decode step via captured CUDA graph(s), returning `(logits, finite, greedy_pair)`."""
        if self._split_unembed:
            sig = (self.model.unembedding.data_ptr(), self.model.unembedding._version)
            if sig != self._unembed_sig:
                self._unembed_shard0.copy_(self.model.unembedding[: self._unembed_half].to(self.model.embedding.device))
                self._unembed_shard1 = self.model.unembedding[self._unembed_half :]
                self._unembed_sig = sig
        pos_val = cache.length
        bucket_len = bucket_length(pos_val + 1, self.config.max_context_length)
        self._bind_cache(cache, bucket_len)
        graphs = self._buckets.get(bucket_len) or self._record_capture(bucket_len, pos_val, token_id)

        with torch.cuda.device(self.token_buf.device):
            self.token_buf.fill_(token_id)
        for dev, buf in self._pos_bufs.items():
            with torch.cuda.device(dev):
                buf.fill_(pos_val)

        for seg, graph in zip(self._segments, graphs):
            self._copy_cross_group_inputs(seg)
            with torch.cuda.device(seg.device):
                graph.replay()

        for layer, pass_index in self._apps:
            self._static_cache.layer_application(layer.index, pass_index).length += 1
            cache.layer_application(layer.index, pass_index).length += 1
        self._loaded_length = cache.length
        return self._segments[-1].out_bufs["output"]  # type: ignore[return-value]

    def _copy_cross_group_inputs(self, seg: _Segment, *, sync_streams: bool = True) -> None:
        for key, prod_idx in seg.sources.items():
            prod = self._segments[prod_idx]
            if prod.device == seg.device:
                continue
            # Ensure producer replay finishes on `prod.device` before consumer copies on `seg.device`.
            if sync_streams:
                with torch.cuda.device(prod.device):
                    event = self._cross_events.get((prod.device, seg.device))
                    if event is None:
                        event = torch.cuda.Event()
                        self._cross_events[(prod.device, seg.device)] = event
                    event.record(torch.cuda.current_stream(prod.device))
            with torch.cuda.device(seg.device):
                if sync_streams:
                    torch.cuda.current_stream(seg.device).wait_event(event)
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
            env[key] = seg.in_bufs[key] if prod.device != seg.device else prod.out_bufs[key]

        model, config = self.model, self.config
        step_masks: dict = {}
        for op in seg.ops:
            kind = op[0]
            if kind == "embed":
                embedded = embed(config, model, self.token_buf)
                state = (embedded, embedded.unsqueeze(-2)[..., :0, :])
                env["state"] = state
                if config.loop_layer_index_start == 0:
                    env["after_prelude"] = state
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
                    step_masks=step_masks,
                )
                state = (output, block_states_after(config, layer.index, state[1], state[0]))
                env["state"] = state
                if is_prelude_end:
                    env["after_prelude"] = state
                if is_pass_end and p < config.loop_num_passes - 1:
                    env[f"after_pass_{p}"] = state
            elif kind == "unembed_norm":
                state = env["state"]
                hidden = attention_residual(model.output_query, state[1], state[0])
                normed = decode_kernels.rms_norm(
                    hidden.to(model.norm.device),
                    config.rms_norm_eps,
                    model.norm,
                    out_dtype=model.layers[-1].compute_dtype,
                )
                env["normed"] = (normed,)
            elif kind == "unembed_shard0":
                raw = linear(env["normed"][0], self._unembed_shard0)
                env["shard0"] = (softcap(raw, config.final_logit_softcapping), torch.isfinite(raw).all())
            elif kind == "unembed_shard1":
                raw = linear(env["normed"][0], self._unembed_shard1)
                env["shard1"] = (softcap(raw, config.final_logit_softcapping), torch.isfinite(raw).all())
            elif kind == "unembed_merge":
                c0, f0 = env["shard0"]
                c1, f1 = env["shard1"]
                logits = torch.cat([c0, c1], dim=-1)
                finite = f0 & f1
                greedy_pair = torch.stack([logits[0, -1].argmax(), finite.to(torch.long)])
                env["output"] = (logits, finite, greedy_pair)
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
        entries = [cache.layer_application(layer.index, pass_index) for layer, pass_index in self._apps]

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
                    self._copy_cross_group_inputs(seg, sync_streams=False)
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
            self._copy_cross_group_inputs(seg, sync_streams=False)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.device(seg.device),
                torch.cuda.graph(graph, pool=self._pools[seg.device], stream=self._streams[seg.device]),
            ):
                self._run_segment(seg, cache, self._pos_bufs[seg.device], bucket_len)
            graphs.append(graph)
        return graphs
