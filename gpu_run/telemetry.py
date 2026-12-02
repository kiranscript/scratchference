"""Streaming diagnostic telemetry collector for loop physical layers."""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import Tensor

from scratchference.config import Config
from scratchference.interventions import Interventions
from scratchference.model import NonFiniteLogitsError

GATE_HIST_BINS = 10_000


def _pass_pairs(num_passes: int) -> tuple[tuple[int, int], ...]:
    """Adjacent pass pairs followed by non-adjacent pairs: e.g. (0, 1), (1, 2), (0, 2)."""
    adjacent = [(i, i + 1) for i in range(num_passes - 1)]
    skip = [(i, j) for i in range(num_passes) for j in range(i + 2, num_passes)]
    return tuple(adjacent + skip)


def _causal_pairs(num_passes: int) -> tuple[tuple[int, int], ...]:
    """(target_pass, source_pass) pairs with 0 <= source_pass < target_pass."""
    return tuple((target, source) for target in range(1, num_passes) for source in range(target))


def _discrete_quantile(counts: Tensor, q: float) -> float:
    """Exact linear-interpolated quantile over an integer frequency histogram `counts`."""
    total = int(counts.sum().item())
    if total == 0:
        return 0.0
    if total == 1:
        return float(int(counts.nonzero()[0].item()))
    pos = q * (total - 1)
    lo_rank = math.floor(pos)
    hi_rank = math.ceil(pos)
    cumsum = counts.cumsum(0)
    lo_val = int((cumsum > lo_rank).nonzero()[0].item())
    hi_val = int((cumsum > hi_rank).nonzero()[0].item())
    return lo_val + (pos - lo_rank) * (hi_val - lo_val)


@dataclass
class _RunningStats:
    """Streaming FP64 summary using Chan's parallel Welford algorithm."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    sum_abs: float = 0.0

    def _merge_batch(self, count_b: int, mean_b: float, m2_b: float, sum_abs_b: float) -> None:
        if count_b == 0:
            return
        if self.count == 0:
            self.count = count_b
            self.mean = mean_b
            self.m2 = m2_b
            self.sum_abs = sum_abs_b
            return
        total = self.count + count_b
        delta = mean_b - self.mean
        self.mean += delta * (count_b / total)
        self.m2 += m2_b + (delta * delta) * (self.count * count_b / total)
        self.count = total
        self.sum_abs += sum_abs_b

    def update(self, values: Tensor) -> None:
        flat = values.detach().reshape(-1).to(torch.float64)
        count_b = flat.numel()
        if count_b == 0:
            return
        mean_b = float(flat.mean().item())
        m2_b = float((flat - mean_b).square().sum().item())
        sum_abs_b = float(flat.abs().sum().item())
        self._merge_batch(count_b, mean_b, m2_b, sum_abs_b)

    def merge(self, other: "_RunningStats") -> None:
        self._merge_batch(other.count, other.mean, other.m2, other.sum_abs)

    @property
    def std(self) -> float:
        return math.sqrt(max(self.m2 / self.count, 0.0)) if self.count > 0 else 0.0

    @property
    def mean_abs(self) -> float:
        return self.sum_abs / self.count if self.count > 0 else 0.0

    def mean_std(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}

    def gate_summary(self, hist: "_AbsHistogram") -> dict[str, float]:
        return {
            "mean": self.mean,
            "std": self.std,
            "mean_abs": self.mean_abs,
            "p95_abs": hist.quantile(0.95),
        }


@dataclass
class _AbsHistogram:
    """Exact chunk-invariant uniform histogram over [0.0, 1.0] for |forget| and |gain| quantiles."""

    num_bins: int = GATE_HIST_BINS
    counts: Tensor = field(default_factory=lambda: torch.zeros(GATE_HIST_BINS, dtype=torch.int64))

    def update(self, values: Tensor) -> None:
        flat = values.detach().abs().reshape(-1).to(torch.float64)
        if flat.numel() == 0:
            return
        if not torch.isfinite(flat).all():
            raise NonFiniteLogitsError("message gate activations are not all finite before the logits check")
        bins = (flat.clamp(0.0, 1.0) * self.num_bins).to(torch.int64).clamp(max=self.num_bins - 1)
        self.counts += torch.bincount(bins, minlength=self.num_bins).to(device="cpu", dtype=torch.int64)

    def merge(self, other: "_AbsHistogram") -> None:
        self.counts += other.counts

    def quantile(self, q: float) -> float:
        if int(self.counts.sum().item()) == 0:
            return 0.0
        return min(max((_discrete_quantile(self.counts, q) + 0.5) / self.num_bins, 0.0), 1.0)


@dataclass
class _GateStats:
    forget: _RunningStats = field(default_factory=_RunningStats)
    forget_abs_hist: _AbsHistogram = field(default_factory=_AbsHistogram)
    gain: _RunningStats = field(default_factory=_RunningStats)
    gain_abs_hist: _AbsHistogram = field(default_factory=_AbsHistogram)
    x_message_cosine: _RunningStats = field(default_factory=_RunningStats)
    relative_update_ratio: _RunningStats = field(default_factory=_RunningStats)

    def merge(self, other: "_GateStats") -> None:
        self.forget.merge(other.forget)
        self.forget_abs_hist.merge(other.forget_abs_hist)
        self.gain.merge(other.gain)
        self.gain_abs_hist.merge(other.gain_abs_hist)
        self.x_message_cosine.merge(other.x_message_cosine)
        self.relative_update_ratio.merge(other.relative_update_ratio)

    def to_dict(self) -> dict:
        return {
            "forget": self.forget.gate_summary(self.forget_abs_hist),
            "gain": self.gain.gate_summary(self.gain_abs_hist),
            "x_message_cosine": self.x_message_cosine.mean_std(),
            "relative_update_ratio": self.relative_update_ratio.mean_std(),
        }


@dataclass
class _LayerRoutingAccum:
    pairwise: dict[tuple[int, int], tuple[_RunningStats, _RunningStats]]
    mass_overlap: dict[tuple[int, int], _RunningStats]
    union_hist: Tensor
    pass_expert_counts: dict[int, Tensor] = field(default_factory=dict)
    num_experts: int | None = None


@dataclass
class _ResidualAccum:
    sum_weights: Tensor
    count: int = 0


def _summarize_union_hist(hist: Tensor, min_bin: int, max_bin: int) -> dict:
    total = int(hist.sum().item())
    if total == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "histogram": {str(size): 0 for size in range(min_bin, max_bin + 1)},
        }
    values = torch.arange(len(hist), dtype=torch.float64)
    weights = hist.to(torch.float64)
    mean = float((values * weights).sum().item() / total)
    var = float((((values - mean) ** 2) * weights).sum().item() / total)
    nonzero = hist.nonzero().flatten()
    lo = min(min_bin, int(nonzero[0].item()))
    hi = max(max_bin, int(nonzero[-1].item()))
    return {
        "mean": mean,
        "std": math.sqrt(max(var, 0.0)),
        "p50": _discrete_quantile(hist, 0.50),
        "p95": _discrete_quantile(hist, 0.95),
        "histogram": {str(size): int(hist[size].item()) for size in range(lo, hi + 1)},
    }


def _normalized_entropy(counts: Tensor, num_experts: int) -> float:
    total = int(counts.sum().item())
    if total == 0 or num_experts <= 1:
        return 0.0
    probs = counts.to(torch.float64) / total
    nonzero = probs[probs > 0]
    entropy = float(-(nonzero * nonzero.log()).sum().item())
    return entropy / math.log(num_experts)


class LoopTelemetry:
    """Streaming telemetry collector conforming to `Probe` for loop physical layers.

    Maintains zero GPU tensors across layers or passes and aggregates exact/streaming summaries on CPU.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._num_passes = config.loop_num_passes
        self._pass_pairs = _pass_pairs(self._num_passes)
        self._causal_pairs = _causal_pairs(self._num_passes)
        self._loop_layers = list(range(config.loop_layer_index_start, config.loop_layer_index_end))
        self._global_layers = set(config.global_layers)
        self._union_hist_len = max(self._num_passes * config.num_experts_per_tok + 1, 1)

        self._routing: dict[int, _LayerRoutingAccum] = {}
        self._pending_routing: dict[int, dict[int, tuple[Tensor, Tensor, Tensor]]] = {}
        self._gates: dict[tuple[int, int, str], _GateStats] = {}
        self._kv: dict[int, dict[tuple[int, int], dict[str, tuple[_RunningStats, _RunningStats]]]] = {}
        self._pending_kv: dict[int, dict[int, tuple[Tensor, Tensor]]] = {}
        self._residuals: dict[tuple[int, int, str], _ResidualAccum] = {}
        self._tokens_seen: dict[tuple[str, int, int], int] = {}

    def _record_tokens(self, source: str, layer_index: int, pass_index: int, tokens: int) -> None:
        key = (source, layer_index, pass_index)
        self._tokens_seen[key] = self._tokens_seen.get(key, 0) + tokens

    def _new_kv_layer(self) -> dict[tuple[int, int], dict[str, tuple[_RunningStats, _RunningStats]]]:
        return {
            pair: {"k": (_RunningStats(), _RunningStats()), "v": (_RunningStats(), _RunningStats())}
            for pair in self._pass_pairs
        }

    def _kv_accum(self, layer_index: int) -> dict[tuple[int, int], dict[str, tuple[_RunningStats, _RunningStats]]]:
        accum = self._kv.get(layer_index)
        if accum is None:
            accum = self._new_kv_layer()
            self._kv[layer_index] = accum
        return accum

    def _routing_accum(self, layer_index: int) -> _LayerRoutingAccum:
        accum = self._routing.get(layer_index)
        if accum is None:
            accum = _LayerRoutingAccum(
                pairwise={pair: (_RunningStats(), _RunningStats()) for pair in self._pass_pairs},
                mass_overlap={pair: _RunningStats() for pair in self._causal_pairs},
                union_hist=torch.zeros(self._union_hist_len, dtype=torch.int64),
            )
            self._routing[layer_index] = accum
        return accum

    @torch.no_grad()
    def on_attention_residual(self, layer_index: int, pass_index: int, name: str, weights: Tensor) -> None:
        if not Interventions.in_loop(self.config, layer_index):
            return
        flat = weights.detach().reshape(-1, weights.shape[-1]).to(dtype=torch.float64)
        self._record_tokens(f"residual:{name}", layer_index, pass_index, flat.shape[0])
        sum_vec = flat.sum(dim=0).cpu()
        key = (layer_index, pass_index, name)
        accum = self._residuals.get(key)
        if accum is None:
            self._residuals[key] = _ResidualAccum(sum_vec, flat.shape[0])
        else:
            accum.sum_weights += sum_vec
            accum.count += flat.shape[0]

    @torch.no_grad()
    def on_message_gate(
        self,
        layer_index: int,
        pass_index: int,
        channel: str,
        x: Tensor,
        message: Tensor,
        forget: Tensor,
        gain: Tensor,
    ) -> None:
        if not Interventions.in_loop(self.config, layer_index):
            return
        x_2d = x.detach().reshape(-1, x.shape[-1]).to(torch.float64)
        m_2d = message.detach().reshape(-1, message.shape[-1]).to(torch.float64)
        f_2d = forget.detach().reshape(-1, forget.shape[-1]).to(torch.float64)
        g_2d = gain.detach().reshape(-1, gain.shape[-1]).to(torch.float64)
        self._record_tokens(f"gate:{channel}", layer_index, pass_index, x_2d.shape[0])

        key = (layer_index, pass_index, channel)
        stats = self._gates.get(key)
        if stats is None:
            stats = _GateStats()
            self._gates[key] = stats
        stats.forget.update(f_2d)
        stats.forget_abs_hist.update(f_2d)
        stats.gain.update(g_2d)
        stats.gain_abs_hist.update(g_2d)
        stats.x_message_cosine.update(F.cosine_similarity(x_2d, m_2d, dim=-1, eps=1e-8))
        msg_norm = torch.linalg.vector_norm(g_2d * m_2d, dim=-1)
        keep_norm = torch.linalg.vector_norm((1.0 - f_2d) * x_2d, dim=-1)
        stats.relative_update_ratio.update(msg_norm / (keep_norm + 1e-8))

    @torch.no_grad()
    def on_kv(self, layer_index: int, pass_index: int, k: Tensor, v: Tensor) -> None:
        if not Interventions.in_loop(self.config, layer_index):
            return
        k_flat = k.detach().transpose(1, 2).reshape(-1, k.shape[1] * k.shape[3]).to(device="cpu", dtype=torch.float32)
        v_flat = v.detach().transpose(1, 2).reshape(-1, v.shape[1] * v.shape[3]).to(device="cpu", dtype=torch.float32)
        self._record_tokens("kv", layer_index, pass_index, k_flat.shape[0])

        if pass_index == 0:
            self._pending_kv[layer_index] = {}
        pending = self._pending_kv.setdefault(layer_index, {})
        if pass_index > 0:
            accum = self._kv_accum(layer_index)
            for source_pass, (prev_k, prev_v) in pending.items():
                pair = (source_pass, pass_index)
                if pair not in accum:
                    continue
                pair_accum = accum[pair]
                for name, prev_t, cur_t in (("k", prev_k, k_flat), ("v", prev_v, v_flat)):
                    a64 = prev_t.to(torch.float64)
                    b64 = cur_t.to(torch.float64)
                    cos_stats, l2_stats = pair_accum[name]
                    cos_stats.update(F.cosine_similarity(a64, b64, dim=-1, eps=1e-8))
                    rel = torch.linalg.vector_norm(b64 - a64, dim=-1) / (
                        torch.linalg.vector_norm(a64, dim=-1) + 1e-8
                    )
                    l2_stats.update(rel)

        if pass_index == self._num_passes - 1:
            self._pending_kv.pop(layer_index, None)
        else:
            pending[pass_index] = (k_flat, v_flat)

    @torch.no_grad()
    def on_moe_routing(
        self, layer_index: int, pass_index: int, chosen: Tensor, weights: Tensor, num_experts: int
    ) -> None:
        if not Interventions.in_loop(self.config, layer_index):
            return
        chosen_cpu = chosen.detach().to(device="cpu", dtype=torch.int64)
        weights_cpu = weights.detach().to(device="cpu", dtype=torch.float64)
        self._record_tokens("routing", layer_index, pass_index, chosen_cpu.shape[0])

        accum = self._routing_accum(layer_index)
        accum.num_experts = num_experts
        counts = torch.bincount(chosen_cpu.reshape(-1), minlength=num_experts)
        prev_counts = accum.pass_expert_counts.get(pass_index)
        accum.pass_expert_counts[pass_index] = counts if prev_counts is None else prev_counts + counts

        w_norm = weights_cpu / (weights_cpu.sum(dim=-1, keepdim=True) + 1e-20)
        mask = torch.zeros((chosen_cpu.shape[0], num_experts), dtype=torch.bool)
        mask.scatter_(1, chosen_cpu, True)

        if pass_index == 0:
            self._pending_routing[layer_index] = {}
        pending = self._pending_routing.setdefault(layer_index, {})
        pending[pass_index] = (chosen_cpu, w_norm, mask)

        if pass_index == self._num_passes - 1:
            passes = self._pending_routing.pop(layer_index)
            self._pending_kv.pop(layer_index, None)
            self._flush_routing_chunk(accum, passes)

    def _flush_routing_chunk(
        self, accum: _LayerRoutingAccum, passes: dict[int, tuple[Tensor, Tensor, Tensor]]
    ) -> None:
        for a, b in self._pass_pairs:
            if a not in passes or b not in passes:
                continue
            mask_a = passes[a][2]
            mask_b = passes[b][2]
            inter = (mask_a & mask_b).sum(dim=-1).to(torch.float64)
            union = (mask_a | mask_b).sum(dim=-1).to(torch.float64)
            jaccard_stats, recall_stats = accum.pairwise[(a, b)]
            jaccard_stats.update(inter / union.clamp(min=1.0))
            recall_stats.update(inter / mask_b.sum(dim=-1).to(torch.float64).clamp(min=1.0))

        for target_pass, source_pass in self._causal_pairs:
            if target_pass not in passes or source_pass not in passes:
                continue
            chosen_target, w_target, _ = passes[target_pass]
            mask_source = passes[source_pass][2]
            in_source = mask_source.gather(1, chosen_target).to(torch.float64)
            accum.mass_overlap[(target_pass, source_pass)].update((w_target * in_source).sum(dim=-1))

        if all(p in passes for p in range(self._num_passes)):
            union_all = passes[0][2].clone()
            for p in range(1, self._num_passes):
                union_all |= passes[p][2]
            sizes = union_all.sum(dim=-1)
            needed = int(sizes.max().item()) + 1 if sizes.numel() > 0 else 0
            if needed > len(accum.union_hist):
                padded = torch.zeros(needed, dtype=torch.int64)
                padded[: len(accum.union_hist)] = accum.union_hist
                accum.union_hist = padded
            accum.union_hist += torch.bincount(sizes, minlength=len(accum.union_hist))

    def _summarize_routing(self) -> dict:
        min_bin = self.config.num_experts_per_tok
        max_bin = self._num_passes * self.config.num_experts_per_tok
        overall_pairwise = {pair: (_RunningStats(), _RunningStats()) for pair in self._pass_pairs}
        overall_mass = {pair: _RunningStats() for pair in self._causal_pairs}
        overall_hist = torch.zeros(self._union_hist_len, dtype=torch.int64)

        layers_out: dict[str, dict] = {}
        for layer_index in sorted(self._routing):
            accum = self._routing[layer_index]
            num_experts = accum.num_experts or 0
            for pair in self._pass_pairs:
                overall_pairwise[pair][0].merge(accum.pairwise[pair][0])
                overall_pairwise[pair][1].merge(accum.pairwise[pair][1])
            for pair in self._causal_pairs:
                overall_mass[pair].merge(accum.mass_overlap[pair])
            if len(accum.union_hist) > len(overall_hist):
                padded = torch.zeros(len(accum.union_hist), dtype=torch.int64)
                padded[: len(overall_hist)] = overall_hist
                overall_hist = padded
            overall_hist[: len(accum.union_hist)] += accum.union_hist

            layers_out[str(layer_index)] = {
                "pairwise": {
                    f"{a}_{b}": {
                        "jaccard": accum.pairwise[(a, b)][0].mean_std(),
                        "recall": accum.pairwise[(a, b)][1].mean_std(),
                    }
                    for a, b in self._pass_pairs
                },
                "mass_overlap": {
                    f"p{t}_by_p{s}": accum.mass_overlap[(t, s)].mean_std() for t, s in self._causal_pairs
                },
                "union_size": _summarize_union_hist(accum.union_hist, min_bin, max_bin),
                "passes": {
                    str(p): {
                        "normalized_entropy": _normalized_entropy(counts, num_experts),
                        "active_experts": int((counts > 0).sum().item()),
                    }
                    for p, counts in sorted(accum.pass_expert_counts.items())
                },
            }

        overall_out = {
            "pairwise": {
                f"{a}_{b}": {
                    "jaccard": overall_pairwise[(a, b)][0].mean_std(),
                    "recall": overall_pairwise[(a, b)][1].mean_std(),
                }
                for a, b in self._pass_pairs
            },
            "mass_overlap": {f"p{t}_by_p{s}": overall_mass[(t, s)].mean_std() for t, s in self._causal_pairs},
            "union_size": _summarize_union_hist(overall_hist, min_bin, max_bin),
        }
        return {"layers": layers_out, "overall": overall_out}

    def _summarize_gates(self) -> dict:
        layers_out: dict[str, dict[str, dict[str, dict]]] = {}
        by_channel: dict[tuple[int, str], _GateStats] = {}
        for (layer_index, pass_index, channel), stats in sorted(self._gates.items()):
            layers_out.setdefault(str(layer_index), {}).setdefault(str(pass_index), {})[channel] = stats.to_dict()
            agg = by_channel.get((pass_index, channel))
            if agg is None:
                agg = _GateStats()
                by_channel[(pass_index, channel)] = agg
            agg.merge(stats)
        by_channel_out: dict[str, dict[str, dict]] = {}
        for (pass_index, channel), stats in sorted(by_channel.items()):
            by_channel_out.setdefault(str(pass_index), {})[channel] = stats.to_dict()
        return {"layers": layers_out, "by_channel": by_channel_out}

    def _format_kv_pairs(
        self, pair_map: dict[tuple[int, int], dict[str, tuple[_RunningStats, _RunningStats]]]
    ) -> dict:
        return {
            f"{a}_{b}": {
                name: {"cosine": stats[0].mean_std(), "relative_l2": stats[1].mean_std()}
                for name, stats in pair_map[(a, b)].items()
            }
            for a, b in self._pass_pairs
        }

    def _summarize_kv(self) -> dict:
        by_type_acc = {"local": self._new_kv_layer(), "global": self._new_kv_layer()}
        layers_out: dict[str, dict] = {}
        for layer_index in sorted(self._kv):
            pair_map = self._kv[layer_index]
            layer_type = "global" if layer_index in self._global_layers else "local"
            target_acc = by_type_acc[layer_type]
            for pair in self._pass_pairs:
                for name in ("k", "v"):
                    target_acc[pair][name][0].merge(pair_map[pair][name][0])
                    target_acc[pair][name][1].merge(pair_map[pair][name][1])
            layers_out[str(layer_index)] = {"layer_type": layer_type, **self._format_kv_pairs(pair_map)}
        return {
            "layers": layers_out,
            "by_layer_type": {kind: self._format_kv_pairs(acc) for kind, acc in by_type_acc.items()},
        }

    def _summarize_residuals(self) -> dict:
        layers_out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        for (layer_index, pass_index, name), accum in sorted(self._residuals.items()):
            means = (accum.sum_weights / accum.count).tolist() if accum.count > 0 else []
            labels = [*(f"block_{i}" for i in range(len(means) - 1)), "partial"]
            layers_out.setdefault(str(layer_index), {}).setdefault(str(pass_index), {})[name] = {
                label: float(value) for label, value in zip(labels, means)
            }
        return {"layers": layers_out}

    def summary(self) -> dict:
        return {
            "loop_layers": self._loop_layers,
            "global_loop_layers": [i for i in self._loop_layers if i in self._global_layers],
            "local_loop_layers": [i for i in self._loop_layers if i not in self._global_layers],
            "loop_num_passes": self._num_passes,
            "tokens": max(self._tokens_seen.values(), default=0),
            "moe_routing": self._summarize_routing(),
            "message_gates": self._summarize_gates(),
            "kv_similarity": self._summarize_kv(),
            "attention_residuals": self._summarize_residuals(),
        }
