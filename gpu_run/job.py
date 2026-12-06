"""The job, inside the installed project on Kaggle: its stages in order, stopping at the first failure.

`bootstrap.py` has already checked disk space and internet access, installed the project and begun the report. The
report is rewritten after every stage, and whenever a speed is measured, so that it says how far a run got however it
ends.
"""

import argparse
import dataclasses
import gc
import importlib.util
import json
import math
import platform
import shutil
import time
import traceback
from collections.abc import Callable
from functools import cached_property
from pathlib import Path

import torch

from scratchference.config import Config

ROOT = Path(__file__).resolve().parent.parent
PASSAGES = ROOT / "gpu_run" / "passages"
PASSAGE = PASSAGES / "layer_parity.txt"
SHORT_PASSAGE = PASSAGES / "perplexity_short.txt"
LONG_PASSAGE = PASSAGES / "perplexity_long.txt"
# The checkpoint's repo, revision and file are pinned here, for the fixtures and the runs alike.
CHECKPOINT_PIN = ROOT / "tests" / "fixtures" / "experts" / "manifest.json"
TOLERANCES = ROOT / "tests" / "tolerances.py"
# After installing, the checkpoint still has to fit.
REQUIRED_FREE_GB = 22
# Studies also cache ~8.3 GB of FP32 baseline log-probs on temporary disk.
STUDY_REQUIRED_FREE_GB = 32
# Headline keeps the 19.5 GB checkpoint, llama.cpp binaries (~1 GB), and one 17.6 GB GGUF at a time (~39 GB peak).
HEADLINE_REQUIRED_FREE_GB = 60

# (physical layer, pass). Local layers 0 and 1 and global layer 5 run before the loop, local layer 18 after it. In the
# loop, local layers 6 (opens a block), 7 (adds its input) and 13 and global layers 11 and 17 are checked on every pass:
# layers 13 and 17 are on the second GPU. Layers 20 (local) and 23 (global) store their experts in MXFP8.
LAYER_PARITY_CASES = [
    *[(layer, 0) for layer in (0, 1, 5)],
    *[(layer, pass_index) for layer in (6, 7, 11, 13, 17) for pass_index in (0, 1, 2)],
    *[(layer, 0) for layer in (18, 20, 23)],
]


@dataclasses.dataclass(frozen=True)
class Sizes:
    """How much the stages after layer parity run. The defaults are the whole run. None means all of a passage, or a
    prompt's own limit.
    """

    short_passage: int | None = None
    long_passage: int | None = None
    # The long passage's perplexity counts the predictions made from this position on, where global layers log-scale.
    long_context_from: int = Config.log_scaling_n_floor
    context: int = Config.max_context_length
    max_new_tokens: int | None = None
    decode_prompts: tuple[int, ...] = (64, 2048)
    decode_new_tokens: int = 128


# The CPU rehearsal runs every stage on a little text: in FP32 on a CPU, the whole of it would take days.
REHEARSAL = Sizes(short_passage=64, long_passage=96, long_context_from=64, context=128, max_new_tokens=4)
STUDY_REHEARSAL = Sizes(short_passage=6, long_passage=10, long_context_from=5)
DECODE_REHEARSAL = Sizes(decode_prompts=(8, 16), decode_new_tokens=4)
SELFDRAFT_REHEARSAL = Sizes(short_passage=12, long_passage=16, long_context_from=6)
HEADLINE_REHEARSAL = Sizes(
    decode_prompts=(8, 16), decode_new_tokens=4, short_passage=64, long_passage=96, long_context_from=64
)


class StageFailed(Exception):
    """A stage can't go on. The message names what to fix."""


Stage = tuple[str, Callable[[dict], None]]


def run_stages(stages: list[Stage], results: Path) -> bool:
    """Run `stages` in order until one fails. Each adds what it measured to the report, kept in the `results` file."""
    report = json.loads(results.read_text()) if results.exists() else {"stages": []}
    report["status"] = "running"
    for name, stage in stages:
        print(f"== {name}", flush=True)
        record = {"name": name, "status": "passed"}
        started = time.monotonic()
        try:
            stage(report)
        except Exception as error:
            traceback.print_exc()
            message = str(error) if isinstance(error, StageFailed) else f"{type(error).__name__}: {error}"
            record.update(status="failed", message=message)
            report.update(status="failed", failed_stage=name, message=message)
        record["seconds"] = round(time.monotonic() - started, 1)
        report["stages"].append(record)
        write_report(report, results)
        print(f"== {name} {record['status']} in {record['seconds']} s", flush=True)
        if record["status"] == "failed":
            return False
    report["status"] = "passed"
    write_report(report, results)
    return True


def write_report(report: dict, results: Path) -> None:
    pending = results.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2))
    pending.replace(results)


def check_fp8_conversion(device: str) -> None:
    """Every FP8 E4M3 byte converts on `device` to the value the format gives it, in FP16 and in FP32. The tensor is
    indexed first, as the expert decoders index it to pick experts.
    """

    def value(byte: int) -> float:
        sign, exponent, mantissa = -1.0 if byte & 0x80 else 1.0, (byte >> 3) & 0xF, byte & 0x7
        if exponent == 0xF and mantissa == 0x7:
            return math.nan  # the only bytes that aren't numbers: there is no infinity
        if exponent == 0:
            return sign * mantissa / 8 * 2.0**-6
        return sign * (1 + mantissa / 8) * 2.0 ** (exponent - 7)

    packed = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).view(16, 16).to(device)
    for dtype in (torch.float16, torch.float32):
        actual = packed[list(range(16))].to(dtype).flatten().cpu()
        expected = torch.tensor([value(byte) for byte in range(256)], dtype=dtype)
        wrong = ~((actual == expected) | (actual.isnan() & expected.isnan()))
        if wrong.any():
            byte = int(wrong.nonzero()[0])
            raise StageFailed(
                f"FP8 converts wrongly to {dtype} on {device}: byte {byte:#04x} gave {actual[byte].item()}, not "
                f"{expected[byte].item()}, and {int(wrong.sum())} of 256 bytes are wrong"
            )


def exceeded(results: list[dict], thresholds: dict[str, float]) -> list[str]:
    """The layer-parity measurements that are above their threshold, described one by one."""
    return [
        f"layer {result['layer']} pass {result['pass']}: {metric} is {result[metric]:.3g}, above {limit:g}"
        for result in results
        for metric, limit in thresholds.items()
        # Written this way round so that a NaN counts as above.
        if not result[metric] <= limit
    ]


def judge(measured: dict, cases: list[dict], thresholds: dict | None, accepted: bool, on_gpu: bool) -> None:
    """Record in `measured` how the layer-parity `cases` stand against the thresholds, and fail if they gate and some
    case is above them. They gate only once the developer has accepted them, and only on the GPUs they were set for.
    """
    _gate(measured, "layer parity", exceeded(cases, thresholds or {}), thresholds, accepted, on_gpu)


def judge_perplexity(measured: dict, thresholds: dict[str, float] | None, accepted: bool, on_gpu: bool) -> None:
    """As `judge`, for the perplexities in `measured`, one per passage, each with the largest it may be."""
    above = [
        f"{passage}: perplexity is {measured[passage]['perplexity']:.4g}, above {limit:g}"
        for passage, limit in (thresholds or {}).items()
        if not measured[passage]["perplexity"] <= limit
    ]
    _gate(measured, "perplexity", above, thresholds, accepted, on_gpu)


def _gate(measured: dict, what: str, above: list[str], thresholds, accepted: bool, on_gpu: bool) -> None:
    gated = bool(thresholds and accepted and on_gpu)
    measured |= {"thresholds": thresholds, "gated": gated, "above_thresholds": above}
    if gated and above:
        raise StageFailed(f"{what} is above its accepted thresholds: " + "; ".join(above))


def judge_scratch(measured: dict, budget: float) -> None:
    """Fail if prefilling to the context cap needed more scratch memory on a GPU than the budget, in GiB."""
    for gpu, memory in enumerate(measured["gpu_memory"] or []):
        if not memory["scratch"] <= budget:
            raise StageFailed(
                f"on GPU {gpu}, prefill took {memory['scratch']:g} GiB of scratch memory, over the budget of "
                f"{budget:g} GiB: lower Config.prefill_chunk_size"
            )


class Job:
    """The stages of one run. `device` is "cuda" on the T4s, or "cpu" to rehearse the job without GPU quota, on less
    text unless `sizes` says otherwise.
    """

    def __init__(
        self,
        scratch: Path,
        device: str,
        results: Path,
        sizes: Sizes | None = None,
        study: str | None = None,
    ):
        if study not in (None, "loop", "moe", "all", "selfdraft", "decode", "headline", "profile"):
            raise ValueError(
                f"study must be None, 'loop', 'moe', 'all', 'selfdraft', 'decode', 'headline' or 'profile', not {study!r}"
            )
        self.scratch = scratch
        self.device = device
        self.on_gpu = device == "cuda"
        self.study = study
        self.checkpoint_directory = scratch / "checkpoint"
        # The report. The transcript (or study summary) goes beside it, so that it is fetched with it.
        self.results = results
        if sizes is not None:
            self.sizes = sizes
        elif self.on_gpu:
            self.sizes = Sizes()
        elif self.study == "decode":
            self.sizes = DECODE_REHEARSAL
        elif self.study == "headline":
            self.sizes = HEADLINE_REHEARSAL
        elif self.study == "selfdraft":
            self.sizes = SELFDRAFT_REHEARSAL
        elif self.study is not None:
            self.sizes = STUDY_REHEARSAL
        else:
            self.sizes = REHEARSAL
        self.pin = json.loads(CHECKPOINT_PIN.read_text())
        self._study_tokens: dict[str, list[int]] = {}
        self._study_baselines: dict[str, object] = {}
        self._headline_prompts: dict[int, list[int]] = {}
        self._headline_engines: dict[str, dict] = {}
        self._llamacpp_runner = None
        self._gguf_resolver = None

    def gpu_memory_gib(self, measure: Callable[[int], int]) -> list[float] | None:
        """What `measure` gives for each GPU, in GiB. None without GPUs."""
        if not self.on_gpu:
            return None
        return [round(measure(i) / 2**30, 3) for i in range(torch.cuda.device_count())]

    def record_speeds(self, report: dict, **speeds: float | None) -> None:
        """Keep speeds in tokens/s, and write the report at once, so that they outlast a stage that never finishes."""
        report.setdefault("tokens_per_second", {}).update(speeds)
        write_report(report, self.results)

    def stages(self) -> list[Stage]:
        if self.study == "profile":
            return [
                ("preflights", self.preflights),
                ("t4 profile", self.t4_profile),
            ]
        if self.study == "decode":
            return [
                ("preflights", self.preflights),
                ("download", self.download),
                ("decode", self.decode),
            ]
        if self.study == "headline":
            return [
                ("preflights", self.preflights),
                ("download", self.download),
                ("scratchference decode", self.headline_scratchference),
                ("llama.cpp headline", self.headline_llamacpp),
                ("headline report", self.headline_report),
                # After the report, so that a parity failure still leaves the speeds.
                ("layer parity", self.layer_parity),
                ("perplexity", self.perplexity),
            ]
        if self.study == "selfdraft":
            return [
                ("preflights", self.preflights),
                ("download", self.download),
                ("self-draft sweep", self.self_draft_sweep),
                ("summary", self.self_draft_summary),
            ]
        if self.study is not None:
            return [
                ("preflights", self.preflights),
                ("download", self.download),
                ("baseline & telemetry", self.study_baseline),
                ("ablation sweep", self.study_ablations),
                ("summary", self.study_summary),
            ]
        return [
            ("preflights", self.preflights),
            ("download", self.download),
            ("layer parity", self.layer_parity),
            ("perplexity", self.perplexity),
            ("context cap", self.context_cap),
            ("transcript", self.transcript),
        ]

    @cached_property
    def placement(self):
        from scratchference.loading import Placement

        if self.on_gpu:
            return Placement("cuda:0", "cuda:1", split=13, compute_dtype=torch.float16)
        return Placement()

    @cached_property
    def engine(self):
        """The config and the engine's model of the real checkpoint, loaded by the first stage that needs them."""
        from scratchference.loading import load_model

        config = Config()
        return config, load_model(self.checkpoint_directory / self.pin["file"], config, self.placement)

    @cached_property
    def chat(self):
        from scratchference.chat import ChatTokenizer

        return ChatTokenizer(self.checkpoint_directory)

    def preflights(self, report: dict) -> None:
        triton_spec = importlib.util.find_spec("triton")
        triton_version = None
        if triton_spec is not None:
            import triton

            triton_version = triton.__version__
        environment = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton_version,
        }
        report["environment"] = environment
        if self.on_gpu:
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if count < 2:
                raise StageFailed(
                    f"the job sees {count} GPUs, not the two T4s it asked for (torch {torch.__version__}). Check that "
                    "the account is phone-verified and has GPU quota (https://www.kaggle.com/settings), and that the "
                    "installed torch is a CUDA build."
                )
            environment["gpus"] = [torch.cuda.get_device_name(i) for i in range(count)]
        free_gb = shutil.disk_usage(self.checkpoint_directory.parent).free / 1e9
        environment["free_disk_gb_after_install"] = round(free_gb, 1)
        if self.study == "headline":
            required_gb = HEADLINE_REQUIRED_FREE_GB
        elif self.study in ("loop", "moe", "all"):
            required_gb = STUDY_REQUIRED_FREE_GB
        elif self.study == "profile":
            required_gb = 2
        else:
            required_gb = REQUIRED_FREE_GB
        if free_gb < required_gb:
            raise StageFailed(f"{free_gb:.1f} GB of disk is free after installing, and {required_gb} GB is needed")
        for device in dict.fromkeys([self.placement.first_device, self.placement.second_device]):
            check_fp8_conversion(device)

    def download(self, report: dict) -> None:
        from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

        repo, revision, checkpoint = (self.pin[key] for key in ("repo", "revision", "file"))
        report["checkpoint"] = {"repo": repo, "revision": revision, "file": checkpoint}
        for name in (checkpoint, "config.json", "tokenizer.json", "chat_template.jinja"):
            try:
                expected = get_hf_file_metadata(hf_hub_url(repo, name, revision=revision), token=False).size
                path = Path(
                    hf_hub_download(
                        repo, name, revision=revision, local_dir=self.checkpoint_directory, token=False
                    )
                )
            except Exception as error:
                raise StageFailed(
                    f"downloading {name} from {repo} at {revision} failed ({type(error).__name__}: {error}). Check "
                    "that Hugging Face is up and serves that revision, and start the run again."
                ) from error
            if path.stat().st_size != expected:
                raise StageFailed(f"{name} downloaded as {path.stat().st_size} bytes instead of {expected}")
            if name == checkpoint:
                report["checkpoint"]["bytes"] = expected

    def layer_parity(self, report: dict) -> None:
        from transformers import AutoConfig

        from gpu_run.layer_parity import Case, measure_layer_parity

        reference_config = AutoConfig.from_pretrained(self.checkpoint_directory).text_config
        check_configs_agree(Config(), reference_config)
        token_ids = torch.tensor([self.chat.encode(PASSAGE.read_text(encoding="utf-8"))])
        checkpoint = self.checkpoint_directory / self.pin["file"]

        started = time.monotonic()
        config, model = self.engine
        measured = report["layer_parity"] = {
            "engine": {"device": self.device, "compute_dtype": str(self.placement.compute_dtype)},
            "reference": "FP32 on the CPU",
            "passage_tokens": token_ids.shape[1],
            "load_seconds": round(time.monotonic() - started, 1),
            "gpu_memory_after_loading_gib": self.gpu_memory_gib(torch.cuda.memory_allocated),
        }
        started = time.monotonic()
        measured["cases"] = measure_layer_parity(
            config,
            model,
            checkpoint,
            reference_config,
            token_ids,
            [Case(*case) for case in LAYER_PARITY_CASES],
            engine_ran=lambda seconds: self.record_speeds(report, prefill_layer_parity=token_ids.shape[1] / seconds),
        )
        measured["seconds"] = round(time.monotonic() - started, 1)
        measured["gpu_memory_peak_gib"] = self.gpu_memory_gib(torch.cuda.max_memory_allocated)
        tolerances = load_tolerances()
        thresholds = tolerances.REAL_LAYER_PARITY_THRESHOLDS
        judge(measured, measured["cases"], thresholds, tolerances.REAL_LAYER_PARITY_THRESHOLDS_ACCEPTED, self.on_gpu)

    def perplexity(self, report: dict) -> None:
        from gpu_run.perplexity import measure_perplexity

        config, model = self.engine
        measured = report["perplexity"] = {}
        passages = [
            ("short", SHORT_PASSAGE, self.sizes.short_passage, 0),
            ("long_context", LONG_PASSAGE, self.sizes.long_passage, self.sizes.long_context_from),
        ]
        for name, passage, limit, from_position in passages:
            token_ids = self.chat.encode(passage.read_text(encoding="utf-8"))[:limit]
            measured[name] = {"passage": passage.name} | measure_perplexity(
                config, model, token_ids, from_position, compare_fp32_unembed=(name == "short")
            )
            self.record_speeds(report, **{f"prefill_perplexity_{name}": measured[name]["tokens_per_second"]})
            print(f"{name}: perplexity {measured[name]['perplexity']:.4g}", flush=True)
            if (diff := measured[name].get("unembedding_fp32_diff")) is not None:
                print(
                    f"{name} unembed vs FP32: max_abs={diff['max_abs_difference']:.4g}, "
                    f"mean_abs={diff['mean_abs_difference']:.4g}, top1={diff['top1_agreement']:.3f}",
                    flush=True,
                )
        tolerances = load_tolerances()
        thresholds = tolerances.PERPLEXITY_THRESHOLDS
        judge_perplexity(measured, thresholds, tolerances.PERPLEXITY_THRESHOLDS_ACCEPTED, self.on_gpu)

    def context_cap(self, report: dict) -> None:
        from gpu_run.context_cap import prefill_to_cap

        config, model = self.engine
        config = dataclasses.replace(config, max_context_length=self.sizes.context)
        # The long passage, over and over: real text, so that tokens go to experts as they usually would.
        text_ids = self.chat.encode(LONG_PASSAGE.read_text(encoding="utf-8"))
        measured = report["context_cap"] = prefill_to_cap(config, model, text_ids)
        self.record_speeds(report, prefill_at_context_cap=measured["tokens_per_second"])
        print(f"{measured['tokens']} tokens in {measured['seconds']} s, GPU memory {measured['gpu_memory']}")
        measured["scratch_budget_gib"] = load_tolerances().SCRATCH_BUDGET_GIB
        judge_scratch(measured, measured["scratch_budget_gib"])

    def transcript(self, report: dict) -> None:
        from gpu_run.transcript import PROMPTS, fixed_prompts, tokens_per_second, write_transcript

        config, model = self.engine
        prompts = fixed_prompts(PROMPTS)
        if self.sizes.max_new_tokens is not None:
            prompts = [dataclasses.replace(p, max_new_tokens=self.sizes.max_new_tokens) for p in prompts]
        path = self.results.parent / "transcript.md"

        def finished(entries: list[dict]) -> None:
            report["transcript"] = entries
            speed = tokens_per_second(entries)
            self.record_speeds(report, transcript_prefill=speed["prefill"], decode=speed["decode"])

        write_transcript(config, model, self.chat, prompts, path, record=finished)

    def decode(self, report: dict) -> None:
        from gpu_run.decode import measure_decode

        config, model = self.engine
        passage_text = LONG_PASSAGE.read_text(encoding="utf-8")

        def record(measured: dict) -> None:
            report["decode"] = measured
            self.record_speeds(
                report,
                decode=measured.get("decode_tokens_per_second"),
                decode_prefill=measured.get("prefill_tokens_per_second"),
            )

        measured = measure_decode(
            config,
            model,
            self.chat,
            passage_text,
            self.sizes.decode_prompts,
            self.sizes.decode_new_tokens,
            record=record,
        )
        step = measured["step_profile"]
        print(
            f"decode {measured['decode_tokens_per_second']:.3g} tok/s; "
            f"step {step['wall_ms']:.1f} ms ({step['gpu_kernels']} kernels, "
            f"{step.get('host_launches', 0)} launches, {step['host_syncs']} syncs)",
            flush=True,
        )

    def t4_profile(self, report: dict) -> None:
        from bench.t4_profile import run_t4_profile

        measured = run_t4_profile("cuda" if self.on_gpu else "cpu", quick=not self.on_gpu)
        report["profile"] = measured
        write_report(report, self.results)
        tiny_cur = measured.get("tiny_graph_nodes", {}).get("current", {})
        print(
            f"t4 profile done: tiny_current={tiny_cur.get('wall_ms')} ms "
            f"({tiny_cur.get('gpu_kernels')} kernels)",
            flush=True,
        )

    def study_baseline(self, report: dict) -> None:
        from gpu_run.ablations import TIER_A_PASSAGES, TIER_B_PASSAGE, measure_baseline

        started = time.monotonic()
        config, model = self.engine
        load_seconds = round(time.monotonic() - started, 1)

        study_report = report["study"] = {
            "name": self.study,
            "device": self.device,
            "compute_dtype": str(self.placement.compute_dtype),
            "load_seconds": load_seconds,
            "gpu_memory_after_loading_gib": self.gpu_memory_gib(torch.cuda.memory_allocated),
            "sizes": dataclasses.asdict(self.sizes),
            "tier_a_passages": list(TIER_A_PASSAGES),
            "tier_b_passage": TIER_B_PASSAGE,
            "baseline": {},
            "telemetry": {},
            "conditions": {},
        }
        self._study_tokens = {}
        self._study_baselines = {}

        passages = [
            *[(name, self.sizes.short_passage, 0) for name in TIER_A_PASSAGES],
            (TIER_B_PASSAGE, self.sizes.long_passage, self.sizes.long_context_from),
        ]
        log_probs_dir = self.scratch / "baseline_log_probs"
        for name, limit, from_position in passages:
            token_ids = self.chat.encode((PASSAGES / f"{name}.txt").read_text(encoding="utf-8"))[:limit]
            self._study_tokens[name] = token_ids
            baseline = measure_baseline(
                config,
                model,
                token_ids,
                log_probs_dir / f"{name}.f32",
                passage=f"{name}.txt",
                from_position=from_position,
                collect_telemetry=True,
            )
            self._study_baselines[name] = baseline
            study_report["baseline"][name] = baseline.summary()
            if baseline.telemetry is not None:
                study_report["telemetry"][name] = baseline.telemetry
            write_report(report, self.results)
            print(
                f"baseline {name}: ppl={baseline.perplexity:.4g}, "
                f"{baseline.tokens} tokens in {baseline.seconds} s",
                flush=True,
            )

    def study_ablations(self, report: dict) -> None:
        from gpu_run.ablations import (
            TIER_A_PASSAGES,
            TIER_B_PASSAGE,
            aggregate_tier_a,
            conditions_for_study,
            evaluate_intervention,
        )

        study_report = report.get("study")
        if not isinstance(study_report, dict) or not self._study_baselines:
            raise StageFailed("baseline & telemetry stage must complete before ablation sweep")

        config, model = self.engine
        for cond in conditions_for_study(self.study):
            cond_started = time.monotonic()
            tier_a_results = {
                passage: evaluate_intervention(
                    config, model, self._study_tokens[passage], self._study_baselines[passage], cond.interventions
                )
                for passage in TIER_A_PASSAGES
            }
            passages_out = dict(tier_a_results)
            if cond.tier_b:
                passages_out[TIER_B_PASSAGE] = evaluate_intervention(
                    config,
                    model,
                    self._study_tokens[TIER_B_PASSAGE],
                    self._study_baselines[TIER_B_PASSAGE],
                    cond.interventions,
                )
            tier_a_agg = aggregate_tier_a(tier_a_results)
            study_report["conditions"][cond.name] = {
                "name": cond.name,
                "track": cond.track,
                "category": cond.category,
                "tier_b": cond.tier_b,
                "savings_note": cond.savings_note,
                "interventions": _serialize_interventions(cond.interventions),
                "passages": passages_out,
                "tier_a_aggregate": tier_a_agg,
                "seconds": round(time.monotonic() - cond_started, 2),
            }
            write_report(report, self.results)
            tw = tier_a_agg["token_weighted"]
            print(
                f"{cond.name} ({cond.track}): Tier A KLD={tw['mean_kld']:.4g}, "
                f"top1={tw['top1_agreement']:.3f}, ppl_delta={tw['perplexity_delta']:+.3g}",
                flush=True,
            )

    def study_summary(self, report: dict) -> None:
        if not isinstance(report.get("study"), dict):
            raise StageFailed("baseline & telemetry stage must complete before summary")
        summary_path = self.results.parent / "summary.md"
        summary_path.write_text(render_study_summary(report), encoding="utf-8")
        shutil.rmtree(self.scratch / "baseline_log_probs", ignore_errors=True)
        print(f"wrote {summary_path.name} and cleaned up baseline scratch", flush=True)

    def self_draft_sweep(self, report: dict) -> None:
        from gpu_run.ablations import TIER_A_PASSAGES, TIER_B_PASSAGE
        from gpu_run.self_draft import (
            aggregate_self_draft,
            cache_footprint,
            measure_passage_self_draft,
            model_byte_profile,
            recommend_go_no_go,
        )

        started = time.monotonic()
        config, model = self.engine
        load_seconds = round(time.monotonic() - started, 1)
        sconv_taps = int(model.layers[0].weights["attn_sconv.weight"].shape[-1])
        byte_profile = model_byte_profile(config, model)
        study_report = report["study"] = {
            "name": self.study,
            "device": self.device,
            "compute_dtype": str(self.placement.compute_dtype),
            "load_seconds": load_seconds,
            "gpu_memory_after_loading_gib": self.gpu_memory_gib(torch.cuda.memory_allocated),
            "sizes": dataclasses.asdict(self.sizes),
            "tier_a_passages": list(TIER_A_PASSAGES),
            "tier_b_passage": TIER_B_PASSAGE,
            "byte_profile": byte_profile,
            "cache_footprint": cache_footprint(config, self.placement, sconv_taps=sconv_taps),
            "passages": {},
            "aggregate": None,
            "recommendation": None,
        }

        passages = [
            *[(name, self.sizes.short_passage, 0) for name in TIER_A_PASSAGES],
            (TIER_B_PASSAGE, self.sizes.long_passage, self.sizes.long_context_from),
        ]
        for name, limit, from_position in passages:
            token_ids = self.chat.encode((PASSAGES / f"{name}.txt").read_text(encoding="utf-8"))[:limit]
            measured = measure_passage_self_draft(
                config,
                model,
                token_ids,
                passage=name,
                from_position=from_position,
                byte_profile=byte_profile,
            )
            study_report["passages"][name] = measured
            write_report(report, self.results)
            d1 = measured["drafts"]["1"]["agreement_rate"]
            d2 = measured["drafts"]["2"]["agreement_rate"]
            print(f"selfdraft {name}: 1-pass agree={d1:.3f}, 2-pass agree={d2:.3f}", flush=True)

        aggregate = aggregate_self_draft(study_report["passages"], byte_profile)
        study_report["aggregate"] = aggregate
        study_report["recommendation"] = recommend_go_no_go(aggregate)
        write_report(report, self.results)

    def self_draft_summary(self, report: dict) -> None:
        from gpu_run.self_draft import render_self_draft_html, render_self_draft_markdown

        study = report.get("study")
        if not isinstance(study, dict) or not study.get("passages"):
            raise StageFailed("self-draft sweep must complete before summary")
        summary_path = self.results.parent / "summary.md"
        html_path = self.results.parent / "self_draft.html"
        summary_path.write_text(render_self_draft_markdown(report), encoding="utf-8")
        html_path.write_text(render_self_draft_html(report), encoding="utf-8")
        print(f"wrote {summary_path.name} and {html_path.name}", flush=True)

    def _ensure_headline_prompts(self) -> dict[int, list[int]]:
        if not self._headline_prompts:
            from gpu_run.headline import build_prompt_ids

            passage_text = LONG_PASSAGE.read_text(encoding="utf-8")
            self._headline_prompts = build_prompt_ids(self.chat, passage_text, self.sizes.decode_prompts)
        return self._headline_prompts

    def headline_scratchference(self, report: dict) -> None:
        from gpu_run.headline import measure_scratchference_headline, run_scratchference_subprocess

        prompts = self._ensure_headline_prompts()
        if self.on_gpu and "engine" not in self.__dict__:
            sf_result = run_scratchference_subprocess(
                self.checkpoint_directory / self.pin["file"],
                prompts,
                self.sizes.decode_new_tokens,
                self.scratch / "headline_sf",
                placement=self.placement,
            )
        else:
            config, model = self.engine
            sf_result = measure_scratchference_headline(config, model, prompts, self.sizes.decode_new_tokens)
            # Release PyTorch model weights before llama.cpp loads onto the same GPUs.
            self.__dict__.pop("engine", None)
            del model
            gc.collect()
            if self.on_gpu:
                torch.cuda.empty_cache()

        self._headline_engines["scratchference_fp16"] = sf_result
        report.setdefault("headline", {}).setdefault("engines", {})["scratchference_fp16"] = sf_result
        self.record_speeds(
            report,
            decode=sf_result.get("decode_tokens_per_second"),
            decode_prefill=sf_result.get("prefill_tokens_per_second"),
        )
        print(f"scratchference decode: {sf_result.get('decode_tokens_per_second', 0):.2f} tok/s", flush=True)

    def headline_llamacpp(self, report: dict) -> None:
        from gpu_run.headline import (
            SubprocessLlamacppRunner,
            download_gguf,
            ensure_llamacpp_binaries,
            run_llamacpp_headline,
        )

        prompts = self._ensure_headline_prompts()
        runner = self._llamacpp_runner
        if runner is None:
            bench_bin, server_bin, env = ensure_llamacpp_binaries(self.scratch / "llamacpp", on_gpu=self.on_gpu)
            runner = SubprocessLlamacppRunner(bench_bin, server_bin, env, self.results.parent / "llamacpp-logs")

        gguf_resolver = self._gguf_resolver
        cleanup_gguf = False
        if gguf_resolver is None:
            gguf_resolver = lambda fname: download_gguf(self.scratch / "ggufs", fname)
            cleanup_gguf = True

        def record_partial(partial: dict[str, dict]) -> None:
            self._headline_engines.update(partial)
            report.setdefault("headline", {}).setdefault("engines", {}).update(partial)
            write_report(report, self.results)

        lcpp_results = run_llamacpp_headline(
            prompts,
            max_new_tokens=self.sizes.decode_new_tokens,
            on_gpu=self.on_gpu,
            bench_prompt_len=128 if self.on_gpu else 16,
            bench_gen_len=32 if self.on_gpu else 4,
            bench_reps=3 if self.on_gpu else 1,
            runner=runner,
            gguf_resolver=gguf_resolver,
            cleanup_gguf=cleanup_gguf,
            record=record_partial,
        )
        self._headline_engines.update(lcpp_results)
        for key, eng in lcpp_results.items():
            tps = eng.get("decode_tokens_per_second")
            tg = (eng.get("bench") or {}).get("tg", {}).get("tokens_per_second")
            print(f"{key}: prompt decode {tps or 0:.2f} tok/s, bench tg32 {tg or 0:.2f} tok/s", flush=True)

    def headline_report(self, report: dict) -> None:
        from gpu_run.headline import build_headline_data, measure_code_size, render_headline_html

        prompts = self._ensure_headline_prompts()
        if "scratchference_fp16" not in self._headline_engines:
            raise StageFailed("scratchference decode stage must complete before headline report")
        headline = build_headline_data(
            engines=self._headline_engines,
            prompt_ids_by_length=prompts,
            code_size=measure_code_size(ROOT / "src" / "scratchference"),
            sample_pending=False,
        )
        report["headline"] = headline
        write_report(report, self.results)
        html_path = self.results.parent / "headline.html"
        json_path = self.results.parent / "headline.json"
        html_path.write_text(render_headline_html(report), encoding="utf-8")
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {html_path.name} and {json_path.name}", flush=True)


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _ranked_conditions(study: dict) -> list[tuple[str, dict]]:
    return sorted(
        study.get("conditions", {}).items(),
        key=lambda item: (item[1]["tier_a_aggregate"]["token_weighted"]["mean_kld"], item[0]),
    )


def _render_baseline_section(study: dict) -> list[str]:
    baseline = study.get("baseline", {})
    if not baseline:
        return []
    tier_a = study.get("tier_a_passages", [])
    tier_b = study.get("tier_b_passage")
    ordered = [(p, "Tier A") for p in tier_a if p in baseline]
    if tier_b and tier_b in baseline:
        ordered.append((tier_b, "Tier B"))
    for p in baseline:
        if p not in tier_a and p != tier_b:
            ordered.append((p, "Other"))
    rows = []
    for name, tier in ordered:
        b = baseline[name]
        rows.append(
            [
                f"`{name}`",
                tier,
                str(b["tokens"]),
                str(b["from_position"]),
                str(b["predicted_tokens"]),
                f"{b['perplexity']:.4g}",
                f"{b['perplexity_all_positions']:.4g}",
                f"{b['seconds']:.2f}",
                f"{b['tokens_per_second']:.3g}",
            ]
        )
    return [
        "## Baseline Perplexity",
        "",
        *_md_table(
            ["Passage", "Tier", "Tokens", "From Pos", "Predicted", "Perplexity", "All-Pos PPL", "Seconds", "Tok/s"],
            rows,
        ),
        "",
    ]


def _render_ranking_section(study: dict, ranked: list[tuple[str, dict]]) -> list[str]:
    if not ranked:
        return []
    tier_a = study.get("tier_a_passages", [])
    tier_b = study.get("tier_b_passage", "perplexity_long")
    tier_a_metrics = {name: entry["tier_a_aggregate"]["token_weighted"] for name, entry in ranked}
    top1_ranks = {
        name: rank
        for rank, name in enumerate(sorted(tier_a_metrics, key=lambda name: -tier_a_metrics[name]["top1_agreement"]), 1)
    }
    ppl_ranks = {
        name: rank
        for rank, name in enumerate(sorted(tier_a_metrics, key=lambda name: tier_a_metrics[name]["perplexity_delta"]), 1)
    }
    rows = []
    for rank, (name, entry) in enumerate(ranked, start=1):
        passages = entry["passages"]
        tw = tier_a_metrics[name]
        tier_a_entries = [passages[p] for p in tier_a if p in passages]
        p99 = max(r["kld"]["p99"] for r in tier_a_entries)

        tb = passages.get(tier_b)
        tb_kld = f"{tb['kld']['mean']:.4g}" if tb is not None else "—"
        tb_top1 = f"{tb['top1_agreement']:.3f}" if tb is not None else "—"
        tb_ppl = f"{tb['perplexity_delta']:+.3g} ({tb['perplexity_delta_pct']:+.2f}%)" if tb is not None else "—"

        rows.append(
            [
                str(rank),
                f"`{name}`",
                entry["track"],
                entry["category"],
                entry["savings_note"],
                f"{tw['mean_kld']:.4g}",
                f"{p99:.4g}",
                f"{tw['top1_agreement']:.3f} (#{top1_ranks[name]})",
                f"{tw['perplexity_delta']:+.3g} ({tw['perplexity_delta_pct']:+.2f}%, #{ppl_ranks[name]})",
                tb_kld,
                tb_top1,
                tb_ppl,
            ]
        )
    long_from = study.get("sizes", {}).get("long_context_from", Config.log_scaling_n_floor)
    headers = [
        "KLD Rank",
        "Condition",
        "Track",
        "Category",
        "Savings",
        "Tier A KLD (mean)",
        "Tier A KLD (p99)",
        "Tier A Top-1",
        "Tier A PPL Delta",
        "Tier B KLD",
        "Tier B Top-1",
        "Tier B PPL Delta",
    ]
    note = (
        f"_Tier A ranks use predicted-token-weighted means across {len(tier_a)} passages. "
        f"The p99 column shows the largest per-passage p99. Savings describe separate theoretical costs. "
        f"Tier B evaluates `{tier_b}` from position {long_from:,}._"
    )
    return ["## Condition Ranking (Tier A & Tier B)", "", *_md_table(headers, rows), "", note, ""]


def _render_domain_section(study: dict, ranked: list[tuple[str, dict]]) -> list[str]:
    tier_a = study.get("tier_a_passages", [])
    if not ranked or not tier_a:
        return []
    rows = []
    for name, entry in ranked:
        passages = entry["passages"]
        cells = [f"`{name}`"]
        for passage in tier_a:
            r = passages.get(passage)
            if r is None:
                cells.append("—")
            else:
                ci = r["ci_95"]["mean_kld"]
                cells.append(
                    f"{r['kld']['mean']:.4g} [{ci['low']:.4g}, {ci['high']:.4g}] / "
                    f"{r['top1_agreement']:.3f} / {r['perplexity_delta']:+.3g}"
                )
        rows.append(cells)
    return [
        "## Per-Domain Tier A Breakdown",
        "",
        "_Each cell shows mean KLD [95% CI] / top-1 agreement / perplexity delta._",
        "",
        *_md_table(["Condition", *tier_a], rows),
        "",
    ]


def _render_telemetry_section(telemetry: dict[str, dict]) -> list[str]:
    if not telemetry:
        return []
    lines = ["## Diagnostic Telemetry Summary (Baseline)", ""]

    # 1. Cross-pass MoE routing overlap & union size per passage
    routing_rows = []
    for passage, telem in telemetry.items():
        overall = telem.get("moe_routing", {}).get("overall", {})
        pw = overall.get("pairwise", {})
        mo = overall.get("mass_overlap", {})
        us = overall.get("union_size", {})
        if not pw:
            continue
        jaccard = " / ".join(f"{pw[p]['jaccard']['mean']:.3f}" for p in ("0_1", "1_2", "0_2") if p in pw)
        recall = " / ".join(f"{pw[p]['recall']['mean']:.3f}" for p in ("0_1", "1_2", "0_2") if p in pw)
        mass = " / ".join(
            f"{mo[k]['mean']:.3f}" for k in ("p1_by_p0", "p2_by_p0", "p2_by_p1") if k in mo
        )
        union_str = f"{us.get('mean', 0.0):.2f} / {us.get('p50', 0.0):.1f} / {us.get('p95', 0.0):.1f}"
        routing_rows.append([f"`{passage}`", str(telem.get("tokens", 0)), jaccard, recall, mass, union_str])
    if routing_rows:
        lines += [
            "### Cross-Pass MoE Routing Overlap & Union Size",
            "",
            *_md_table(
                [
                    "Passage",
                    "Tokens",
                    "Jaccard (0-1 / 1-2 / 0-2)",
                    "Recall (0-1 / 1-2 / 0-2)",
                    "Mass Overlap (p1<-p0 / p2<-p0 / p2<-p1)",
                    "Union Size (mean / p50 / p95)",
                ],
                routing_rows,
            ),
            "",
        ]

    # 2. Message-gate activations (token-weighted across baseline passages)
    gate_accum: dict[tuple[str, str], dict[str, float]] = {}
    for telem in telemetry.values():
        weight = max(float(telem.get("tokens", 0)), 1.0)
        for pass_id, channels in telem.get("message_gates", {}).get("by_channel", {}).items():
            for channel, stats in channels.items():
                acc = gate_accum.setdefault(
                    (pass_id, channel),
                    {"w": 0.0, "f_abs": 0.0, "f_p95": 0.0, "g_abs": 0.0, "g_p95": 0.0, "cos": 0.0, "ratio": 0.0},
                )
                acc["w"] += weight
                acc["f_abs"] += stats["forget"]["mean_abs"] * weight
                acc["f_p95"] += stats["forget"]["p95_abs"] * weight
                acc["g_abs"] += stats["gain"]["mean_abs"] * weight
                acc["g_p95"] += stats["gain"]["p95_abs"] * weight
                acc["cos"] += stats["x_message_cosine"]["mean"] * weight
                acc["ratio"] += stats["relative_update_ratio"]["mean"] * weight
    if gate_accum:
        gate_rows = []
        for (pass_id, channel), acc in sorted(gate_accum.items(), key=lambda item: (int(item[0][0]), item[0][1])):
            w = acc["w"]
            gate_rows.append(
                [
                    f"pass {int(pass_id) + 1}",
                    f"`{channel}`",
                    f"{acc['f_abs'] / w:.4f}",
                    f"{acc['f_p95'] / w:.4f}",
                    f"{acc['g_abs'] / w:.4f}",
                    f"{acc['g_p95'] / w:.4f}",
                    f"{acc['cos'] / w:.4f}",
                    f"{acc['ratio'] / w:.4f}",
                ]
            )
        lines += [
            "### Message-Gate Activations",
            "",
            *_md_table(
                [
                    "Pass",
                    "Channel",
                    "abs(forget) mean",
                    "abs(forget) mean passage p95",
                    "abs(gain) mean",
                    "abs(gain) mean passage p95",
                    "cos(x, message)",
                    "rel update ratio",
                ],
                gate_rows,
            ),
            "",
        ]

    # 3. Cross-pass K/V similarity (local vs global loop physical layers)
    kv_accum: dict[tuple[str, str], dict[str, float]] = {}
    for telem in telemetry.values():
        weight = max(float(telem.get("tokens", 0)), 1.0)
        by_type = telem.get("kv_similarity", {}).get("by_layer_type", {})
        for layer_type in ("local", "global"):
            for pair, pair_stats in by_type.get(layer_type, {}).items():
                acc = kv_accum.setdefault(
                    (layer_type, pair), {"w": 0.0, "k_cos": 0.0, "k_l2": 0.0, "v_cos": 0.0, "v_l2": 0.0}
                )
                acc["w"] += weight
                acc["k_cos"] += pair_stats["k"]["cosine"]["mean"] * weight
                acc["k_l2"] += pair_stats["k"]["relative_l2"]["mean"] * weight
                acc["v_cos"] += pair_stats["v"]["cosine"]["mean"] * weight
                acc["v_l2"] += pair_stats["v"]["relative_l2"]["mean"] * weight
    if kv_accum:
        kv_rows = []
        for layer_type in ("local", "global"):
            for pair in ("0_1", "1_2", "0_2"):
                acc = kv_accum.get((layer_type, pair))
                if not acc:
                    continue
                w = acc["w"]
                kv_rows.append(
                    [
                        layer_type,
                        pair,
                        f"{acc['k_cos'] / w:.4f}",
                        f"{acc['k_l2'] / w:.4f}",
                        f"{acc['v_cos'] / w:.4f}",
                        f"{acc['v_l2'] / w:.4f}",
                    ]
                )
        if kv_rows:
            lines += [
                "### Cross-Pass K/V Similarity (Local vs Global Loop Physical Layers)",
                "",
                *_md_table(["Layer Type", "Pass Pair", "K Cosine", "K Rel L2", "V Cosine", "V Rel L2"], kv_rows),
                "",
            ]

    # 4. Block attention-residual weights (averaged over loop physical layers and token-weighted over passages)
    res_accum: dict[tuple[str, str], dict[str, float]] = {}
    for telem in telemetry.values():
        weight = max(float(telem.get("tokens", 0)), 1.0)
        layers = telem.get("attention_residuals", {}).get("layers", {})
        per_pass_query: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
        for passes in layers.values():
            for pass_id, queries in passes.items():
                for qname, sources in queries.items():
                    prelude_w = float(sources.get("block_0", 0.0))
                    loop_blocks_w = sum(
                        float(val) for key, val in sources.items() if key.startswith("block_") and key != "block_0"
                    )
                    partial_w = float(sources.get("partial", 0.0))
                    per_pass_query.setdefault((pass_id, qname), []).append((prelude_w, loop_blocks_w, partial_w))
        for key, vals in per_pass_query.items():
            n = len(vals)
            acc = res_accum.setdefault(key, {"w": 0.0, "block_0": 0.0, "loop_blocks": 0.0, "partial": 0.0})
            acc["w"] += weight
            acc["block_0"] += (sum(v[0] for v in vals) / n) * weight
            acc["loop_blocks"] += (sum(v[1] for v in vals) / n) * weight
            acc["partial"] += (sum(v[2] for v in vals) / n) * weight
    if res_accum:
        res_rows = []
        for (pass_id, qname), acc in sorted(res_accum.items(), key=lambda item: (int(item[0][0]), item[0][1])):
            w = acc["w"]
            res_rows.append(
                [
                    f"pass {int(pass_id) + 1}",
                    f"`{qname}`",
                    f"{acc['block_0'] / w:.4f}",
                    f"{acc['loop_blocks'] / w:.4f}",
                    f"{acc['partial'] / w:.4f}",
                ]
            )
        lines += [
            "### Block Attention-Residual Weights (Loop Physical Layers)",
            "",
            *_md_table(["Pass", "Query", "Prelude (block_0)", "Loop Blocks (block_1+)", "Partial"], res_rows),
            "",
        ]

    return lines


def render_study_summary(report: dict) -> str:
    """Render a readable Markdown report from a completed study `report`."""
    study = report["study"]
    lines = [f"# Study Summary: {study.get('name', 'unknown')}", ""]
    if "run_id" in report:
        lines.append(f"- Run ID: `{report['run_id']}`")
    if "commit" in report:
        lines.append(f"- Commit: `{report['commit']}`")
    lines.append(f"- Device: `{study.get('device')}` (`{study.get('compute_dtype')}`)")
    sizes = study.get("sizes", {})
    lines.append(
        f"- Slice sizes: short_passage={sizes.get('short_passage')}, "
        f"long_passage={sizes.get('long_passage')}, long_context_from={sizes.get('long_context_from')}"
    )
    lines.append("")

    ranked = _ranked_conditions(study)
    lines += _render_baseline_section(study)
    lines += _render_ranking_section(study, ranked)
    lines += _render_domain_section(study, ranked)
    lines += _render_telemetry_section(study.get("telemetry", {}))
    return "\n".join(lines).rstrip() + "\n"


def _serialize_interventions(interventions) -> dict:
    return {
        "kv_share_source": [list(pair) for pair in interventions.kv_share_source],
        "kv_share_scope": interventions.kv_share_scope,
        "bypass_message_gates": sorted(interventions.bypass_message_gates),
        "loop_block_residual": interventions.loop_block_residual,
        "loop_top_k": list(interventions.loop_top_k) if interventions.loop_top_k is not None else None,
        "route_reuse_source": [list(pair) for pair in interventions.route_reuse_source],
    }


def check_configs_agree(config, reference_config) -> None:
    """The engine runs the real checkpoint with its defaults, which must be what the checkpoint's config says."""
    differing = {}
    for field in dataclasses.fields(config):
        expected = getattr(reference_config, field.name, None)
        if expected is not None and expected != getattr(config, field.name):
            differing[field.name] = (getattr(config, field.name), expected)
    global_layers = tuple(i for i, kind in enumerate(reference_config.layer_types) if kind == "hybrid")
    if global_layers != config.global_layers:
        differing["global_layers"] = (config.global_layers, global_layers)
    if differing:
        raise StageFailed(f"the engine's config differs from the checkpoint's (engine, checkpoint): {differing}")


def load_tolerances():
    """`tests/tolerances.py`, where every tolerance and accepted baseline lives."""
    spec = importlib.util.spec_from_file_location("tolerances", TOLERANCES)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True, help="the report, a JSON file")
    parser.add_argument("--scratch", type=Path, required=True, help="a directory on temporary disk")
    parser.add_argument("--device", choices=["cuda", "cpu"], required=True)
    parser.add_argument(
        "--study",
        choices=["loop", "moe", "all", "selfdraft", "decode", "headline", "profile"],
        default=None,
    )
    arguments = parser.parse_args()
    job = Job(arguments.scratch, arguments.device, arguments.results, study=arguments.study)
    if not run_stages(job.stages(), arguments.results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
