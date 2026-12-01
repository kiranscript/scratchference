"""The job, inside the installed project on Kaggle: its stages in order, stopping at the first failure.

`bootstrap.py` has already checked disk space and internet access, installed the project and begun the report. The
report is rewritten after every stage, and whenever a speed is measured, so that it says how far a run got however it
ends.
"""

import argparse
import dataclasses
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


# The CPU rehearsal runs every stage on a little text: in FP32 on a CPU, the whole of it would take days.
REHEARSAL = Sizes(short_passage=64, long_passage=96, long_context_from=64, context=128, max_new_tokens=4)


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
    results.write_text(json.dumps(report, indent=2))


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

    def __init__(self, scratch: Path, device: str, results: Path, sizes: Sizes | None = None):
        self.device = device
        self.on_gpu = device == "cuda"
        self.checkpoint_directory = scratch / "checkpoint"
        # The report. The transcript goes beside it, so that it is fetched with it.
        self.results = results
        self.sizes = sizes or (Sizes() if self.on_gpu else REHEARSAL)
        self.pin = json.loads(CHECKPOINT_PIN.read_text())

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
        environment = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda}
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
        if free_gb < REQUIRED_FREE_GB:
            raise StageFailed(f"{free_gb:.1f} GB of disk is free after installing, and {REQUIRED_FREE_GB} GB is needed")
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
            measured[name] = {"passage": passage.name} | measure_perplexity(config, model, token_ids, from_position)
            self.record_speeds(report, **{f"prefill_perplexity_{name}": measured[name]["tokens_per_second"]})
            print(f"{name}: perplexity {measured[name]['perplexity']:.4g}", flush=True)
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
    arguments = parser.parse_args()
    job = Job(arguments.scratch, arguments.device, arguments.results)
    if not run_stages(job.stages(), arguments.results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
