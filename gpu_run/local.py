"""The local half of the GPU run: upload the working copy, push the job, wait for it and fetch what it measured.

Everything goes through the `kaggle` command-line tool, which finds the API token in its usual place: this code never
reads it. The dataset and the kernel are private, in the token owner's account, and are the only things touched there.
"""

import json
import re
import secrets
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gpu_run import bootstrap
from gpu_run.working_copy import pack

DATASET = "scratchference-working-copy"
# Kaggle derives a kernel's name from its title, so the two must say the same.
KERNEL, KERNEL_TITLE = "scratchference-gpu-run", "scratchference gpu run"
ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's name for GPU T4×2
RESULTS_DIRECTORY = "gpu-runs"
# Whole runs have taken 2.1 and 2.6 h, and one whose transcript prompts all run to their limits takes about 3.1 h. With
# less quota left than this, it could be cut off.
MINIMUM_GPU_HOURS = 3.5
STUDY_MINIMUM_GPU_HOURS: dict[str, float] = {
    "loop": 2.5,
    "moe": 2.0,
    "all": 4.0,
    "selfdraft": 1.0,
    "decode": 0.5,
    "headline": 1.0,  # with layer parity and perplexity, about half an hour of stages
    "profile": 0.25,
}
DATASET_MINUTES = 15
# How long the job may wait for a machine, on top of the time it may run.
QUEUE_HOURS = 1.0
FAILED_POLLS_ALLOWED = 10


def _validate_study(study: str | None) -> None:
    if study is not None and study not in STUDY_MINIMUM_GPU_HOURS:
        raise ValueError(
            f"study must be None, 'loop', 'moe', 'all', 'selfdraft', 'decode', 'headline' or 'profile', not {study!r}"
        )


class GPURunError(Exception):
    """The run can't go on. The message names what to fix."""


@dataclass
class Options:
    root: Path  # the repo, whose working copy is uploaded and where the results land
    device: str = "cuda"  # "cpu" rehearses the job on a machine without a GPU, which uses no GPU quota
    timeout_hours: float = 5.0  # Kaggle stops the job after this long
    poll_seconds: float = 30
    kaggle: tuple[str, ...] = ("kaggle",)
    study: str | None = None  # None: default validation; "loop"/"moe"/"all" (#25), "selfdraft" (#40), "decode" (#34), or "headline" (#39)

    def __post_init__(self) -> None:
        _validate_study(self.study)


class Kaggle:
    def __init__(self, command: tuple[str, ...]):
        self.command = command

    def __call__(self, *args: str) -> str:
        try:
            process = subprocess.run([*self.command, *args], capture_output=True, text=True, timeout=900)
        except FileNotFoundError as error:
            raise GPURunError("the `kaggle` tool isn't installed: run `uv tool install kaggle`") from error
        except subprocess.TimeoutExpired as error:
            raise GPURunError(f"`kaggle {args[0]} {args[1]}` didn't finish: check the network and try again") from error
        output = process.stdout + process.stderr
        refused = "Authentication required" in output or "401 Client Error" in output
        if process.returncode != 0 and refused:
            raise GPURunError(
                "the Kaggle token is missing or was refused: run `kaggle auth login`, or save an API token from "
                "https://www.kaggle.com/settings/api to ~/.kaggle/access_token"
            )
        if process.returncode != 0:
            raise GPURunError(f"`kaggle {' '.join(args[:2])}` failed:\n{output.strip()[-2000:]}")
        return output


def start_gpu_run(options: Options, log=print) -> Path:
    """Run the GPU run on the working copy, from the upload to the fetched results. Returns the report's path.

    Raises `GPURunError` if the run can't start, or if one of its stages failed.
    """
    _validate_study(options.study)
    kaggle = Kaggle(options.kaggle)
    user = username(kaggle)
    timeout_hours = options.timeout_hours
    if options.device == "cuda":
        minimum_hours = STUDY_MINIMUM_GPU_HOURS[options.study] if options.study is not None else MINIMUM_GPU_HOURS
        timeout_hours = min(timeout_hours, gpu_hours_left(kaggle, minimum_hours))
        log(f"the job may use up to {timeout_hours:.2f} h of GPU quota")

    settings = run_settings(options)
    run_id = settings["run_id"]
    results = options.root / RESULTS_DIRECTORY / run_id
    with tempfile.TemporaryDirectory() as temporary:
        upload(kaggle, options, Path(temporary) / "dataset", f"{user}/{DATASET}", run_id, log)
        reference = push(kaggle, Path(temporary) / "kernel", user, settings, timeout_hours)
    log(f"pushed https://www.kaggle.com/code/{user}/{KERNEL} as {reference}")
    status = wait(kaggle, reference, timeout_hours + QUEUE_HOURS, options.poll_seconds, log)
    report_path = fetch(kaggle, reference, results, run_id, status)
    if options.study == "headline" and options.device == "cuda":
        _publish_headline_docs(options.root, report_path, results)
    return report_path


def _publish_headline_docs(root: Path, report_path: Path, results_dir: Path) -> None:
    """Copy a completed GPU headline JSON and HTML report under `docs/headline/` for committing."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report.get("headline"), dict):
        return
    from gpu_run.headline import render_headline_html

    docs_dir = root / "docs" / "headline"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fetched_html = results_dir / "headline.html"
    html_text = fetched_html.read_text(encoding="utf-8") if fetched_html.exists() else render_headline_html(report)
    (docs_dir / "index.html").write_text(html_text, encoding="utf-8")


def username(kaggle: Kaggle) -> str:
    found = re.search(r"^- username: (\S+)$", kaggle("config", "view"), re.MULTILINE)
    if found is None or found[1] == "None":
        raise GPURunError("the Kaggle tool doesn't know whose account this is: run `kaggle auth login`")
    return found[1]


def gpu_hours_left(kaggle: Kaggle, minimum_hours: float = MINIMUM_GPU_HOURS) -> float:
    output = kaggle("quota", "--format", "json")
    try:
        quotas = json.loads(output[output.index("[") : output.rindex("]") + 1])
        [gpu] = [quota for quota in quotas if quota["resource"] == "GPU"]
        hours = float(gpu["remaining"].removesuffix("h"))
    except (ValueError, KeyError) as error:
        raise GPURunError(f"couldn't read the GPU quota from `kaggle quota`:\n{output.strip()}") from error
    if hours < minimum_hours:
        raise GPURunError(
            f"not enough GPU quota: {hours:.2f} h is left and a run needs {minimum_hours} h. It refreshes at "
            f"{gpu.get('refreshAt')}."
        )
    return hours


def run_settings(options: Options) -> dict:
    """What identifies a run: when it started and which code it is of."""
    _validate_study(options.study)

    def git(*args: str) -> str:
        process = subprocess.run(["git", "-C", str(options.root), *args], capture_output=True, text=True, check=True)
        return process.stdout.strip()

    now = datetime.now(UTC)
    settings = {
        "run_id": f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}",
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(git("status", "--porcelain")),
        "device": options.device,
    }
    if options.study is not None:
        settings["study"] = options.study
    return settings


def upload(kaggle: Kaggle, options: Options, folder: Path, dataset: str, run_id: str, log) -> None:
    """Upload the working copy as a new version of the private `dataset`, and wait until Kaggle has it ready."""
    folder.mkdir()
    try:
        files = pack(options.root, folder / bootstrap.ARCHIVE_NAME, run_id)
    except ValueError as error:
        raise GPURunError(str(error)) from error
    # `datasets create` makes a private dataset unless told otherwise.
    metadata = {"id": dataset, "title": DATASET.replace("-", " "), "licenses": [{"name": "other"}]}
    (folder / "dataset-metadata.json").write_text(json.dumps(metadata))

    def status() -> dict:
        output = kaggle("datasets", "status", dataset, "--format", "json")
        return json.loads(output[output.index("{") : output.rindex("}") + 1])

    try:
        previous = status()["current_version_number"]
    except GPURunError:
        previous = 0  # Kaggle refuses to say anything about a dataset that doesn't exist
    log(f"uploading {len(files)} files to the private dataset {dataset}")
    if previous:
        output = kaggle("datasets", "version", "-p", str(folder), "-m", f"run {run_id}")
    else:
        output = kaggle("datasets", "create", "-p", str(folder))
    if "is being created" not in output:
        raise GPURunError(f"Kaggle didn't take the upload:\n{output.strip()}")

    deadline = time.monotonic() + DATASET_MINUTES * 60
    while True:
        try:
            current = status()
        except GPURunError:
            current = {}  # a new dataset takes a moment to appear
        if current.get("status") == "ready" and current.get("current_version_number", 0) > previous:
            return
        if current.get("status") == "error" or time.monotonic() > deadline:
            raise GPURunError(f"the dataset {dataset} didn't become ready (last answer: {current}): start the run again")
        time.sleep(options.poll_seconds)


def push(kaggle: Kaggle, folder: Path, user: str, settings: dict, timeout_hours: float) -> str:
    """Push the job as a private kernel, which starts it. Returns the reference of the version pushed."""
    folder.mkdir()
    source = Path(bootstrap.__file__).read_text()
    assert source.count("\nSETTINGS: dict = {}\n") == 1
    source = source.replace("\nSETTINGS: dict = {}\n", f"\nSETTINGS: dict = {settings!r}\n")
    (folder / "job.py").write_text(source)
    on_gpu = settings["device"] == "cuda"
    metadata = {
        "id": f"{user}/{KERNEL}",
        "title": KERNEL_TITLE,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        # Both are off unless asked for.
        "enable_gpu": on_gpu,
        "enable_internet": True,
        "dataset_sources": [f"{user}/{DATASET}"],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    accelerator = ["--accelerator", ACCELERATOR] if on_gpu else []
    output = kaggle("kernels", "push", "-p", str(folder), "-t", str(round(timeout_hours * 3600)), *accelerator)

    pushed = re.search(r"Kernel version (\d+) successfully pushed", output)
    if pushed and "not valid dataset sources" not in output:
        return f"{user}/{KERNEL}/{pushed[1]}"
    reason = output.strip()
    if "phone" in reason.lower():
        raise GPURunError(f"Kaggle wants a phone-verified account (https://www.kaggle.com/settings):\n{reason}")
    if "quota" in reason.lower():
        raise GPURunError(f"Kaggle refused the job for lack of GPU quota (see `kaggle quota`):\n{reason}")
    raise GPURunError(f"Kaggle didn't take the job:\n{reason}")


def wait(kaggle: Kaggle, reference: str, hours: float, poll_seconds: float, log) -> str:
    """Wait until the kernel has stopped, and return the status it stopped with."""
    deadline = time.monotonic() + hours * 3600
    started = time.monotonic()
    last, failures = None, 0
    while time.monotonic() < deadline:
        try:
            output = kaggle("kernels", "status", reference)
            found = re.search(r'has status "(?:\w+\.)?(\w+)"', output)
            if found is None:
                raise GPURunError(f"unexpected status:\n{output.strip()}")
            failures = 0
        except GPURunError:
            failures += 1
            if failures >= FAILED_POLLS_ALLOWED:
                raise
        else:
            status = found[1].upper()
            if status != last:
                log(f"[{(time.monotonic() - started) / 60:5.1f} min] {status.lower()}")
                last = status
            if status == "COMPLETE" or "ERROR" in status or "CANCEL" in status:
                return status
        time.sleep(poll_seconds)
    raise GPURunError(f"{reference} is still {last} after {hours:.1f} h: stop it on the Kaggle website if it is stuck")


def fetch(kaggle: Kaggle, reference: str, results: Path, run_id: str, status: str) -> Path:
    """Fetch the job's report and logs into `results`, and fail unless every stage passed."""
    results.mkdir(parents=True)
    report_path = results / "results.json"
    try:
        kaggle("kernels", "output", reference, "-p", str(results))
    except GPURunError as error:
        (results / "fetch-error.log").write_text(str(error))
    if not report_path.exists():
        (results / "kernel.log").write_text(kaggle("kernels", "logs", reference))
        raise GPURunError(f"the job ended with status {status} and left no results: see {results / 'kernel.log'}")
    report = json.loads(report_path.read_text())
    if report.get("run_id") != run_id:
        raise GPURunError(f"the fetched report is of run {report.get('run_id')}, not of run {run_id}: see {results}")
    if report["status"] == "failed":
        raise GPURunError(f"the {report['failed_stage']} stage failed: {report['message']}\nLogs are in {results}")
    if report["status"] != "passed" or status != "COMPLETE":
        raise GPURunError(f"the job was stopped (status {status}) before its stages finished: see {results}")
    return report_path
