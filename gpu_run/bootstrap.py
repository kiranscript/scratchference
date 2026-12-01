"""The script Kaggle runs. It gets the uploaded working copy ready and hands over to `gpu_run.job` inside it.

Kaggle gets this one file, so it uses the standard library only. The local command fills in `SETTINGS`. Free disk space
and internet access are checked here, before anything is installed; the job checks the rest.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

SETTINGS: dict = {}

# What `working_copy.pack` writes. Not named .tar.gz, which Kaggle would unpack.
ARCHIVE_NAME = "working-copy.bin"
INPUTS = Path("/kaggle/input")
# Fetched back to the local command. Only small files go here: it holds 20 GB.
RESULTS = Path("/kaggle/working")
# Temporary disk, for the checkpoint and every cache.
TEMP = Path("/kaggle/temp")
# The checkpoint is 19.5 GB, and torch with CUDA with its download cache takes most of the rest.
REQUIRED_FREE_GB = 35
INTERNET_URLS = [
    "https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini",
    "https://pypi.org/simple/uv/",
    "https://download.pytorch.org/whl/cu126/torch/",
]
UV_VERSION = "0.12.3"
# The project's install command, with the torch built for the GPU in place of the CPU-only one.
INSTALL = ["sync", "--locked", "--no-group", "cpu", "--group", "gpu"]


class SetupFailed(Exception):
    """Something the job needs is missing. The message names what to fix."""


def check_free_disk(directory: Path, required_gb: float) -> float:
    free_gb = shutil.disk_usage(directory).free / 1e9
    if free_gb < required_gb:
        raise SetupFailed(f"{directory} has {free_gb:.1f} GB free, and the run needs {required_gb:g} GB free")
    return free_gb


def check_internet(urls: list[str]) -> None:
    for url in urls:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "gpu-run"})
        try:
            urllib.request.urlopen(request, timeout=20).close()
        except (urllib.error.URLError, OSError) as error:
            raise SetupFailed(
                f"no internet access from the job ({url}: {error}). The notebook needs internet enabled, which needs a "
                "phone-verified Kaggle account (https://www.kaggle.com/settings)."
            ) from error


def unpack_working_copy(inputs: Path, project: Path, run_id: str) -> Path:
    archives = sorted(inputs.rglob(ARCHIVE_NAME))
    if len(archives) != 1:
        raise SetupFailed(f"expected one {ARCHIVE_NAME} under {inputs}, found {len(archives)}: is the dataset attached?")
    with tarfile.open(archives[0]) as tar:
        tar.extractall(project, filter="data")
    uploaded = (project / "RUN_ID").read_text()
    if uploaded != run_id:
        raise SetupFailed(f"the attached dataset holds run {uploaded}'s working copy, not run {run_id}'s: start again")
    return project


def job_environment(temp: Path) -> dict[str, str]:
    """The environment for uv and the job: nothing from the image's Python, and every cache on temporary disk."""
    dropped = ("UV_", "PYTHONPATH", "VIRTUAL_ENV")
    environment = {name: value for name, value in os.environ.items() if not name.startswith(dropped)}
    return environment | {
        "UV_CACHE_DIR": str(temp / "uv-cache"),
        "UV_PROJECT_ENVIRONMENT": str(temp / "venv"),
        "UV_PYTHON_INSTALL_DIR": str(temp / "uv-python"),
        "UV_NO_PROGRESS": "1",
        "HF_HOME": str(temp / "huggingface"),
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONUNBUFFERED": "1",
    }


def run_logged(command: list[str], log: Path, **kwargs) -> int:
    """Run a command, with its output both in Kaggle's log and in the `log` that is fetched back."""
    print("$", " ".join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kwargs)
    with log.open("a") as file:
        file.write(f"$ {' '.join(command)}\n")
        for line in process.stdout:
            print(line, end="", flush=True)
            file.write(line)
            file.flush()
    return process.wait()


def job_command(settings: dict, results: Path, temp: Path) -> list[str]:
    command = [
        "run",
        "--no-sync",
        "python",
        "-m",
        "gpu_run.job",
        "--results",
        str(results),
        "--scratch",
        str(temp),
        "--device",
        settings["device"],
    ]
    if settings.get("study"):
        command += ["--study", settings["study"]]
    return command


def main(settings: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    results, log = RESULTS / "results.json", RESULTS / "run.log"
    report = {**settings, "status": "running", "stages": []}
    stage, started = "disk preflight", time.monotonic()

    def finish(status: str, **record) -> None:
        nonlocal started
        seconds = round(time.monotonic() - started, 1)
        report["stages"].append({"name": stage, "status": status, "seconds": seconds, **record})
        results.write_text(json.dumps(report, indent=2))
        started = time.monotonic()

    def checked(command: list[str], **kwargs) -> None:
        if run_logged(command, log, **kwargs) != 0:
            raise SetupFailed(f"`{' '.join(command[1:])}` failed: see {log.name}")

    try:
        TEMP.mkdir(parents=True, exist_ok=True)
        finish("passed", free_gb=round(check_free_disk(TEMP, REQUIRED_FREE_GB), 1))
        stage = "internet preflight"
        check_internet(INTERNET_URLS)
        finish("passed")
        stage = "install"
        project = unpack_working_copy(INPUTS, TEMP / "project", settings["run_id"])
        environment = job_environment(TEMP)
        checked([sys.executable, "-m", "pip", "install", "--quiet", f"uv=={UV_VERSION}"])
        uv = [sys.executable, "-m", "uv"]
        checked(uv + INSTALL, cwd=project, env=environment)
        finish("passed")
    except Exception as error:
        traceback.print_exc()
        message = str(error) if isinstance(error, SetupFailed) else f"{type(error).__name__}: {error}"
        report.update(status="failed", failed_stage=stage, message=message)
        finish("failed", message=message)
        sys.exit(f"{stage} failed: {message}")

    # The job takes the report over and adds its own stages to it.
    code = run_logged(uv + job_command(settings, results, TEMP), log, cwd=project, env=environment)
    report = json.loads(results.read_text())
    if code != 0 and report["status"] == "running":
        # It died without saying why, most likely for lack of memory.
        report.update(status="failed", failed_stage="job", message=f"the job exited with code {code}: see {log.name}")
        results.write_text(json.dumps(report, indent=2))
    if report["status"] != "passed":
        sys.exit(f"{report.get('failed_stage')} failed: {report.get('message')}")


if __name__ == "__main__":
    main(SETTINGS)
