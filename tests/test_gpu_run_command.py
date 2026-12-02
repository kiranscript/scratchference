"""The GPU run's local command, with a stand-in for the `kaggle` command-line tool and no network."""

import json
import subprocess
import sys
import tarfile
import textwrap

import pytest

from gpu_run.__main__ import summary
from gpu_run.local import GPURunError, Options, start_gpu_run
from gpu_run.working_copy import pack

# The outputs are shaped like those of Kaggle CLI 2.2.5. `state` says what this stand-in should do.
FAKE_KAGGLE = """
import json, pathlib, shutil, sys, tarfile

here = pathlib.Path(__file__).parent
state = json.loads((here / "state.json").read_text())
args = sys.argv[1:]
with (here / "calls.jsonl").open("a") as calls:
    calls.write(json.dumps(args) + "\\n")

def option(flag):
    return pathlib.Path(args[args.index(flag) + 1])

if state.get("no_token"):
    print("Authentication required to call the Kaggle API.")
    sys.exit(1)
if args[:2] == ["config", "view"]:
    print("Configuration values from /somewhere\\n- username: someone")
elif args[0] == "quota":
    print(json.dumps([{"resource": "GPU", "remaining": state.get("gpu_hours", "29.99h"), "refreshAt": "Saturday"}]))
elif args[:2] == ["datasets", "status"]:
    if not (here / "version").exists():
        print("403 Client Error: Forbidden", file=sys.stderr)
        sys.exit(1)
    print(json.dumps({"status": "ready", "current_version_number": int((here / "version").read_text())}))
elif args[:2] in (["datasets", "create"], ["datasets", "version"]):
    shutil.copy(option("-p") / "working-copy.bin", here / "uploaded.tar.gz")
    shutil.copy(option("-p") / "dataset-metadata.json", here / "dataset-metadata.json")
    version = int((here / "version").read_text()) if (here / "version").exists() else 0
    (here / "version").write_text(str(version + 1))
    print("Your private Dataset is being created." if args[1] == "create" else "Dataset version is being created.")
elif args[:2] == ["kernels", "push"]:
    if "push_error" in state:
        print("Kernel push error: " + state["push_error"])
    else:
        shutil.copytree(option("-p"), here / "pushed", dirs_exist_ok=True)
        print("Kernel version 3 successfully pushed.  Please check progress at https://example.invalid")
elif args[:2] == ["kernels", "status"]:
    print('%s has status "KernelWorkerStatus.%s"' % (args[2], state.get("kernel_status", "COMPLETE")))
elif args[:2] == ["kernels", "output"]:
    if "report" in state:
        with tarfile.open(here / "uploaded.tar.gz") as tar:
            run_id = tar.extractfile("RUN_ID").read().decode()
        report = {"run_id": run_id} | state["report"]
        (option("-p") / "results.json").write_text(json.dumps(report))
elif args[:2] == ["kernels", "logs"]:
    print("the kernel's log")
else:
    sys.exit("unexpected arguments " + repr(args))
"""

PASSED = {"status": "passed", "stages": [{"name": "layer parity", "status": "passed", "seconds": 1.0}]}


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A repository with a committed file, an uncommitted change to it, a new file and things that must stay home."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    (root / ".gitignore").write_text(".venv/\nignored.txt\ngpu-runs/\n")
    (root / "tracked.py").write_text("committed")
    (root / "deleted.py").write_text("gone")
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "first")
    (root / "tracked.py").write_text("changed")
    (root / "deleted.py").unlink()
    (root / "new").mkdir()
    (root / "new" / "untracked.py").write_text("new")
    for private in ["ignored.txt", ".env", "new/kaggle.json", "credentials.json", "access_token", "id.pem"]:
        (root / private).write_text("secret")
    (root / ".venv").mkdir()
    (root / ".venv" / "lib.py").write_text("installed")
    (tmp_path / "outside.txt").write_text("outside")
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")
    return root


def members(archive):
    with tarfile.open(archive) as tar:
        return {member.name: tar.extractfile(member).read().decode() for member in tar.getmembers()}


def test_the_upload_is_the_working_copy_and_nothing_else(repo, tmp_path):
    pack(repo, tmp_path / "copy.tar.gz", "r1")

    assert members(tmp_path / "copy.tar.gz") == {
        ".gitignore": ".venv/\nignored.txt\ngpu-runs/\n",
        "tracked.py": "changed",
        "new/untracked.py": "new",
        "RUN_ID": "r1",
    }


def test_an_unexpectedly_large_working_copy_is_not_uploaded(repo, tmp_path):
    with (repo / "weights.bin").open("wb") as file:
        file.truncate(200_000_000)

    with pytest.raises(ValueError, match="weights.bin"):
        pack(repo, tmp_path / "copy.tar.gz", "r1")


class FakeKaggle:
    def __init__(self, directory, **state):
        self.directory = directory
        directory.mkdir()
        (directory / "fake_kaggle.py").write_text(textwrap.dedent(FAKE_KAGGLE))
        (directory / "state.json").write_text(json.dumps(state))
        self.command = (sys.executable, str(directory / "fake_kaggle.py"))

    def calls(self):
        log = self.directory / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def run(repo, kaggle, **options):
    return start_gpu_run(Options(root=repo, kaggle=kaggle.command, poll_seconds=0, **options))


def test_one_command_uploads_pushes_waits_and_fetches_the_results(repo, tmp_path):
    kaggle = FakeKaggle(tmp_path / "kaggle", report=PASSED)

    results = run(repo, kaggle)

    assert results.parent.parent == repo / "gpu-runs"
    assert json.loads(results.read_text())["status"] == "passed"
    assert members(kaggle.directory / "uploaded.tar.gz")["tracked.py"] == "changed"
    metadata = json.loads((kaggle.directory / "pushed" / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True and metadata["enable_internet"] is True and metadata["enable_gpu"] is True
    assert metadata["dataset_sources"] == ["someone/scratchference-working-copy"]
    [push] = [call for call in kaggle.calls() if call[:2] == ["kernels", "push"]]
    assert push[push.index("--accelerator") + 1] == "NvidiaTeslaT4"
    assert all("--public" not in call and "-u" not in call for call in kaggle.calls())
    # The version that was pushed, not whichever ran before it.
    assert ["kernels", "status", "someone/scratchference-gpu-run/3"] in kaggle.calls()


def test_a_second_run_adds_a_version_to_the_same_dataset(repo, tmp_path):
    kaggle = FakeKaggle(tmp_path / "kaggle", report=PASSED)

    run(repo, kaggle)
    run(repo, kaggle)

    uploads = [call[1] for call in kaggle.calls() if call[:2] in (["datasets", "create"], ["datasets", "version"])]
    assert uploads == ["create", "version"]


def test_the_cpu_rehearsal_asks_for_no_accelerator(repo, tmp_path):
    kaggle = FakeKaggle(tmp_path / "kaggle", report=PASSED, gpu_hours="0.00h")

    run(repo, kaggle, device="cpu")

    metadata = json.loads((kaggle.directory / "pushed" / "kernel-metadata.json").read_text())
    assert metadata["enable_gpu"] is False
    assert all("--accelerator" not in call for call in kaggle.calls())


@pytest.mark.parametrize(
    "state, message",
    [
        ({"no_token": True}, "kaggle auth login"),
        ({"gpu_hours": "0.10h"}, "GPU quota"),
        ({"push_error": "Maximum weekly GPU quota of 30.00 hours reached."}, "GPU quota"),
        ({"push_error": "Please verify your phone number."}, "phone"),
        (
            {"kernel_status": "ERROR", "report": {"status": "failed", "failed_stage": "download", "message": "no net"}},
            "download.*no net",
        ),
        # A job that died without writing its results.
        ({"kernel_status": "ERROR"}, "no results"),
    ],
    ids=["token", "quota", "quota-at-push", "phone", "failed-download", "no-results"],
)
def test_a_setup_problem_or_failed_stage_stops_the_run_with_a_message(repo, tmp_path, state, message):
    kaggle = FakeKaggle(tmp_path / "kaggle", **state)

    with pytest.raises(GPURunError, match=message):
        run(repo, kaggle)


def test_the_summary_shows_what_the_run_measured():
    report = {
        "stages": [{"name": "transcript", "status": "passed", "seconds": 2.0}],
        "perplexity": {
            "short": {
                "perplexity": 11.25,
                "predicted_tokens": 999,
                "from_position": 0,
                "unembedding_fp32_diff": {
                    "tokens": 1000,
                    "max_abs_difference": 0.0023,
                    "mean_abs_difference": 0.00011,
                    "top1_agreement": 0.998,
                },
            },
            "long_context": {"perplexity": 7.5, "predicted_tokens": 4000, "from_position": 8192},
            "thresholds": None,
            "gated": False,
            "above_thresholds": [],
        },
        "context_cap": {"tokens": 32768, "gpu_memory": [{"peak": 11.1, "scratch": 1.9}, {"peak": 11.7, "scratch": 1.8}]},
        "tokens_per_second": {"prefill_at_context_cap": 22.5, "transcript_prefill": 4.0, "decode": 0.81},
        "transcript": [{"name": "coding", "new_tokens": 512, "finish": "token limit"}],
    }

    text = summary(report)

    shown_values = (
        "11.25",
        "7.5",
        "from position 8192",
        "0.0023",
        "0.998",
        "not gated",
        "32768",
        "11.1",
        "11.7",
        "1.9",
        "22.5",
        "0.81",
    )
    for shown in shown_values:
        assert shown in text, shown
    assert "coding" in text and "token limit" in text


def test_nothing_is_uploaded_without_quota(repo, tmp_path):
    kaggle = FakeKaggle(tmp_path / "kaggle", gpu_hours="0.00h")

    with pytest.raises(GPURunError):
        run(repo, kaggle)

    assert not [call for call in kaggle.calls() if call[0] in ("datasets", "kernels")]


# A run whose prompts all reach their token limits takes about 3.1 h, so that much quota and a little more could cut it
# off.
def test_quota_short_of_a_run_to_every_token_limit_is_not_enough(repo, tmp_path):
    kaggle = FakeKaggle(tmp_path / "kaggle", gpu_hours="3.10h", report=PASSED)

    with pytest.raises(GPURunError, match="3.10 h is left"):
        run(repo, kaggle)


def test_a_missing_kaggle_tool_says_how_to_install_it(repo):
    with pytest.raises(GPURunError, match="uv tool install kaggle"):
        start_gpu_run(Options(root=repo, kaggle=("no-such-kaggle-tool",)))
