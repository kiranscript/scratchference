"""The GPU run's job, as far as it can be tried without a GPU: its stages, preflights, thresholds and entry script."""

import json
import tarfile

import pytest
import torch

from gpu_run import bootstrap
from gpu_run.job import StageFailed, check_fp8_conversion, exceeded, judge, run_stages


def passing(report):
    report["first_ran"] = True


def failing(report):
    raise StageFailed("the download failed: check the internet access")


def never(report):
    raise AssertionError("a stage ran after an earlier one failed")


def test_the_stages_stop_at_the_first_failure_and_say_why(tmp_path):
    results = tmp_path / "results.json"

    passed = run_stages([("preflights", passing), ("download", failing), ("layer parity", never)], results)

    report = json.loads(results.read_text())
    assert not passed
    assert report["status"] == "failed"
    assert report["failed_stage"] == "download"
    assert report["message"] == "the download failed: check the internet access"
    assert [(stage["name"], stage["status"]) for stage in report["stages"]] == [
        ("preflights", "passed"),
        ("download", "failed"),
    ]


def test_a_run_whose_stages_all_pass_keeps_what_they_recorded(tmp_path):
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"run_id": "r1", "stages": [{"name": "install", "status": "passed"}]}))

    assert run_stages([("preflights", passing)], results)

    report = json.loads(results.read_text())
    assert (report["status"], report["run_id"], report["first_ran"]) == ("passed", "r1", True)
    assert [stage["name"] for stage in report["stages"]] == ["install", "preflights"]


# Anything a stage didn't expect still stops the run with its message.
def test_an_unexpected_error_fails_its_stage(tmp_path):
    def broken(report):
        raise KeyError("model.llm.embed.weight")

    assert not run_stages([("layer parity", broken)], tmp_path / "results.json")

    report = json.loads((tmp_path / "results.json").read_text())
    assert report["failed_stage"] == "layer parity"
    assert "model.llm.embed.weight" in report["message"]


def test_the_fp8_preflight_passes_where_fp8_converts_correctly():
    check_fp8_conversion("cpu")


def test_the_fp8_preflight_fails_on_a_wrong_conversion(monkeypatch):
    convert = torch.Tensor.to

    def twice(self, *args, **kwargs):
        converted = convert(self, *args, **kwargs)
        return converted * 2 if converted.dtype in (torch.float16, torch.float32) else converted

    monkeypatch.setattr(torch.Tensor, "to", twice)

    with pytest.raises(StageFailed, match="FP8"):
        check_fp8_conversion("cpu")


RESULTS = [
    {"layer": 0, "pass": 0, "relative_l2": 0.001, "worst_position_relative_l2": 0.004},
    {"layer": 7, "pass": 2, "relative_l2": 0.003, "worst_position_relative_l2": 0.002},
]


def test_cases_above_a_threshold_are_named():
    above = exceeded(RESULTS, {"relative_l2": 0.002, "worst_position_relative_l2": 0.01})

    assert above == ["layer 7 pass 2: relative_l2 is 0.003, above 0.002"]


# A measurement that isn't a number must not pass a threshold.
def test_a_measurement_that_is_not_a_number_is_above_every_threshold():
    above = exceeded([{"layer": 1, "pass": 0, "relative_l2": float("nan")}], {"relative_l2": 1.0})

    assert len(above) == 1


# Thresholds only gate once the developer has accepted them, so that a broken first run can't become the baseline.
def test_proposed_thresholds_are_reported_and_do_not_gate():
    measured = {}

    judge(measured, RESULTS, {"relative_l2": 0.002}, accepted=False, device="cuda")

    assert measured["gated"] is False
    assert measured["above_thresholds"] == ["layer 7 pass 2: relative_l2 is 0.003, above 0.002"]


def test_accepted_thresholds_fail_the_run_that_exceeds_them():
    measured = {}

    with pytest.raises(StageFailed, match="layer 7 pass 2"):
        judge(measured, RESULTS, {"relative_l2": 0.002}, accepted=True, device="cuda")

    assert measured["gated"] is True
    judge({}, RESULTS, {"relative_l2": 0.004}, accepted=True, device="cuda")


# The thresholds are for FP16 on a T4, and say nothing about the FP32 rehearsal.
def test_the_cpu_rehearsal_is_never_gated():
    measured = {}

    judge(measured, RESULTS, {"relative_l2": 0.002}, accepted=True, device="cpu")

    assert measured["gated"] is False


def packed_working_copy(directory, run_id):
    (directory / "RUN_ID").write_text(run_id)
    archive = directory / "input" / "scratchference-working-copy" / bootstrap.ARCHIVE_NAME
    archive.parent.mkdir(parents=True)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(directory / "RUN_ID", "RUN_ID")
    return directory / "input"


def test_the_job_unpacks_the_working_copy_of_its_own_run(tmp_path):
    inputs = packed_working_copy(tmp_path, "r2")

    project = bootstrap.unpack_working_copy(inputs, tmp_path / "project", "r2")

    assert (project / "RUN_ID").read_text() == "r2"


# Kaggle could hand the job the dataset's previous version.
def test_the_job_refuses_the_working_copy_of_another_run(tmp_path):
    inputs = packed_working_copy(tmp_path, "r1")

    with pytest.raises(bootstrap.SetupFailed, match="r1.*r2"):
        bootstrap.unpack_working_copy(inputs, tmp_path / "project", "r2")


def test_the_disk_preflight_names_the_space_it_needs(tmp_path):
    with pytest.raises(bootstrap.SetupFailed, match="GB free"):
        bootstrap.check_free_disk(tmp_path, required_gb=1e9)


def test_the_internet_preflight_says_what_to_enable():
    # A reserved name, which never resolves.
    with pytest.raises(bootstrap.SetupFailed, match="internet"):
        bootstrap.check_internet(["https://example.invalid/"])
