"""The GPU run's job, as far as it can be tried without a GPU: its stages, preflights, thresholds and entry script."""

import dataclasses
import json
import tarfile

import pytest
import torch
from tiny import engine_config, prompt

from gpu_run import bootstrap
from gpu_run.job import (
    Job,
    Sizes,
    StageFailed,
    check_fp8_conversion,
    exceeded,
    judge,
    judge_perplexity,
    judge_scratch,
    run_stages,
)
from scratchference.loading import load_model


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


PERPLEXITIES = {"short": {"perplexity": 12.0}, "long_context": {"perplexity": 8.0}}


def test_proposed_perplexity_thresholds_are_reported_and_do_not_gate():
    measured = dict(PERPLEXITIES)

    judge_perplexity(measured, {"short": 11.0, "long_context": 9.0}, accepted=False, device="cuda")

    assert measured["gated"] is False
    assert measured["above_thresholds"] == ["short: perplexity is 12, above 11"]


def test_accepted_perplexity_thresholds_fail_the_run_that_exceeds_them():
    thresholds = {"short": 13.0, "long_context": 7.5}

    with pytest.raises(StageFailed, match="long_context: perplexity is 8, above 7.5"):
        judge_perplexity(dict(PERPLEXITIES), thresholds, accepted=True, device="cuda")

    judge_perplexity(dict(PERPLEXITIES), {"short": 13.0, "long_context": 9.0}, accepted=True, device="cuda")


# Before the first run there is nothing to hold a run to, and the thresholds say nothing about the FP32 rehearsal.
@pytest.mark.parametrize("thresholds, device", [(None, "cuda"), ({"short": 1.0, "long_context": 1.0}, "cpu")])
def test_perplexity_is_not_gated_without_thresholds_or_in_the_rehearsal(thresholds, device):
    measured = dict(PERPLEXITIES)

    judge_perplexity(measured, thresholds, accepted=True, device=device)

    assert measured["gated"] is False


def test_scratch_memory_beyond_the_budget_fails_the_run():
    judge_scratch({"gpu_memory": [{"scratch": 2.0}, {"scratch": 2.5}]}, budget=2.5)
    judge_scratch({"gpu_memory": None}, budget=2.5)

    with pytest.raises(StageFailed, match="GPU 1.*2.6 GiB.*2.5 GiB"):
        judge_scratch({"gpu_memory": [{"scratch": 2.0}, {"scratch": 2.6}]}, budget=2.5)


class Chat:
    """A stand-in for the checkpoint's tokenizer, whose token ids the tiny vocabulary doesn't have."""

    def encode(self, text):
        return prompt()[0].tolist()

    def encode_chat(self, messages, reasoning_effort=None):
        return prompt()[0].tolist()

    def decode(self, token_ids):
        return " ".join(map(str, token_ids))


AFTER_LAYER_PARITY = ["perplexity", "context cap", "transcript"]


def tiny_job(checkpoint, directory):
    """The job on the tiny config, on the CPU, with a little text."""
    sizes = Sizes(short_passage=10, long_passage=12, long_context_from=6, context=24, max_new_tokens=3)
    job = Job(directory, "cpu", directory / "results.json", sizes)
    config = engine_config(prefill_chunk_size=5)
    job.engine = config, load_model(checkpoint, config)
    job.chat = Chat()
    return job


def test_the_stages_run_in_the_specs_order(tmp_path):
    job = Job(tmp_path, "cpu", tmp_path / "results.json")

    assert [name for name, _ in job.stages()] == ["preflights", "download", "layer parity", *AFTER_LAYER_PARITY]


def test_the_stages_after_layer_parity_record_perplexities_memory_transcript_and_speed(checkpoint, tmp_path):
    job = tiny_job(checkpoint, tmp_path)
    stages = [stage for stage in job.stages() if stage[0] in AFTER_LAYER_PARITY]

    assert run_stages(stages, tmp_path / "results.json"), (tmp_path / "results.json").read_text()

    report = json.loads((tmp_path / "results.json").read_text())
    assert report["perplexity"]["short"]["predicted_tokens"] == 9
    assert report["perplexity"]["long_context"]["predicted_tokens"] == 5
    assert report["context_cap"]["tokens"] == 24
    assert [entry["new_tokens"] <= 3 for entry in report["transcript"]] == [True] * 6
    assert (tmp_path / "transcript.md").read_text().count("## ") == 6
    assert set(report["tokens_per_second"]) == {
        "prefill_perplexity_short",
        "prefill_perplexity_long_context",
        "prefill_at_context_cap",
        "transcript_prefill",
        "decode",
    }
    assert all(speed > 0 for speed in report["tokens_per_second"].values())


@pytest.mark.parametrize("name", AFTER_LAYER_PARITY)
def test_a_logit_that_is_not_finite_fails_every_stage(checkpoint, tmp_path, name):
    job = tiny_job(checkpoint, tmp_path)
    model = job.engine[1]
    model.unembedding = torch.full_like(model.unembedding, float("inf"))

    assert not run_stages([stage for stage in job.stages() if stage[0] == name], tmp_path / "results.json")

    assert "NonFiniteLogitsError" in json.loads((tmp_path / "results.json").read_text())["message"]


# The long reasoning prompt is last, and by far the longest: what the others measured must outlive it, whether it fails
# or the job is stopped in the middle of it.
@pytest.mark.parametrize("stop", [RuntimeError, KeyboardInterrupt], ids=["it-fails", "the-job-is-stopped"])
def test_the_speeds_of_the_finished_prompts_are_kept_if_the_long_one_never_finishes(checkpoint, tmp_path, stop):
    class StopsAtTheLongPrompt(Chat):
        def encode_chat(self, messages, reasoning_effort=None):
            # The one prompt that leaves the reasoning effort to the template.
            if reasoning_effort is None:
                raise stop("out of time")
            return super().encode_chat(messages, reasoning_effort)

    job = tiny_job(checkpoint, tmp_path)
    job.chat = StopsAtTheLongPrompt()
    stages = [stage for stage in job.stages() if stage[0] == "transcript"]

    if stop is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            run_stages(stages, tmp_path / "results.json")
    else:
        assert not run_stages(stages, tmp_path / "results.json")

    report = json.loads((tmp_path / "results.json").read_text())
    assert [entry["name"] for entry in report["transcript"]][-1] == "multilingual"
    assert report["tokens_per_second"]["transcript_prefill"] > 0
    assert report["tokens_per_second"]["decode"] > 0


# Here the long passage ends before the position its perplexity counts from, so the stage fails on it.
def test_a_run_stopped_in_perplexity_keeps_the_prefill_speed_it_measured(checkpoint, tmp_path):
    job = tiny_job(checkpoint, tmp_path)
    job.sizes = dataclasses.replace(job.sizes, long_context_from=100)

    assert not run_stages([stage for stage in job.stages() if stage[0] == "perplexity"], tmp_path / "results.json")

    report = json.loads((tmp_path / "results.json").read_text())
    assert report["tokens_per_second"]["prefill_perplexity_short"] > 0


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
