"""Start a GPU run on the working copy: `uv run python -m gpu_run`."""

import argparse
import json
import sys
from pathlib import Path

from gpu_run.local import GPURunError, Options, start_gpu_run


def summary(report: dict) -> str:
    lines = [f"{stage['name']:20} {stage['status']:7} {stage['seconds']:7.1f} s" for stage in report["stages"]]
    parity = report.get("layer_parity", {})
    if "cases" in parity:
        lines.append("")
        lines.append("layer pass  relative L2  median position  worst position  top-1")
        for case in parity["cases"]:
            lines.append(
                f"{case['layer']:5} {case['pass']:4}  {case['relative_l2']:11.3g}  "
                f"{case['median_position_relative_l2']:15.3g}  {case['worst_position_relative_l2']:14.3g}  "
                f"{case['top1_agreement']:5.3f}"
            )
        if parity["gated"]:
            lines.append("within the accepted thresholds")
        elif parity["thresholds"] is None:
            lines.append("not gated: there are no thresholds yet")
        else:
            above = len(parity["above_thresholds"])
            lines.append(f"not gated: no accepted thresholds apply ({above} measurements above the proposed ones)")
    return "\n".join(
        lines + full_model_summary(report) + decode_summary(report) + headline_summary(report) + profile_summary(report) + study_summary(report)
    )


def full_model_summary(report: dict) -> list[str]:
    """What the stages after layer parity measured, as far as the run got."""
    lines = []
    perplexity = report.get("perplexity", {})
    if perplexity:
        lines.append("")
        for passage in ("short", "long_context"):
            if passage in perplexity:
                measured = perplexity[passage]
                lines.append(
                    f"perplexity, {passage}: {measured['perplexity']:.5g} over {measured['predicted_tokens']} "
                    f"predictions from position {measured['from_position']}"
                )
                diff = measured.get("unembedding_fp32_diff")
                if diff is not None:
                    lines.append(
                        f"  unembed vs FP32 ({passage}): max_abs {diff['max_abs_difference']:.4g}, "
                        f"mean_abs {diff['mean_abs_difference']:.4g}, top1 {diff['top1_agreement']:.3f}"
                    )
        if "gated" in perplexity:
            lines.append("within the accepted thresholds" if perplexity["gated"] else "not gated")
            lines += [f"above a proposed threshold: {above}" for above in perplexity["above_thresholds"]]
    if "context_cap" in report:
        measured = report["context_cap"]
        lines += ["", f"prefill to {measured['tokens']} tokens, GPU memory in GiB:"]
        lines += [
            f"  GPU {gpu}: peak {memory['peak']:g}, of which scratch {memory['scratch']:g}"
            for gpu, memory in enumerate(measured["gpu_memory"] or [])
        ]
    if "tokens_per_second" in report:
        speeds = [
            f"{name.replace('_', ' ')} {speed:.3g}" for name, speed in report["tokens_per_second"].items() if speed
        ]
        lines += ["", "tokens/s: " + ", ".join(speeds)]
    if "transcript" in report:
        lines += ["", "transcript (transcript.md beside the report):"]
        lines += [
            f"  {entry['name']}: {entry['new_tokens']} new tokens to the {entry['finish']}"
            for entry in report["transcript"]
        ]
    return lines


def decode_summary(report: dict) -> list[str]:
    """What `--study decode` measured: prompt speeds, peak memory, and single-step counts."""
    decode = report.get("decode")
    if not isinstance(decode, dict):
        return []
    lines = ["", f"decode ({decode.get('device')}, {decode.get('compute_dtype')}):"]
    for entry in decode.get("prompts", []):
        mem = ""
        if entry.get("gpu_memory"):
            peaks = "/".join(f"{gpu['allocated_peak']}({gpu['reserved_peak']})" for gpu in entry["gpu_memory"])
            mem = f", peak GiB {peaks}"
        lines.append(
            f"  prompt {entry['prompt_tokens']} -> {entry['new_tokens']} new: "
            f"prefill {entry['prefill_tokens_per_second']:.3g} tok/s, "
            f"decode {entry['decode_tokens_per_second']:.3g} tok/s{mem}"
        )
    step = decode.get("step_profile")
    if step:
        lines.append(
            f"  one step: wall {step['wall_ms']:.1f} ms, GPU busy {step['gpu_busy_ms']:.1f} ms, "
            f"{step['gpu_kernels']} kernels, {step.get('host_launches', 0)} launches, "
            f"{step['host_syncs']} syncs, {step['d2h_reads']} D2H"
        )
    return lines


def headline_summary(report: dict) -> list[str]:
    """What `--study headline` measured: scratchference vs llama.cpp NVFP4/IQ4_NL on identical token ids."""
    hl = report.get("headline")
    if not isinstance(hl, dict):
        return []
    s = hl.get("summary", {})
    verdict = (
        "PENDING"
        if hl.get("sample_pending")
        else "GOAL MET"
        if s.get("goal_met")
        else "PARTIAL (pooled milestone met, tg32 not)"
        if s.get("goal_status") == "partial"
        else "NOT MET"
    )
    lines = ["", f"headline ({verdict}, headline.html beside the report):"]
    for key in ("scratchference_fp16", "llamacpp_nvfp4", "llamacpp_iq4_nl"):
        eng = hl.get("engines", {}).get(key)
        if not eng:
            continue
        tps = eng.get("decode_tokens_per_second")
        tps_str = f"{tps:.2f} tok/s" if tps is not None else "—"
        bench = eng.get("bench") or {}
        bench_str = (
            f" (bench pp128 {bench['pp']['tokens_per_second']:.1f}, tg32 {bench['tg']['tokens_per_second']:.2f})"
            if bench.get("pp") and bench.get("tg")
            else ""
        )
        lines.append(f"  {eng.get('label', key)}: pooled decode {tps_str}{bench_str}")
    best = s.get("best_single_prompt")
    if best:
        lines.append(
            f"  best single prompt: {best['prompt_tokens']} tokens -> "
            f"scratchference {best['scratchference_decode_tps']:.2f} tok/s"
        )
    if s.get("code_size_lines") is not None:
        lines.append(f"  code size: {s['code_size_lines']} lines (src/scratchference/*.py)")
    return lines


def profile_summary(report: dict) -> list[str]:
    """What `--study profile` measured: node cost, MoE tiles/floors, dense shapes, interconnect."""
    prof = report.get("profile")
    if not isinstance(prof, dict):
        return []
    lines = ["", f"t4 profile ({', '.join(prof.get('environment', {}).get('gpus', []))}):"]
    for name, m in prof.get("tiny_graph_nodes", {}).items():
        lines.append(
            f"  tiny {name}: wall {m.get('wall_ms')} ms, busy {m.get('gpu_busy_ms')} ms, "
            f"{m.get('gpu_kernels')} kernels, {m.get('us_per_node_wall')} us/node"
        )
    return lines


def study_summary(report: dict) -> list[str]:
    """What a study measured, or its name if it stopped before completing."""
    if "study" not in report:
        return []
    study = report["study"]
    if isinstance(study, str):
        if (study == "decode" and "decode" in report) or (study == "headline" and "headline" in report) or (study == "profile" and "profile" in report):
            return []
        return ["", f"study: {study}"]
    if study.get("name") == "selfdraft":
        lines = ["", "study: selfdraft (summary.md and self_draft.html beside the report)"]
        rec = study.get("recommendation", {})
        if rec:
            lines.append(f"recommendation: {rec.get('decision', 'pending')} ({rec.get('rationale', '')})")
        for name, entry in study.get("passages", {}).items():
            d1 = entry["drafts"]["1"]["agreement_rate"]
            d2 = entry["drafts"]["2"]["agreement_rate"]
            lines.append(f"  {name}: 1-pass agree={d1:.3f}, 2-pass agree={d2:.3f}")
        return lines
    lines = ["", f"study: {study.get('name')} (summary.md beside the report)"]
    baseline = study.get("baseline", {})
    if baseline:
        lines.append("baseline perplexity:")
        for name, measured in baseline.items():
            lines.append(
                f"  {name}: {measured['perplexity']:.5g} over {measured['predicted_tokens']} "
                f"predictions from position {measured['from_position']}"
            )
    conditions = study.get("conditions", {})
    if conditions:
        tier_b_name = study.get("tier_b_passage", "perplexity_long")
        ranked = sorted(
            conditions.items(),
            key=lambda item: (item[1]["tier_a_aggregate"]["token_weighted"]["mean_kld"], item[0]),
        )
        lines.append("conditions (ranked by Tier A mean KLD):")
        for name, entry in ranked:
            tw = entry["tier_a_aggregate"]["token_weighted"]
            tb = entry.get("passages", {}).get(tier_b_name)
            tier_b_str = f", Tier B KLD={tb['kld']['mean']:.4g}" if tb is not None else ""
            lines.append(
                f"  {name} [{entry['track']}]: Tier A KLD={tw['mean_kld']:.4g}, "
                f"top1={tw['top1_agreement']:.3f}, ppl_delta={tw['perplexity_delta']:+.3g}{tier_b_str}"
            )
    return lines


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Options(root=Path(__file__).resolve().parent.parent)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cpu", action="store_true", help="rehearse the job in FP32 on a Kaggle CPU machine, using no GPU quota"
    )
    parser.add_argument(
        "--timeout-hours", type=float, default=defaults.timeout_hours, help="Kaggle stops the job after this long"
    )
    parser.add_argument(
        "--study",
        choices=["loop", "moe", "all", "selfdraft", "decode", "headline", "profile"],
        default=None,
        help="run a study or benchmark (loop, moe, all, selfdraft, decode, headline, or profile) instead of the default job",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parent.parent
    arguments = parse_args(argv)
    options = Options(
        root, "cpu" if arguments.cpu else "cuda", arguments.timeout_hours, study=arguments.study
    )
    try:
        report = start_gpu_run(options)
    except GPURunError as error:
        sys.exit(f"GPU run stopped: {error}")
    except KeyboardInterrupt:
        sys.exit("stopped waiting. A job already pushed keeps running: stop it on the Kaggle website.")
    print(summary(json.loads(report.read_text())))
    print(f"\npassed: {report}")


if __name__ == "__main__":
    main()
