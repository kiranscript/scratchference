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
    return "\n".join(lines)


def main() -> None:
    defaults = Options(root=Path(__file__).resolve().parent.parent)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cpu", action="store_true", help="rehearse the job in FP32 on a Kaggle CPU machine, using no GPU quota"
    )
    parser.add_argument(
        "--timeout-hours", type=float, default=defaults.timeout_hours, help="Kaggle stops the job after this long"
    )
    arguments = parser.parse_args()
    options = Options(defaults.root, "cpu" if arguments.cpu else "cuda", arguments.timeout_hours)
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
