"""Calibration of forced-answer probabilities per evidence level.

Usage:
    PYTHONPATH=src uv run python scripts/compute_calibration.py
    PYTHONPATH=src uv run python scripts/compute_calibration.py \
        --predictions outputs/baselines/qwen3_vl/.../predictions.jsonl --bins 10

Writes <output-dir>/summary.json and <output-dir>/reliability.jsonl, and
prints a Markdown table of the main metrics.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from birl_multimodal_agents.analysis.calibration import (
    CalibrationRecord,
    accuracy,
    bootstrap_intervals,
    brier_score,
    expected_calibration_error,
    group_records,
    load_calibration_records,
    mean_confidence,
    negative_log_likelihood,
    reliability_bins,
    summarize_calibration,
)

DEFAULT_PREDICTIONS_PATH = Path(
    "outputs/baselines/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/levels_0-1-2/"
    "seed_42_all/predictions.jsonl"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute per-level calibration of forced-answer predictions."
    )
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to the predictions directory with 'baselines' replaced by 'calibration'.",
    )
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--credible-mass", type=float, default=0.9)
    parser.add_argument("--high-confidence", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def default_output_dir(predictions_path: Path) -> Path:
    parts = list(predictions_path.parent.parts)
    if "baselines" in parts:
        parts[parts.index("baselines")] = "calibration"
        return Path(*parts)
    return predictions_path.parent / "calibration"


def summarize_group(
    records: Sequence[CalibrationRecord],
    args: argparse.Namespace,
) -> dict[str, Any]:
    summary = summarize_calibration(
        records,
        number_of_bins=args.bins,
        high_confidence_threshold=args.high_confidence,
    )
    if args.bootstrap > 0:
        intervals = bootstrap_intervals(
            records,
            metrics={
                "accuracy": accuracy,
                "mean_confidence": mean_confidence,
                "brier": brier_score,
                "nll": negative_log_likelihood,
                "ece_equal_width": lambda rs: expected_calibration_error(rs, args.bins, "equal_width"),
                "ece_equal_mass": lambda rs: expected_calibration_error(rs, args.bins, "equal_mass"),
            },
            number_of_resamples=args.bootstrap,
            credible_mass=args.credible_mass,
            seed=args.seed,
        )
        summary["intervals"] = {name: list(bounds) for name, bounds in intervals.items()}
    return summary


def compute_calibration(
    records: Sequence[CalibrationRecord],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_level = group_records(records, key=lambda r: r.evidence_level)
    by_level_category = group_records(records, key=lambda r: (r.evidence_level, r.category))

    metrics = {
        "by_level": {
            str(level): summarize_group(group, args) for level, group in by_level.items()
        },
        "by_level_and_category": {
            f"{level}/{category}": summarize_group(group, args)
            for (level, category), group in by_level_category.items()
        },
    }

    reliability: list[dict[str, Any]] = []
    for level, group in by_level.items():
        for scheme in ("equal_width", "equal_mass"):
            for index, b in enumerate(reliability_bins(group, args.bins, scheme)):
                reliability.append(
                    {
                        "evidence_level": level,
                        "scheme": scheme,
                        "bin": index,
                        "lower": b.lower,
                        "upper": b.upper,
                        "count": b.count,
                        "mean_confidence": b.mean_confidence,
                        "accuracy": b.accuracy,
                    }
                )

    summary = {
        "run": {
            "predictions": str(args.predictions),
            "record_count": len(records),
            "bins": args.bins,
            "bootstrap_resamples": args.bootstrap,
            "credible_mass": args.credible_mass,
            "seed": args.seed,
            "notes": (
                "Forced-answer probabilities, softmax over the answer-letter tokens only. "
                "Brier is multiclass (range 0-2); K is 4 for attribute and 2 for spatial "
                "questions, so compare categories with care. ECE/MCE are top-label. "
                "Intervals resample questions within each group."
            ),
        },
        "metrics": metrics,
    }
    return summary, reliability


def write_results(
    output_dir: Path,
    summary: dict[str, Any],
    reliability: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    reliability_path = output_dir / "reliability.jsonl"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with reliability_path.open("w", encoding="utf-8") as output_file:
        for row in reliability:
            output_file.write(json.dumps(row) + "\n")
    return summary_path, reliability_path


def format_table(summary: dict[str, Any]) -> str:
    def cell(values: dict[str, Any], name: str, digits: int = 3) -> str:
        value = values[name]
        text = f"{value:.{digits}f}"
        if "intervals" in values and name in values["intervals"]:
            low, high = values["intervals"][name]
            text += f" [{low:.{digits}f}, {high:.{digits}f}]"
        return text

    lines = [
        "| Level | N | Accuracy | Mean confidence | Brier | NLL | ECE (width) | ECE (mass) | Errors | Errors with conf >= threshold |",
        "|---|---:|---|---|---|---|---|---|---:|---:|",
    ]
    for level, values in summary["metrics"]["by_level"].items():
        lines.append(
            f"| {level} | {values['count']} | {cell(values, 'accuracy')} | "
            f"{cell(values, 'mean_confidence')} | {cell(values, 'brier')} | "
            f"{cell(values, 'nll')} | {cell(values, 'ece_equal_width')} | "
            f"{cell(values, 'ece_equal_mass')} | {values['error_count']} | "
            f"{values['confident_errors']} |"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    records = load_calibration_records(args.predictions)
    summary, reliability = compute_calibration(records, args)
    output_dir = args.output_dir or default_output_dir(args.predictions)
    summary_path, reliability_path = write_results(output_dir, summary, reliability)
    print(format_table(summary))
    print(f"\nWrote {summary_path}\nWrote {reliability_path}")


if __name__ == "__main__":
    main()
