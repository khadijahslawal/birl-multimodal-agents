import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from birl_multimodal_agents.irl.config import (
    REAL_ANSWER_UTILITY_GRID,
    REAL_INFORMATION_GAIN_GRID,
    REAL_INSPECTION_COST_GRID,
    make_real_inference_weight_grid,
)
from birl_multimodal_agents.irl.data import (
    ForcedEvidenceRecord,
    load_forced_evidence_records,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    WeightName,
    make_weight_grid,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration_dataset,
)
from birl_multimodal_agents.irl.vectorized import (
    VectorizedHardLikelihood,
)

WEIGHT_NAMES: tuple[WeightName, ...] = (
    "information_gain",
    "inspection_cost",
    "answer_utility",
)
DEFAULT_PREDICTIONS_PATH = Path(
    "outputs/baselines/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/levels_0-1-2/"
    "seed_42_all/predictions.jsonl"
)
DEFAULT_TRUE_WEIGHT_SETTINGS = (
    RewardWeights(12.0, 0.5, 5.0),
    RewardWeights(8.5, 0.25, 4.5),
    RewardWeights(4.5, 1.25, 7.5),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure reward-recovery bias and interval coverage on "
            "the real V*Bench feature geometry."
        )
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--true-weights",
        type=float,
        nargs=3,
        action="append",
        default=None,
        metavar=("GAIN", "COST", "UTILITY"),
        help=(
            "Repeat for multiple settings. Defaults to the fitted "
            "MAP and two deliberately off-grid settings."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=tuple(range(50)),
    )
    parser.add_argument(
        "--rollouts-per-episode",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--inverse-temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--credible-mass",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--information-gain-grid",
        type=float,
        nargs="+",
        default=REAL_INFORMATION_GAIN_GRID,
    )
    parser.add_argument(
        "--inspection-cost-grid",
        type=float,
        nargs="+",
        default=REAL_INSPECTION_COST_GRID,
    )
    parser.add_argument(
        "--answer-utility-grid",
        type=float,
        nargs="+",
        default=REAL_ANSWER_UTILITY_GRID,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/inference/recovery_real_features_sweep"
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    return parser.parse_args()


def run_real_feature_recovery_sweep(
    forced_records: tuple[ForcedEvidenceRecord, ...],
    candidates: tuple[RewardWeights, ...],
    true_weight_settings: tuple[RewardWeights, ...],
    seeds: tuple[int, ...],
    rollouts_per_episode: int,
    inverse_temperature: float,
    credible_mass: float,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    if not forced_records:
        raise ValueError(
            "forced-evidence records cannot be empty"
        )

    if not candidates:
        raise ValueError("candidate grid cannot be empty")

    if not true_weight_settings:
        raise ValueError(
            "true weight settings cannot be empty"
        )

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(
            "seeds must be nonempty and unique"
        )

    if rollouts_per_episode != 1:
        raise ValueError(
            "the coverage study requires one rollout per episode"
        )

    if (
        not math.isfinite(credible_mass)
        or not 0.0 < credible_mass < 1.0
    ):
        raise ValueError(
            "credible_mass must be between zero and one"
        )

    episodes = tuple(
        record.episode for record in forced_records
    )
    axes = _grid_axes(candidates)
    _validate_true_settings(true_weight_settings, axes)
    likelihood = VectorizedHardLikelihood(
        episodes=episodes,
        candidates=candidates,
        inverse_temperature=inverse_temperature,
    )

    scenario_summaries: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []

    for scenario_index, true_weights in enumerate(
        true_weight_settings,
        start=1,
    ):
        scenario_runs: list[dict[str, Any]] = []

        for seed in seeds:
            pairs = sample_demonstration_dataset(
                episodes=episodes,
                weights=true_weights,
                rollouts_per_episode=1,
                seed=seed,
                inverse_temperature=inverse_temperature,
            )
            posterior = likelihood.posterior(pairs)
            intervals = {
                name: posterior.credible_interval(
                    name,
                    credible_mass,
                )
                for name in WEIGHT_NAMES
            }
            run = {
                "scenario": scenario_index,
                "seed": seed,
                "true_weights": _weights_record(
                    true_weights
                ),
                "map_weights": _weights_record(
                    posterior.map_weights
                ),
                "posterior_mean_weights": _weights_record(
                    posterior.mean_weights
                ),
                "decision_count": sum(
                    len(demonstration.actions)
                    for _, demonstration in pairs
                ),
                "credible_intervals": {
                    name: {
                        "lower": interval[0],
                        "upper": interval[1],
                        "width": interval[1] - interval[0],
                        "contains_true": (
                            interval[0]
                            <= getattr(true_weights, name)
                            <= interval[1]
                        ),
                    }
                    for name, interval in intervals.items()
                },
                "map_on_any_boundary": _on_any_boundary(
                    posterior.map_weights,
                    axes,
                ),
            }
            scenario_runs.append(run)
            all_runs.append(run)

        scenario_summaries.append(
            _summarize_scenario(
                scenario_index=scenario_index,
                true_weights=true_weights,
                candidates=candidates,
                runs=tuple(scenario_runs),
                credible_mass=credible_mass,
            )
        )

    summary = {
        "run": {
            "feature_source": "real_forced_evidence_predictions",
            "episode_count": len(episodes),
            "scenario_count": len(true_weight_settings),
            "seed_count": len(seeds),
            "seeds": list(seeds),
            "rollouts_per_episode": 1,
            "inverse_temperature": inverse_temperature,
            "credible_mass": credible_mass,
            "grid_size": len(candidates),
            "uses_default_fit_birl_grid": (
                candidates
                == make_real_inference_weight_grid()
            ),
        },
        "grid": axes,
        "scenarios": scenario_summaries,
    }
    return summary, tuple(all_runs)


def write_recovery_sweep_results(
    summary: dict[str, Any],
    runs: tuple[dict[str, Any], ...],
    run_directory: Path,
) -> tuple[Path, Path]:
    run_directory.mkdir(parents=True, exist_ok=True)
    summary_path = run_directory / "summary.json"
    runs_path = run_directory / "runs.jsonl"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    runs_path.write_text(
        "".join(json.dumps(run) + "\n" for run in runs),
        encoding="utf-8",
    )
    return summary_path, runs_path


def _summarize_scenario(
    scenario_index: int,
    true_weights: RewardWeights,
    candidates: tuple[RewardWeights, ...],
    runs: tuple[dict[str, Any], ...],
    credible_mass: float,
) -> dict[str, Any]:
    estimator_metrics = {
        estimator: {
            name: _error_summary(
                estimates=tuple(
                    run[estimator][name] for run in runs
                ),
                true_value=getattr(true_weights, name),
            )
            for name in WEIGHT_NAMES
        }
        for estimator in (
            "map_weights",
            "posterior_mean_weights",
        )
    }
    coverage = {
        name: _coverage_summary(
            tuple(
                run["credible_intervals"][name][
                    "contains_true"
                ]
                for run in runs
            )
        )
        for name in WEIGHT_NAMES
    }
    joint_coverage = _coverage_summary(
        tuple(
            all(
                run["credible_intervals"][name][
                    "contains_true"
                ]
                for name in WEIGHT_NAMES
            )
            for run in runs
        )
    )
    interval_width = {
        name: _width_summary(
            tuple(
                run["credible_intervals"][name]["width"]
                for run in runs
            )
        )
        for name in WEIGHT_NAMES
    }
    on_grid = true_weights in candidates

    return {
        "scenario": scenario_index,
        "true_weights": _weights_record(true_weights),
        "on_grid": on_grid,
        "seed_count": len(runs),
        "bias_and_error": estimator_metrics,
        "coverage": {
            "marginal": coverage,
            "joint": joint_coverage,
        },
        "interval_width": interval_width,
        "exact_map_recovery_rate": (
            sum(
                run["map_weights"]
                == _weights_record(true_weights)
                for run in runs
            )
            / len(runs)
            if on_grid
            else None
        ),
        "map_boundary_rate": (
            sum(run["map_on_any_boundary"] for run in runs)
            / len(runs)
        ),
        "mean_decision_count": statistics.mean(
            run["decision_count"] for run in runs
        ),
    }


def _error_summary(
    estimates: tuple[float, ...],
    true_value: float,
) -> dict[str, float]:
    errors = tuple(
        estimate - true_value for estimate in estimates
    )
    return {
        "bias": statistics.mean(errors),
        "mean_absolute_error": statistics.mean(
            abs(error) for error in errors
        ),
        "rmse": math.sqrt(
            statistics.mean(
                error * error for error in errors
            )
        ),
    }


def _coverage_summary(
    covered: tuple[bool, ...],
) -> dict[str, float | int]:
    count = sum(covered)
    total = len(covered)
    rate = count / total
    return {
        "covered": count,
        "total": total,
        "rate": rate,
        "standard_error": math.sqrt(
            rate * (1.0 - rate) / total
        ),
    }


def _width_summary(
    widths: tuple[float, ...],
) -> dict[str, float]:
    return {
        "mean": statistics.mean(widths),
        "median": statistics.median(widths),
        "minimum": min(widths),
        "maximum": max(widths),
    }


def _validate_true_settings(
    settings: tuple[RewardWeights, ...],
    axes: dict[str, list[float]],
) -> None:
    for weights in settings:
        for name in WEIGHT_NAMES:
            value = getattr(weights, name)
            if (
                not min(axes[name])
                <= value
                <= max(axes[name])
            ):
                raise ValueError(
                    f"true {name}={value} lies outside the grid range"
                )


def _on_any_boundary(
    weights: RewardWeights,
    axes: dict[str, list[float]],
) -> bool:
    return any(
        getattr(weights, name)
        in (min(axes[name]), max(axes[name]))
        for name in WEIGHT_NAMES
    )


def _grid_axes(
    candidates: tuple[RewardWeights, ...],
) -> dict[str, list[float]]:
    return {
        name: sorted(
            {
                getattr(weights, name)
                for weights in candidates
            }
        )
        for name in WEIGHT_NAMES
    }


def _weights_record(
    weights: RewardWeights,
) -> dict[str, float]:
    return {
        name: getattr(weights, name)
        for name in WEIGHT_NAMES
    }


def recovery_sweep_run_name(
    scenario_count: int,
    seed_count: int,
    inverse_temperature: float,
) -> str:
    beta = (
        format(inverse_temperature, "g")
        .replace("-", "m")
        .replace(".", "p")
    )
    return f"scenarios_{scenario_count}_seeds_{seed_count}_beta_{beta}_rollouts_1"


def main() -> None:
    args = parse_args()
    forced_records = load_forced_evidence_records(
        args.predictions_path
    )
    candidates = make_weight_grid(
        information_gain_values=(
            args.information_gain_grid
        ),
        inspection_cost_values=(args.inspection_cost_grid),
        answer_utility_values=(args.answer_utility_grid),
    )
    true_weight_settings = (
        tuple(
            RewardWeights(*values)
            for values in args.true_weights
        )
        if args.true_weights is not None
        else DEFAULT_TRUE_WEIGHT_SETTINGS
    )
    seeds = tuple(args.seeds)
    summary, runs = run_real_feature_recovery_sweep(
        forced_records=forced_records,
        candidates=candidates,
        true_weight_settings=true_weight_settings,
        seeds=seeds,
        rollouts_per_episode=args.rollouts_per_episode,
        inverse_temperature=args.inverse_temperature,
        credible_mass=args.credible_mass,
    )
    summary["input"] = {
        "predictions_path": str(
            args.predictions_path.resolve()
        )
    }
    run_name = args.run_name or recovery_sweep_run_name(
        scenario_count=len(true_weight_settings),
        seed_count=len(seeds),
        inverse_temperature=args.inverse_temperature,
    )
    summary_path, runs_path = write_recovery_sweep_results(
        summary=summary,
        runs=runs,
        run_directory=args.output_dir / run_name,
    )
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "runs_path": str(runs_path),
                "scenarios": summary["scenarios"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
