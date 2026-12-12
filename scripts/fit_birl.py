import argparse
import json
import math
from pathlib import Path
from typing import Any

from birl_multimodal_agents.irl.data import (
    ObservedInferenceRecord,
    load_observed_inference_records,
)
from birl_multimodal_agents.irl.evaluation import (
    LikelihoodKind,
    evaluate_observed_weights,
    fit_observed_posterior,
    split_observed_records,
    summarize_observed_records,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    GridPosteriorPoint,
    make_weight_grid,
)

DEFAULT_PREDICTIONS_PATH = Path(
    "outputs/baselines/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/levels_0-1-2/"
    "seed_42_all/predictions.jsonl"
)
DEFAULT_ROLLOUTS_PATH = Path(
    "outputs/trajectories/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/greedy/all/rollouts.jsonl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit reward-weight posteriors to real sequential "
            "V*Bench trajectories."
        )
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--rollouts-path",
        type=Path,
        default=DEFAULT_ROLLOUTS_PATH,
    )
    parser.add_argument(
        "--likelihood",
        choices=("hard", "soft", "both"),
        default="both",
    )
    parser.add_argument(
        "--information-gain-grid",
        type=float,
        nargs="+",
        default=tuple(float(value) for value in range(21)),
    )
    parser.add_argument(
        "--inspection-cost-grid",
        type=float,
        nargs="+",
        default=(
            -2.0,
            -1.5,
            -1.0,
            -0.5,
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
        ),
    )
    parser.add_argument(
        "--answer-utility-grid",
        type=float,
        nargs="+",
        default=tuple(float(value) for value in range(11)),
    )
    parser.add_argument(
        "--inverse-temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--credible-mass",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--top-points",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/inference/real"),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    return parser.parse_args()


def run_real_inference(
    records: tuple[ObservedInferenceRecord, ...],
    candidates: tuple[RewardWeights, ...],
    likelihoods: tuple[LikelihoodKind, ...],
    inverse_temperature: float,
    test_fraction: float,
    split_seed: int,
    credible_mass: float,
    top_points: int,
) -> tuple[dict[str, Any], dict[str, GridPosterior]]:
    if not records:
        raise ValueError("observed records cannot be empty")

    if not candidates:
        raise ValueError("candidate grid cannot be empty")

    if not likelihoods or len(set(likelihoods)) != len(
        likelihoods
    ):
        raise ValueError(
            "likelihoods must contain unique hard or soft values"
        )

    if any(kind not in ("hard", "soft") for kind in likelihoods):
        raise ValueError("likelihoods must be hard or soft")

    if top_points <= 0:
        raise ValueError("top_points must be positive")

    if (
        not math.isfinite(credible_mass)
        or not 0.0 < credible_mass < 1.0
    ):
        raise ValueError(
            "credible_mass must be between zero and one"
        )

    train_records, test_records = split_observed_records(
        records=records,
        test_fraction=test_fraction,
        seed=split_seed,
    )
    axes = _grid_axes(candidates)
    zero_weights = RewardWeights(0.0, 0.0, 0.0)

    posteriors: dict[str, GridPosterior] = {}
    fits: dict[str, Any] = {}

    for likelihood in likelihoods:
        posterior = fit_observed_posterior(
            records=train_records,
            candidates=candidates,
            likelihood=likelihood,
            inverse_temperature=inverse_temperature,
        )
        posteriors[likelihood] = posterior
        fits[likelihood] = _posterior_summary(
            posterior=posterior,
            axes=axes,
            credible_mass=credible_mass,
            top_points=top_points,
            train_records=train_records,
            test_records=test_records,
            inverse_temperature=inverse_temperature,
        )

    return (
        {
            "run": {
                "likelihoods": list(likelihoods),
                "inverse_temperature": inverse_temperature,
                "test_fraction": test_fraction,
                "split_seed": split_seed,
                "credible_mass": credible_mass,
                "grid_size": len(candidates),
            },
            "data": {
                "all": summarize_observed_records(records),
                "train": summarize_observed_records(
                    train_records
                ),
                "test": summarize_observed_records(
                    test_records
                ),
            },
            "grid": axes,
            "zero_reward_baseline": {
                "train": evaluate_observed_weights(
                    train_records,
                    zero_weights,
                    inverse_temperature,
                ),
                "test": evaluate_observed_weights(
                    test_records,
                    zero_weights,
                    inverse_temperature,
                ),
            },
            "fits": fits,
        },
        posteriors,
    )


def write_real_inference_results(
    summary: dict[str, Any],
    posteriors: dict[str, GridPosterior],
    run_directory: Path,
) -> tuple[Path, tuple[Path, ...]]:
    run_directory.mkdir(parents=True, exist_ok=True)
    summary_path = run_directory / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    posterior_paths: list[Path] = []
    for likelihood, posterior in posteriors.items():
        posterior_path = (
            run_directory
            / f"posterior_{likelihood}.jsonl"
        )
        ordered_points = sorted(
            posterior.points,
            key=lambda point: point.posterior_probability,
            reverse=True,
        )
        posterior_path.write_text(
            "".join(
                json.dumps(
                    _posterior_point_record(rank, point)
                )
                + "\n"
                for rank, point in enumerate(
                    ordered_points,
                    start=1,
                )
            ),
            encoding="utf-8",
        )
        posterior_paths.append(posterior_path)

    return summary_path, tuple(posterior_paths)


def _posterior_summary(
    posterior: GridPosterior,
    axes: dict[str, list[float]],
    credible_mass: float,
    top_points: int,
    train_records: tuple[ObservedInferenceRecord, ...],
    test_records: tuple[ObservedInferenceRecord, ...],
    inverse_temperature: float,
) -> dict[str, Any]:
    ordered_points = sorted(
        posterior.points,
        key=lambda point: point.posterior_probability,
        reverse=True,
    )
    map_weights = posterior.map_weights
    boundaries = _boundary_diagnostics(
        map_weights,
        axes,
    )
    warnings = [
        (
            f"MAP {weight_name} lies on the "
            f"{diagnostic['boundary']} grid boundary"
        )
        for weight_name, diagnostic in boundaries.items()
        if diagnostic["on_boundary"]
    ]

    return {
        "map_weights": _weights_record(map_weights),
        "posterior_mean_weights": _weights_record(
            posterior.mean_weights
        ),
        "map_probability": (
            posterior.map_point.posterior_probability
        ),
        "map_log_likelihood": (
            posterior.map_point.log_likelihood
        ),
        "credible_intervals": {
            weight_name: {
                "mass": credible_mass,
                "lower": interval[0],
                "upper": interval[1],
            }
            for weight_name in (
                "information_gain",
                "inspection_cost",
                "answer_utility",
            )
            for interval in (
                posterior.credible_interval(
                    weight_name,
                    credible_mass,
                ),
            )
        },
        "boundary_diagnostics": boundaries,
        "warnings": warnings,
        "evaluation": {
            "train": evaluate_observed_weights(
                train_records,
                map_weights,
                inverse_temperature,
            ),
            "test": evaluate_observed_weights(
                test_records,
                map_weights,
                inverse_temperature,
            ),
        },
        "top_posterior_points": [
            _posterior_point_record(rank, point)
            for rank, point in enumerate(
                ordered_points[:top_points],
                start=1,
            )
        ],
    }


def _boundary_diagnostics(
    weights: RewardWeights,
    axes: dict[str, list[float]],
) -> dict[str, dict[str, object]]:
    diagnostics: dict[str, dict[str, object]] = {}

    for weight_name, values in axes.items():
        value = getattr(weights, weight_name)
        at_lower = value == min(values)
        at_upper = value == max(values)
        boundary = (
            "both"
            if at_lower and at_upper
            else "lower"
            if at_lower
            else "upper"
            if at_upper
            else None
        )
        diagnostics[weight_name] = {
            "value": value,
            "on_boundary": boundary is not None,
            "boundary": boundary,
        }

    return diagnostics


def _grid_axes(
    candidates: tuple[RewardWeights, ...],
) -> dict[str, list[float]]:
    return {
        weight_name: sorted(
            {
                getattr(weights, weight_name)
                for weights in candidates
            }
        )
        for weight_name in (
            "information_gain",
            "inspection_cost",
            "answer_utility",
        )
    }


def _weights_record(
    weights: RewardWeights,
) -> dict[str, float]:
    return {
        "information_gain": weights.information_gain,
        "inspection_cost": weights.inspection_cost,
        "answer_utility": weights.answer_utility,
    }


def _posterior_point_record(
    rank: int,
    point: GridPosteriorPoint,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "weights": _weights_record(point.weights),
        "log_likelihood": point.log_likelihood,
        "log_prior": point.log_prior,
        "probability": point.posterior_probability,
    }


def _selected_likelihoods(
    value: str,
) -> tuple[LikelihoodKind, ...]:
    if value == "both":
        return ("hard", "soft")
    if value == "hard":
        return ("hard",)
    if value == "soft":
        return ("soft",)
    raise ValueError(f"unsupported likelihood: {value!r}")


def _number_token(value: float) -> str:
    return (
        format(value, "g")
        .replace("-", "m")
        .replace(".", "p")
    )


def real_run_name(
    likelihood: str,
    inverse_temperature: float,
    split_seed: int,
    test_fraction: float,
) -> str:
    return (
        f"{likelihood}"
        f"_beta_{_number_token(inverse_temperature)}"
        f"_seed_{split_seed}"
        f"_test_{_number_token(test_fraction)}"
    )


def main() -> None:
    args = parse_args()
    records = load_observed_inference_records(
        predictions_path=args.predictions_path,
        rollouts_path=args.rollouts_path,
    )
    candidates = make_weight_grid(
        information_gain_values=(
            args.information_gain_grid
        ),
        inspection_cost_values=(
            args.inspection_cost_grid
        ),
        answer_utility_values=(
            args.answer_utility_grid
        ),
    )
    likelihoods = _selected_likelihoods(
        args.likelihood
    )
    summary, posteriors = run_real_inference(
        records=records,
        candidates=candidates,
        likelihoods=likelihoods,
        inverse_temperature=args.inverse_temperature,
        test_fraction=args.test_fraction,
        split_seed=args.split_seed,
        credible_mass=args.credible_mass,
        top_points=args.top_points,
    )
    summary["inputs"] = {
        "predictions_path": str(
            args.predictions_path.resolve()
        ),
        "rollouts_path": str(
            args.rollouts_path.resolve()
        ),
    }

    run_name = args.run_name or real_run_name(
        likelihood=args.likelihood,
        inverse_temperature=args.inverse_temperature,
        split_seed=args.split_seed,
        test_fraction=args.test_fraction,
    )
    summary_path, posterior_paths = (
        write_real_inference_results(
            summary=summary,
            posteriors=posteriors,
            run_directory=args.output_dir / run_name,
        )
    )

    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "posterior_paths": [
                    str(path)
                    for path in posterior_paths
                ],
                "map_weights": {
                    likelihood: fit["map_weights"]
                    for likelihood, fit in summary[
                        "fits"
                    ].items()
                },
                "warnings": {
                    likelihood: fit["warnings"]
                    for likelihood, fit in summary[
                        "fits"
                    ].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
