import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from birl_multimodal_agents.irl.config import (
    REAL_ANSWER_UTILITY_GRID,
    REAL_INFORMATION_GAIN_GRID,
    REAL_INSPECTION_COST_GRID,
)
from birl_multimodal_agents.irl.data import (
    ForcedEvidenceRecord,
    load_forced_evidence_records,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    GridPosteriorPoint,
    WeightName,
    infer_grid_posterior,
    make_weight_grid,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration_dataset,
)

DEFAULT_PREDICTIONS_PATH = Path(
    "outputs/baselines/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/levels_0-1-2/"
    "seed_42_all/predictions.jsonl"
)
WEIGHT_NAMES: tuple[WeightName, ...] = (
    "information_gain",
    "inspection_cost",
    "answer_utility",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test reward recovery on the real V*Bench belief and "
            "information-gain feature geometry."
        )
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=DEFAULT_PREDICTIONS_PATH,
    )
    parser.add_argument(
        "--true-information-gain",
        type=float,
        default=8.0,
    )
    parser.add_argument(
        "--true-inspection-cost",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--true-answer-utility",
        type=float,
        default=5.0,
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
        "--rollouts-per-episode",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--inverse-temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument("--seed", type=int, default=17)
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
        default=Path(
            "outputs/inference/recovery_real_features"
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
    )
    return parser.parse_args()


def run_real_feature_recovery(
    forced_records: tuple[ForcedEvidenceRecord, ...],
    true_weights: RewardWeights,
    candidates: tuple[RewardWeights, ...],
    rollouts_per_episode: int,
    inverse_temperature: float,
    seed: int,
    credible_mass: float,
    top_points: int,
) -> tuple[dict[str, Any], GridPosterior]:
    if not forced_records:
        raise ValueError(
            "forced-evidence records cannot be empty"
        )

    if true_weights not in candidates:
        raise ValueError(
            "true weights must be present in the candidate grid"
        )

    if (
        not math.isfinite(credible_mass)
        or not 0.0 < credible_mass < 1.0
    ):
        raise ValueError(
            "credible_mass must be between zero and one"
        )

    if top_points <= 0:
        raise ValueError("top_points must be positive")

    episodes = tuple(
        record.episode for record in forced_records
    )
    pairs = sample_demonstration_dataset(
        episodes=episodes,
        weights=true_weights,
        rollouts_per_episode=rollouts_per_episode,
        seed=seed,
        inverse_temperature=inverse_temperature,
    )
    posterior = infer_grid_posterior(
        pairs=pairs,
        candidates=candidates,
        inverse_temperature=inverse_temperature,
    )
    ordered_points = tuple(
        sorted(
            posterior.points,
            key=lambda point: point.posterior_probability,
            reverse=True,
        )
    )
    true_rank = next(
        rank
        for rank, point in enumerate(
            ordered_points,
            start=1,
        )
        if point.weights == true_weights
    )
    intervals = {
        name: posterior.credible_interval(
            name,
            credible_mass,
        )
        for name in WEIGHT_NAMES
    }
    axes = _grid_axes(candidates)
    boundaries = _boundary_diagnostics(
        posterior.map_weights,
        axes,
    )
    sampled_inspection_counts = Counter(
        demonstration.inspection_count
        for _, demonstration in pairs
    )
    category_counts = Counter(
        episode.category for episode in episodes
    )

    summary = {
        "run": {
            "feature_source": "real_forced_evidence_predictions",
            "seed": seed,
            "inverse_temperature": inverse_temperature,
            "rollouts_per_episode": rollouts_per_episode,
            "episode_count": len(episodes),
            "demonstration_count": len(pairs),
            "decision_count": sum(
                len(demonstration.actions)
                for _, demonstration in pairs
            ),
            "grid_size": len(candidates),
            "credible_mass": credible_mass,
        },
        "real_feature_geometry": {
            "category_counts": dict(
                sorted(category_counts.items())
            ),
            "sampled_inspection_counts": {
                str(count): frequency
                for count, frequency in sorted(
                    sampled_inspection_counts.items()
                )
            },
        },
        "true_weights": _weights_record(true_weights),
        "recovery": {
            "map_weights": _weights_record(
                posterior.map_weights
            ),
            "posterior_mean_weights": _weights_record(
                posterior.mean_weights
            ),
            "map_exact_recovery": (
                posterior.map_weights == true_weights
            ),
            "true_weight_rank": true_rank,
            "true_weight_probability": (
                posterior.probability_for(true_weights)
            ),
            "absolute_mean_error": {
                name: abs(
                    getattr(posterior.mean_weights, name)
                    - getattr(true_weights, name)
                )
                for name in WEIGHT_NAMES
            },
            "credible_intervals": {
                name: {
                    "mass": credible_mass,
                    "lower": interval[0],
                    "upper": interval[1],
                    "contains_true": (
                        interval[0]
                        <= getattr(true_weights, name)
                        <= interval[1]
                    ),
                }
                for name, interval in intervals.items()
            },
            "boundary_diagnostics": boundaries,
            "warnings": [
                (
                    f"MAP {name} lies on the {diagnostic['boundary']} grid boundary"
                )
                for name, diagnostic in boundaries.items()
                if diagnostic["on_boundary"]
            ],
        },
        "grid": axes,
        "top_posterior_points": [
            _posterior_point_record(rank, point)
            for rank, point in enumerate(
                ordered_points[:top_points],
                start=1,
            )
        ],
    }
    return summary, posterior


def write_real_feature_recovery_results(
    summary: dict[str, Any],
    posterior: GridPosterior,
    run_directory: Path,
) -> tuple[Path, Path]:
    run_directory.mkdir(parents=True, exist_ok=True)
    summary_path = run_directory / "summary.json"
    posterior_path = run_directory / "posterior.jsonl"
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    ordered_points = sorted(
        posterior.points,
        key=lambda point: point.posterior_probability,
        reverse=True,
    )
    posterior_path.write_text(
        "".join(
            json.dumps(_posterior_point_record(rank, point))
            + "\n"
            for rank, point in enumerate(
                ordered_points,
                start=1,
            )
        ),
        encoding="utf-8",
    )
    return summary_path, posterior_path


def _weights_record(
    weights: RewardWeights,
) -> dict[str, float]:
    return {
        name: getattr(weights, name)
        for name in WEIGHT_NAMES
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


def _boundary_diagnostics(
    weights: RewardWeights,
    axes: dict[str, list[float]],
) -> dict[str, dict[str, object]]:
    diagnostics: dict[str, dict[str, object]] = {}
    for name, values in axes.items():
        value = getattr(weights, name)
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
        diagnostics[name] = {
            "value": value,
            "on_boundary": boundary is not None,
            "boundary": boundary,
        }
    return diagnostics


def _number_token(value: float) -> str:
    return (
        format(value, "g")
        .replace("-", "m")
        .replace(".", "p")
    )


def real_feature_recovery_run_name(
    true_weights: RewardWeights,
    inverse_temperature: float,
    seed: int,
    rollouts_per_episode: int,
) -> str:
    return (
        f"ig_{_number_token(true_weights.information_gain)}"
        f"_cost_{_number_token(true_weights.inspection_cost)}"
        f"_answer_{_number_token(true_weights.answer_utility)}"
        f"_beta_{_number_token(inverse_temperature)}"
        f"_seed_{seed}"
        f"_rollouts_{rollouts_per_episode}"
    )


def main() -> None:
    args = parse_args()
    forced_records = load_forced_evidence_records(
        args.predictions_path
    )
    true_weights = RewardWeights(
        information_gain=args.true_information_gain,
        inspection_cost=args.true_inspection_cost,
        answer_utility=args.true_answer_utility,
    )
    candidates = make_weight_grid(
        information_gain_values=(
            args.information_gain_grid
        ),
        inspection_cost_values=(args.inspection_cost_grid),
        answer_utility_values=(args.answer_utility_grid),
    )
    summary, posterior = run_real_feature_recovery(
        forced_records=forced_records,
        true_weights=true_weights,
        candidates=candidates,
        rollouts_per_episode=(args.rollouts_per_episode),
        inverse_temperature=args.inverse_temperature,
        seed=args.seed,
        credible_mass=args.credible_mass,
        top_points=args.top_points,
    )
    summary["input"] = {
        "predictions_path": str(
            args.predictions_path.resolve()
        )
    }
    run_name = args.run_name or (
        real_feature_recovery_run_name(
            true_weights=true_weights,
            inverse_temperature=args.inverse_temperature,
            seed=args.seed,
            rollouts_per_episode=(
                args.rollouts_per_episode
            ),
        )
    )
    summary_path, posterior_path = (
        write_real_feature_recovery_results(
            summary=summary,
            posterior=posterior,
            run_directory=args.output_dir / run_name,
        )
    )
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "posterior_path": str(posterior_path),
                **summary["recovery"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
