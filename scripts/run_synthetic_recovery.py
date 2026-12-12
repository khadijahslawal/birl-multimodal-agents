import argparse
import json
from pathlib import Path
from typing import Any

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    infer_grid_posterior,
    make_weight_grid,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate synthetic demonstrations and recover their known reward weights."
        )
    )
    parser.add_argument(
        "--true-information-gain",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--true-inspection-cost",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--true-answer-utility",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--information-gain-grid",
        type=float,
        nargs="+",
        default=(0.0, 1.0, 2.0),
    )
    parser.add_argument(
        "--inspection-cost-grid",
        type=float,
        nargs="+",
        default=(0.0, 0.5, 1.0),
    )
    parser.add_argument(
        "--answer-utility-grid",
        type=float,
        nargs="+",
        default=(1.0, 2.0, 3.0),
    )
    parser.add_argument(
        "--rollouts-per-episode",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--inverse-temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=17,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/inference/synthetic"
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help=(
            "Optional output-directory name."
            "A deterministic name is generated if omitted"
        )
    )

    return parser.parse_args()


def make_recovery_episodes() -> tuple[InferenceEpisode, ...]:
    """
    Construct episodes with varied information-gain patterns.

    The variation is intentional as constant entropy improvements would 
    make information gain and inspection cost difficult to separate.
    """
    return (
        _make_episode(
            sample_id="strong-improvement",
            probabilities=(
                (0.5, 0.5),
                (0.8, 0.2),
                (0.95, 0.05),
            ),
        ),
        _make_episode(
            sample_id="modest-improvement",
            probabilities=(
                (0.6, 0.4),
                (0.65, 0.35),
                (0.7, 0.3),
            ),
        ),
        _make_episode(
            sample_id="mixed-evidence",
            probabilities=(
                (0.9, 0.1),
                (0.6, 0.4),
                (0.95, 0.05),
            ),
        ),
        _make_episode(
            sample_id="four-choice",
            probabilities=(
                (0.25, 0.25, 0.25, 0.25),
                (0.55, 0.2, 0.15, 0.1),
                (0.8, 0.1, 0.06, 0.04),
            ),
        ),
    )


def run_synthetic_recovery(
        true_weights: RewardWeights,
        candidates: tuple[RewardWeights, ...],
        rollouts_per_episode: int,
        inverse_temperature: float,
        seed: int,
) -> dict[str, Any]:
    """
    Run one complete synthetic reward-recovery experiment.
    """
    if true_weights not in candidates:
        raise ValueError(
            "true weights must be present in the candidate grid"
        )

    episodes = make_recovery_episodes()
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

    return summarize_recovery(
        posterior=posterior,
        true_weights=true_weights,
        candidates=candidates,
        episode_count=len(episodes),
        demonstration_count=len(pairs),
        decision_count=sum(
            len(demonstration.actions)
            for _, demonstration in pairs
        ),
        rollouts_per_episode=rollouts_per_episode,
        inverse_temperature=inverse_temperature,
        seed=seed,
    ) 

def summarize_recovery(
    posterior: GridPosterior,
    true_weights: RewardWeights,
    candidates: tuple[RewardWeights, ...],
    episode_count: int,
    demonstration_count: int,
    decision_count: int,
    rollouts_per_episode: int,
    inverse_temperature: float,
    seed: int,
) -> dict[str, Any]:
    """
    Convert a recovery posterior into a JSON-safe record.
    """
    ordered_points = tuple(
        sorted(
            posterior.points,
            key=lambda point: (
                point.posterior_probability
            ),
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

    return {
        "run": {
            "seed": seed,
            "inverse_temperature": inverse_temperature,
            "rollouts_per_episode": (
                rollouts_per_episode
            ),
            "episode_count": episode_count,
            "demonstration_count": demonstration_count,
            "decision_count": decision_count,
            "grid_size": len(candidates),
        },
        "true_weights": _weights_to_record(
            true_weights
        ),
        "recovery": {
            "map_weights": _weights_to_record(
                posterior.map_weights
            ),
            "posterior_mean_weights": (
                _weights_to_record(
                    posterior.mean_weights
                )
            ),
            "map_exact_recovery": (
                posterior.map_weights
                == true_weights
            ),
            "true_weight_probability": (
                posterior.probability_for(
                    true_weights
                )
            ),
            "true_weight_rank": true_rank,
        },
        "grid": {
            "information_gain_values": sorted(
                {
                    weights.information_gain
                    for weights in candidates
                }
            ),
            "inspection_cost_values": sorted(
                {
                    weights.inspection_cost
                    for weights in candidates
                }
            ),
            "answer_utility_values": sorted(
                {
                    weights.answer_utility
                    for weights in candidates
                }
            ),
        },
        "posterior": {
            "points": [
                {
                    "rank": rank,
                    "weights": _weights_to_record(
                        point.weights
                    ),
                    "log_likelihood": (
                        point.log_likelihood
                    ),
                    "log_prior": point.log_prior,
                    "probability": (
                        point.posterior_probability
                    ),
                }
                for rank, point in enumerate(
                    ordered_points,
                    start=1,
                )
            ]
        },
    }


def write_recovery_summary(
    summary: dict[str, Any],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_path


def synthetic_run_name(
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


def _weights_to_record(
    weights: RewardWeights,
) -> dict[str, float]:
    return {
        "information_gain": (
            weights.information_gain
        ),
        "inspection_cost": (
            weights.inspection_cost
        ),
        "answer_utility": (
            weights.answer_utility
        ),
    }


def _number_token(value: float) -> str:
    return (
        format(value, "g")
        .replace("-", "m")
        .replace(".", "p")
    )


def _make_episode(
        sample_id: str,
        probabilities: tuple[tuple[float, ...], ...], 
) -> InferenceEpisode:
    return InferenceEpisode(
        sample_id=sample_id,
        category="synthetic",
        states = tuple(
            EvidenceState(
                evidence_level=evidence_level,
                answer_probabilities=level_probabilities,
            )
            for evidence_level, level_probabilities in enumerate(probabilities)
        ),
    )

def main() -> None:
    args = parse_args()

    true_weights = RewardWeights(
        information_gain=(
            args.true_information_gain
        ),
        inspection_cost=(
            args.true_inspection_cost
        ),
        answer_utility=(
            args.true_answer_utility
        ),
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

    summary = run_synthetic_recovery(
        true_weights=true_weights,
        candidates=candidates,
        rollouts_per_episode=(
            args.rollouts_per_episode
        ),
        inverse_temperature=(
            args.inverse_temperature
        ),
        seed=args.seed,
    )

    run_name = (
        args.run_name
        if args.run_name is not None
        else synthetic_run_name(
            true_weights=true_weights,
            inverse_temperature=(
                args.inverse_temperature
            ),
            seed=args.seed,
            rollouts_per_episode=(
                args.rollouts_per_episode
            ),
        )
    )
    summary_path = write_recovery_summary(
        summary=summary,
        output_path=(
            args.output_dir
            / run_name
            / "summary.json"
        ),
    )

    recovery = summary["recovery"]
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                **recovery,
            },
            indent=2,
        )
    )



if __name__ == "__main__":
    main()