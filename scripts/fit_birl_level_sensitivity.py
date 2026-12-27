"""Level-sensitivity fit motivated by the calibration results.

At Level 0 the forced-answer belief is badly overconfident (ECE 0.37), yet the
greedy policy inspects in 166 of 169 episodes. Because answer utility uses that
belief, Level 0 decisions may push the fit toward a large information-gain
weight. This script fits the hard-action BIRL posterior three ways on all 169
questions:

    all      every observed decision (the main model)
    level1+  decisions at Levels 1 and 2 only (Level 0 decisions dropped)
    level0   Level 0 decisions only

The planner is unchanged: Q-values at Level 0 still look ahead to Levels 1
and 2. Only the likelihood terms are filtered. It also reports the Level 0
inspection probability each fit predicts, to compare with the observed 98%.

Usage:
    PYTHONPATH=src uv run python scripts/fit_birl_level_sensitivity.py
"""

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from birl_multimodal_agents.irl.data import load_observed_inference_records
from birl_multimodal_agents.irl.evaluation import split_observed_records
from birl_multimodal_agents.irl.features import RewardWeights
from birl_multimodal_agents.irl.likelihood import DemonstrationPair
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    infer_grid_posterior_from_log_likelihoods,
    make_weight_grid,
)
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood
from birl_multimodal_agents.trajectories.schema import INSPECT_ACTION

DEFAULT_PREDICTIONS_PATH = Path(
    "outputs/baselines/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
)
DEFAULT_ROLLOUTS_PATH = Path(
    "outputs/trajectories/qwen3_vl/vstar-evidence-v1/"
    "vstar_missing_reference_bbox/greedy/all/rollouts.jsonl"
)
LEVEL_SUBSETS: dict[str, tuple[int, ...]] = {
    "all": (0, 1, 2),
    "level1+": (1, 2),
    "level0": (0,),
}
WEIGHT_NAMES = ("information_gain", "inspection_cost", "answer_utility")


def axis(start: float, stop: float, step: float) -> tuple[float, ...]:
    count = int(round((stop - start) / step)) + 1
    return tuple(round(start + index * step, 10) for index in range(count))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--rollouts-path", type=Path, default=DEFAULT_ROLLOUTS_PATH)
    parser.add_argument(
        "--forced-probability-tolerance",
        type=float,
        default=1e-9,
        help="Allowed difference between the rollouts' forced-answer pass and the predictions file.",
    )
    parser.add_argument("--information-gain-grid", type=float, nargs=3, default=(0.0, 20.0, 0.5),
                        metavar=("START", "STOP", "STEP"))
    parser.add_argument("--inspection-cost-grid", type=float, nargs=3, default=(-1.0, 2.0, 0.1),
                        metavar=("START", "STOP", "STEP"))
    parser.add_argument("--answer-utility-grid", type=float, nargs=3, default=(0.0, 12.0, 0.5),
                        metavar=("START", "STOP", "STEP"))
    parser.add_argument("--inverse-temperature", type=float, default=1.0)
    parser.add_argument("--credible-mass", type=float, default=0.9)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/inference/real/level_sensitivity"))
    return parser.parse_args(argv)


def level_filtered_log_likelihoods(
    model: VectorizedHardLikelihood,
    pairs: Iterable[DemonstrationPair],
    levels: Sequence[int],
) -> tuple[np.ndarray, int]:
    """Dataset log likelihood per candidate using only decisions at `levels`.

    Uses the per-level log policies that VectorizedHardLikelihood precomputes.
    Returns the values and the number of decisions included.
    """
    allowed = set(levels)
    values = np.zeros(len(model.candidates), dtype=float)
    decisions = 0
    for episode, demonstration in pairs:
        demonstration.validate_for(episode)
        episode_index = model._episode_index[episode.sample_id]
        for level, action in enumerate(demonstration.actions):
            if level not in allowed:
                continue
            action_index = episode.state_at(level).available_actions.index(action)
            values += model._log_policies[episode_index][level][:, action_index]
            decisions += 1
    return values, decisions


def per_episode_log_likelihoods(
    model: VectorizedHardLikelihood,
    pairs: Sequence[DemonstrationPair],
    levels: Sequence[int],
) -> np.ndarray:
    """Matrix [episode, candidate] of log likelihoods using only `levels`."""
    allowed = set(levels)
    matrix = np.zeros((len(pairs), len(model.candidates)), dtype=float)
    for row, (episode, demonstration) in enumerate(pairs):
        episode_index = model._episode_index[episode.sample_id]
        for level, action in enumerate(demonstration.actions):
            if level in allowed:
                action_index = episode.state_at(level).available_actions.index(action)
                matrix[row] += model._log_policies[episode_index][level][:, action_index]
    return matrix


def bootstrap_question_resamples(
    matrix: np.ndarray,
    candidates: Sequence[RewardWeights],
    resamples: int,
    seed: int,
    mass: float,
) -> dict[str, Any]:
    """Resample questions with replacement and refit (uniform prior) each time.

    Reports equal-tailed intervals of the MAP and posterior-mean weights across
    resamples. This measures sensitivity to which questions are in the data,
    which the model-based credible interval does not.
    """
    rng = np.random.default_rng(seed)
    weights = np.asarray([c.as_tuple() for c in candidates], dtype=float)
    n = matrix.shape[0]
    maps, means = [], []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
        log_posterior = counts @ matrix
        log_posterior -= log_posterior.max()
        probabilities = np.exp(log_posterior)
        probabilities /= probabilities.sum()
        maps.append(weights[int(np.argmax(log_posterior))])
        means.append(probabilities @ weights)
    maps, means = np.asarray(maps), np.asarray(means)
    tail = (1.0 - mass) / 2.0
    return {
        "resamples": resamples,
        "seed": seed,
        "map_intervals": {
            name: [float(np.quantile(maps[:, i], tail)), float(np.quantile(maps[:, i], 1 - tail))]
            for i, name in enumerate(WEIGHT_NAMES)
        },
        "posterior_mean_intervals": {
            name: [float(np.quantile(means[:, i], tail)), float(np.quantile(means[:, i], 1 - tail))]
            for i, name in enumerate(WEIGHT_NAMES)
        },
    }


def predicted_level0_inspection(
    model: VectorizedHardLikelihood,
    candidate_index: int,
) -> float:
    """Mean Level 0 INSPECT probability over all questions for one candidate."""
    probabilities = []
    for episode_index, episode in enumerate(model.episodes):
        actions = episode.state_at(0).available_actions
        inspect_index = actions.index(INSPECT_ACTION)
        log_policy = model._log_policies[episode_index][0][candidate_index]
        probabilities.append(float(np.exp(log_policy[inspect_index])))
    return float(np.mean(probabilities))


def summarize_posterior(
    posterior: GridPosterior,
    model: VectorizedHardLikelihood,
    grid_axes: dict[str, tuple[float, ...]],
    credible_mass: float,
) -> dict[str, Any]:
    map_weights = posterior.map_weights
    mean_weights = posterior.mean_weights
    intervals = {
        name: list(posterior.credible_interval(name, credible_mass)) for name in WEIGHT_NAMES
    }
    boundary = {
        name: (
            getattr(map_weights, name) in (grid_axes[name][0], grid_axes[name][-1])
            or intervals[name][0] == grid_axes[name][0]
            or intervals[name][1] == grid_axes[name][-1]
        )
        for name in WEIGHT_NAMES
    }
    map_index = model.candidates.index(map_weights)
    return {
        "map": {name: getattr(map_weights, name) for name in WEIGHT_NAMES},
        "posterior_mean": {name: getattr(mean_weights, name) for name in WEIGHT_NAMES},
        "credible_intervals": intervals,
        "touches_grid_boundary": boundary,
        "map_predicted_level0_inspection_rate": predicted_level0_inspection(model, map_index),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = load_observed_inference_records(
        args.predictions_path,
        args.rollouts_path,
        forced_probability_tolerance=args.forced_probability_tolerance,
    )
    train, _ = split_observed_records(records, args.test_fraction, args.split_seed)
    train_ids = {r.forced_evidence.episode.sample_id for r in train}
    pairs = tuple((r.forced_evidence.episode, r.demonstration) for r in records)
    grid_axes = {
        "information_gain": axis(*args.information_gain_grid),
        "inspection_cost": axis(*args.inspection_cost_grid),
        "answer_utility": axis(*args.answer_utility_grid),
    }
    candidates: tuple[RewardWeights, ...] = make_weight_grid(
        information_gain_values=grid_axes["information_gain"],
        inspection_cost_values=grid_axes["inspection_cost"],
        answer_utility_values=grid_axes["answer_utility"],
    )
    model = VectorizedHardLikelihood(
        episodes=(episode for episode, _ in pairs),
        candidates=candidates,
        inverse_temperature=args.inverse_temperature,
    )
    observed_level0_inspection = sum(
        1 for _, d in pairs if d.actions[0] == INSPECT_ACTION
    ) / len(pairs)

    question_sets = {
        "all_169": [True] * len(pairs),
        "train_135": [episode.sample_id in train_ids for episode, _ in pairs],
    }
    fits: dict[str, Any] = {}
    for set_name, mask in question_sets.items():
        selected = tuple(pair for pair, keep in zip(pairs, mask) if keep)
        for name, levels in LEVEL_SUBSETS.items():
            matrix = per_episode_log_likelihoods(model, selected, levels)
            posterior = infer_grid_posterior_from_log_likelihoods(
                candidates=candidates,
                log_likelihoods=matrix.sum(axis=0),
            )
            decisions = sum(
                sum(1 for level, _ in enumerate(d.actions) if level in levels) for _, d in selected
            )
            fit = {
                "questions": set_name,
                "levels": list(levels),
                "question_count": len(selected),
                "decision_count": decisions,
                **summarize_posterior(posterior, model, grid_axes, args.credible_mass),
            }
            if args.bootstrap > 0 and name != "level0":
                fit["question_bootstrap"] = bootstrap_question_resamples(
                    matrix, candidates, args.bootstrap, args.bootstrap_seed, args.credible_mass
                )
            fits[f"{set_name}/{name}"] = fit

    return {
        "run": {
            "question_count": len(pairs),
            "inverse_temperature": args.inverse_temperature,
            "credible_mass": args.credible_mass,
            "grid_size": len(candidates),
            "grid": {name: [values[0], values[-1], len(values)] for name, values in grid_axes.items()},
            "prior": "uniform over grid",
            "question_sets": "all 169 questions, and the 135-question fit_birl train split",
            "split": {"test_fraction": args.test_fraction, "seed": args.split_seed},
            "bootstrap_resamples": args.bootstrap,
            "predictions_path": str(args.predictions_path),
            "rollouts_path": str(args.rollouts_path),
        },
        "observed_level0_inspection_rate": observed_level0_inspection,
        "fits": fits,
    }


def format_table(summary: dict[str, Any]) -> str:
    lines = [
        "| Fit | Decisions | MAP (gain, cost, utility) | Posterior mean | 90% gain | 90% cost | 90% utility | Bootstrap 90% of MAP gain / cost | Predicted L0 inspect (MAP) |",
        "|---|---:|---|---|---|---|---|---|---:|",
    ]
    for name, fit in summary["fits"].items():
        m, mean, ci = fit["map"], fit["posterior_mean"], fit["credible_intervals"]
        boot = "—"
        if "question_bootstrap" in fit:
            b = fit["question_bootstrap"]["map_intervals"]
            boot = (
                f"[{b['information_gain'][0]:g}, {b['information_gain'][1]:g}] / "
                f"[{b['inspection_cost'][0]:g}, {b['inspection_cost'][1]:g}]"
            )
        lines.append(
            f"| {name} | {fit['decision_count']} | "
            f"({m['information_gain']:g}, {m['inspection_cost']:g}, {m['answer_utility']:g}) | "
            f"({mean['information_gain']:.2f}, {mean['inspection_cost']:.2f}, {mean['answer_utility']:.2f}) | "
            f"[{ci['information_gain'][0]:g}, {ci['information_gain'][1]:g}] | "
            f"[{ci['inspection_cost'][0]:g}, {ci['inspection_cost'][1]:g}] | "
            f"[{ci['answer_utility'][0]:g}, {ci['answer_utility'][1]:g}] | "
            f"{boot} | "
            f"{fit['map_predicted_level0_inspection_rate']:.3f} |"
        )
    lines.append(f"\nObserved Level 0 inspection rate: {summary['observed_level0_inspection_rate']:.3f}")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summary = run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(format_table(summary))
    for name, fit in summary["fits"].items():
        if any(fit["touches_grid_boundary"].values()):
            print(f"WARNING: {name} touches the grid boundary: {fit['touches_grid_boundary']}")
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
