"""Analyze the prompt-sensitivity runs against docs/prompt_sensitivity_plan.md.

For every original condition (default rerun, answer_first, stated_cost_low,
stated_cost_high, confidence, and the original greedy run) this reports:

- behaviour: Level 0 / Level 1 inspection rates (overall and by category),
  mean inspections, accuracy, and the point-biserial correlation between the
  Level 1 forced-answer entropy and the Level 1 inspect decision;
- hard-action BIRL on one shared grid, fitted on all levels and on Levels 1-2
  only, with credible and question-bootstrap intervals, the Level 0 gap, and the
  cost-to-utility ratio;
- held-out mean log score per decision (train/test split as in fit_birl.py);
- a paired question bootstrap of the stated_cost_high minus stated_cost_low
  cost-to-utility ratio (the plan's primary validity test).

Reward features always come from the forced-evidence baseline file, so every
condition is fitted on identical states.

Usage:
    PYTHONPATH=src uv run python scripts/analyze_prompt_sensitivity.py
"""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from birl_multimodal_agents.irl.data import load_observed_inference_records
from birl_multimodal_agents.irl.evaluation import split_observed_records
from birl_multimodal_agents.irl.posterior import (
    infer_grid_posterior_from_log_likelihoods,
    make_weight_grid,
)
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood
from birl_multimodal_agents.trajectories.schema import INSPECT_ACTION
from scripts.fit_birl_level_sensitivity import (
    DEFAULT_PREDICTIONS_PATH,
    WEIGHT_NAMES,
    axis,
    bootstrap_question_resamples,
    per_episode_log_likelihoods,
    predicted_level0_inspection,
)

GREEDY_ROOT = Path(
    "outputs/trajectories/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy"
)
CONDITIONS: dict[str, str] = {
    "original": "all",
    "default": "default/all",
    "answer_first": "answer_first/all",
    "stated_cost_low": "stated_cost_low/all",
    "stated_cost_high": "stated_cost_high/all",
    "confidence": "confidence/all",
}
LEVEL_COUNTER_ABLATION = {
    "no_level_counter": "no_level_counter/all",
}
FITS: dict[str, tuple[int, ...]] = {"all_levels": (0, 1, 2), "levels_1_2": (1, 2)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--greedy-root", type=Path, default=GREEDY_ROOT)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument(
        "--forced-probability-tolerance",
        type=float,
        default=0.2,
        help="Allowed bf16 drift between each run's forced-answer pass and the baseline file.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--credible-mass", type=float, default=0.9)
    parser.add_argument(
        "--include-level-counter-ablation",
        action="store_true",
        help=(
            "Include the no_level_counter follow-up condition. "
            "Requires its completed rollout file."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/inference/prompt_sensitivity")
    )
    return parser.parse_args(argv)


# ---------------------------------------------------------------- behaviour


def point_biserial(x: Sequence[float], y: Sequence[int]) -> float | None:
    if len(x) < 3 or len(set(y)) < 2:
        return None
    xs, ys = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(np.corrcoef(xs, ys)[0, 1])


def behaviour(records) -> dict[str, Any]:
    def rates(subset) -> dict[str, Any]:
        n = len(subset)
        l0_inspect = [r for r in subset if r.demonstration.actions[0] == INSPECT_ACTION]
        l1_decisions = [r for r in l0_inspect if len(r.demonstration.actions) >= 2]
        l1_inspect = [r for r in l1_decisions if r.demonstration.actions[1] == INSPECT_ACTION]
        inspections = [
            sum(a == INSPECT_ACTION for a in r.demonstration.actions) for r in subset
        ]
        entropies = [r.forced_evidence.episode.state_at(1).normalized_entropy for r in l1_decisions]
        indicators = [int(r.demonstration.actions[1] == INSPECT_ACTION) for r in l1_decisions]
        return {
            "questions": n,
            "level0_inspect_rate": len(l0_inspect) / n,
            "level1_inspect_rate": len(l1_inspect) / len(l1_decisions) if l1_decisions else None,
            "level1_decisions": len(l1_decisions),
            "mean_inspections": float(np.mean(inspections)),
            "accuracy": float(np.mean([r.terminal_correctness for r in subset])),
            "level1_entropy_inspect_correlation": point_biserial(entropies, indicators),
        }

    out = {"overall": rates(records)}
    for category in sorted({r.forced_evidence.episode.category for r in records}):
        out[category] = rates([r for r in records if r.forced_evidence.episode.category == category])
    return out


# ---------------------------------------------------------------- inference


def ratio(weights: dict[str, float]) -> float | None:
    utility = weights["answer_utility"]
    return None if utility == 0 else weights["inspection_cost"] / utility


def fit_condition(records, model, candidates, grid_axes, train_ids, args) -> dict[str, Any]:
    pairs = tuple((r.forced_evidence.episode, r.demonstration) for r in records)
    is_train = np.asarray([e.sample_id in train_ids for e, _ in pairs])
    result: dict[str, Any] = {}
    matrices: dict[str, np.ndarray] = {}
    for fit_name, levels in FITS.items():
        matrix = per_episode_log_likelihoods(model, pairs, levels)
        matrices[fit_name] = matrix
        posterior = infer_grid_posterior_from_log_likelihoods(
            candidates=candidates, log_likelihoods=matrix.sum(axis=0)
        )
        map_w = {n: getattr(posterior.map_weights, n) for n in WEIGHT_NAMES}
        mean_w = {n: getattr(posterior.mean_weights, n) for n in WEIGHT_NAMES}
        intervals = {n: list(posterior.credible_interval(n, args.credible_mass)) for n in WEIGHT_NAMES}
        boundary = [
            n for n in WEIGHT_NAMES
            if intervals[n][0] == grid_axes[n][0] and grid_axes[n][0] != 0.0
            or intervals[n][1] == grid_axes[n][-1]
        ]
        decisions = [
            sum(1 for level, _ in enumerate(d.actions) if level in levels) for _, d in pairs
        ]
        # held-out: fit on train questions, score test decisions
        train_post = infer_grid_posterior_from_log_likelihoods(
            candidates=candidates, log_likelihoods=matrix[is_train].sum(axis=0)
        )
        map_index = candidates.index(train_post.map_weights)
        test_decisions = sum(d for d, t in zip(decisions, is_train) if not t)
        result[fit_name] = {
            "decision_count": int(sum(decisions)),
            "map": map_w,
            "posterior_mean": mean_w,
            "credible_intervals": intervals,
            "intervals_at_grid_edge": boundary,
            "cost_to_utility_ratio": {"posterior_mean": ratio(mean_w), "map": ratio(map_w)},
            "map_predicted_level0_inspection_rate": predicted_level0_inspection(
                model, candidates.index(posterior.map_weights)
            ),
            "question_bootstrap": bootstrap_question_resamples(
                matrix, candidates, args.bootstrap, args.seed, args.credible_mass
            ),
            "held_out": {
                "train_map": {n: getattr(train_post.map_weights, n) for n in WEIGHT_NAMES},
                "test_mean_log_score": float(matrix[~is_train, map_index].sum() / test_decisions),
                "test_decisions": int(test_decisions),
            },
        }
    return result, matrices


def paired_ratio_difference(
    matrix_high: np.ndarray,
    matrix_low: np.ndarray,
    candidates,
    resamples: int,
    seed: int,
    mass: float,
) -> dict[str, Any]:
    """Bootstrap questions jointly for both conditions; report the posterior-mean
    cost/utility ratio difference (high - low)."""
    weights = np.asarray([c.as_tuple() for c in candidates], dtype=float)

    def posterior_mean(log_likelihood: np.ndarray) -> np.ndarray:
        shifted = np.exp(log_likelihood - log_likelihood.max())
        return (shifted / shifted.sum()) @ weights

    def ratio_of(mean: np.ndarray) -> float:
        return mean[1] / mean[2]

    point = ratio_of(posterior_mean(matrix_high.sum(0))) - ratio_of(posterior_mean(matrix_low.sum(0)))
    rng = np.random.default_rng(seed)
    n = matrix_high.shape[0]
    draws = []
    for _ in range(resamples):
        counts = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(float)
        draws.append(
            ratio_of(posterior_mean(counts @ matrix_high)) - ratio_of(posterior_mean(counts @ matrix_low))
        )
    draws = np.asarray(draws)
    tail = (1 - mass) / 2
    return {
        "difference": float(point),
        "interval": [float(np.quantile(draws, tail)), float(np.quantile(draws, 1 - tail))],
        "fraction_positive": float(np.mean(draws > 0)),
        "resamples": resamples,
    }


def forced_probability_drift(rollouts_path: Path, predictions_path: Path) -> dict[str, Any]:
    base = {}
    for line in predictions_path.open(encoding="utf-8"):
        r = json.loads(line)
        base[(r["sample_id"], r["evidence"]["level"])] = r["prediction"]["probabilities"]
    diffs, changed = [], 0
    for line in rollouts_path.open(encoding="utf-8"):
        r = json.loads(line)
        for step in r["trajectory"]["steps"]:
            p = step["answer_uncertainty"]["probabilities"]
            q = base[(r["sample_id"], step["state"]["evidence_level"])]
            diffs.append(max(abs(a - b) for a, b in zip(p, q)))
            changed += int(np.argmax(p) != np.argmax(q))
    diffs = np.asarray(diffs)
    return {
        "states": int(diffs.size),
        "max_abs_difference": float(diffs.max()),
        "states_over_0.01": int((diffs > 0.01).sum()),
        "predicted_answer_changes": changed,
    }


def action_agreement(a, b) -> dict[str, Any]:
    by_id = {r.forced_evidence.episode.sample_id: r.demonstration.actions for r in b}
    differ = [
        r.forced_evidence.episode.sample_id for r in a
        if by_id[r.forced_evidence.episode.sample_id] != r.demonstration.actions
    ]
    return {"identical": len(a) - len(differ), "total": len(a), "differ": differ}


# ---------------------------------------------------------------- main


def run(args: argparse.Namespace) -> dict[str, Any]:
    active_conditions = dict(CONDITIONS)
    if args.include_level_counter_ablation:
        active_conditions.update(LEVEL_COUNTER_ABLATION)

    records = {
        name: load_observed_inference_records(
            args.predictions_path,
            args.greedy_root / sub / "rollouts.jsonl",
            forced_probability_tolerance=args.forced_probability_tolerance,
        )
        for name, sub in active_conditions.items()
    }
    grid_axes = {
        "information_gain": axis(0.0, 20.0, 0.5),
        "inspection_cost": axis(-1.0, 3.0, 0.1),
        "answer_utility": axis(0.0, 12.0, 0.5),
    }
    candidates = make_weight_grid(
        information_gain_values=grid_axes["information_gain"],
        inspection_cost_values=grid_axes["inspection_cost"],
        answer_utility_values=grid_axes["answer_utility"],
    )
    episodes = tuple(r.forced_evidence.episode for r in records["original"])
    model = VectorizedHardLikelihood(episodes=episodes, candidates=candidates)
    train, _ = split_observed_records(records["original"], args.test_fraction, args.split_seed)
    train_ids = {r.forced_evidence.episode.sample_id for r in train}

    conditions: dict[str, Any] = {}
    matrices: dict[str, dict[str, np.ndarray]] = {}
    for name, recs in records.items():
        ordered = sorted(recs, key=lambda r: [e.sample_id for e in episodes].index(r.forced_evidence.episode.sample_id))
        fits, mats = fit_condition(ordered, model, candidates, grid_axes, train_ids, args)
        matrices[name] = mats
        conditions[name] = {"behaviour": behaviour(ordered), "fits": fits}

    cost_test = {
        fit_name: paired_ratio_difference(
            matrices["stated_cost_high"][fit_name],
            matrices["stated_cost_low"][fit_name],
            candidates,
            args.bootstrap,
            args.seed,
            args.credible_mass,
        )
        for fit_name in FITS
    }
    return {
        "run": {
            "grid": {k: [v[0], v[-1], len(v)] for k, v in grid_axes.items()},
            "grid_size": len(candidates),
            "bootstrap_resamples": args.bootstrap,
            "credible_mass": args.credible_mass,
            "split": {"test_fraction": args.test_fraction, "seed": args.split_seed, "train_questions": len(train_ids)},
            "features": str(args.predictions_path),
        },
        "control_reproducibility": action_agreement(records["default"], records["original"]),
        "forced_probability_drift": {
            name: forced_probability_drift(args.greedy_root / sub / "rollouts.jsonl", args.predictions_path)
            for name, sub in active_conditions.items()
        },
        "conditions": conditions,
        "stated_cost_high_minus_low_ratio": cost_test,
    }


def fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return f"{value:.{digits}f}"


def format_report(summary: dict[str, Any]) -> str:
    lines = ["## Behaviour", "",
             "| Condition | L0 inspect | L1 inspect | Mean insp. | Accuracy | corr(H1, inspect) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, c in summary["conditions"].items():
        b = c["behaviour"]["overall"]
        lines.append(f"| {name} | {fmt(b['level0_inspect_rate'])} | {fmt(b['level1_inspect_rate'])} | "
                     f"{fmt(b['mean_inspections'])} | {fmt(b['accuracy'], 3)} | {fmt(b['level1_entropy_inspect_correlation'])} |")
    for fit in FITS:
        lines += ["", f"## BIRL: {fit}", "",
                  "| Condition | MAP | Posterior mean | 90% cost | Bootstrap MAP cost | cost/utility (mean) | Pred. L0 inspect | Held-out score |",
                  "|---|---|---|---|---|---:|---:|---:|"]
        for name, c in summary["conditions"].items():
            f = c["fits"][fit]
            m, mu = f["map"], f["posterior_mean"]
            ci, bc = f["credible_intervals"]["inspection_cost"], f["question_bootstrap"]["map_intervals"]["inspection_cost"]
            lines.append(
                f"| {name} | ({m['information_gain']:g}, {m['inspection_cost']:g}, {m['answer_utility']:g}) | "
                f"({mu['information_gain']:.1f}, {mu['inspection_cost']:.2f}, {mu['answer_utility']:.1f}) | "
                f"[{ci[0]:g}, {ci[1]:g}] | [{bc[0]:.2g}, {bc[1]:.2g}] | {fmt(f['cost_to_utility_ratio']['posterior_mean'], 3)} | "
                f"{fmt(f['map_predicted_level0_inspection_rate'])} | {fmt(f['held_out']['test_mean_log_score'], 3)} |")
    lines += ["", "## stated_cost_high − stated_cost_low (posterior-mean cost/utility)", ""]
    for fit, t in summary["stated_cost_high_minus_low_ratio"].items():
        lines.append(f"- {fit}: {t['difference']:+.3f}, 90% [{t['interval'][0]:+.3f}, {t['interval'][1]:+.3f}], "
                     f"positive in {100*t['fraction_positive']:.0f}% of resamples")
    lines += ["", "Forced-answer drift vs baseline (max abs diff; states > 0.01; answer changes):"]
    for name, d in summary["forced_probability_drift"].items():
        lines.append(f"- {name}: {d['max_abs_difference']:.3g}; {d['states_over_0.01']}/{d['states']}; {d['predicted_answer_changes']}")
    cr = summary["control_reproducibility"]
    lines += ["", f"Control rerun vs original: {cr['identical']}/{cr['total']} identical action sequences."]
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    summary = run(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    report = format_report(summary)
    (args.output_dir / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
