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
from birl_multimodal_agents.irl.features import RewardWeights
from birl_multimodal_agents.irl.planning import plan_episode
from birl_multimodal_agents.irl.schema import EvidenceState, InferenceEpisode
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
        "--conditions",
        nargs="+",
        default=None,
        help=(
            "Analyse only the named conditions under --greedy-root, e.g. "
            "--conditions no_level_counter unnumbered_inspect."
        ),
    )
    parser.add_argument(
        "--inspection-cost-max",
        type=float,
        default=3.0,
        help="Upper end of the inspection-cost grid (step 0.1, from -1).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        action="append",
        metavar=("TREATMENT", "CONTROL"),
        default=None,
        help=(
            "Paired comparisons to report (cost/utility ratio bootstrap and a "
            "McNemar test on Level 0 inspection). Defaults to "
            "stated_cost_high vs stated_cost_low and no_level_counter vs "
            "default when present."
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


def temperature_scale(probabilities: Sequence[float], temperature: float) -> tuple[float, ...]:
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-12, None)) / temperature
    logits -= logits.max()
    scaled = np.exp(logits)
    return tuple(float(x) for x in scaled / scaled.sum())


def fit_level0_temperature(records) -> float:
    """One temperature for the Level 0 forced-answer beliefs, minimising NLL of the true answer.

    This is a diagnostic: it uses the true answers, so it says what a calibrated
    Level 0 belief would look like, not what the agent could know.
    """
    grid = np.exp(np.linspace(np.log(0.5), np.log(50.0), 300))
    beliefs = [r.forced_evidence.episode.state_at(0).answer_probabilities for r in records]
    answers = [r.forced_evidence.answer_index for r in records]

    def nll(t: float) -> float:
        return -float(np.mean([np.log(max(temperature_scale(p, t)[y], 1e-12)) for p, y in zip(beliefs, answers)]))

    return float(min(grid, key=nll))


def predicted_level0_inspection_with_beliefs(episodes, weights: RewardWeights, temperature: float) -> float:
    """Mean Level 0 INSPECT probability when Level 0 beliefs are temperature-scaled."""
    rates = []
    for episode in episodes:
        level0 = episode.state_at(0)
        scaled = InferenceEpisode(
            sample_id=episode.sample_id,
            category=episode.category,
            states=(
                EvidenceState(0, temperature_scale(level0.answer_probabilities, temperature)),
                episode.state_at(1),
                episode.state_at(2),
            ),
        )
        level = plan_episode(scaled, weights).level_at(0)
        rates.append(next(a.probability for a in level.action_values if a.action == INSPECT_ACTION))
    return float(np.mean(rates))


def fit_condition(records, model, candidates, grid_axes, train_ids, args, level0_temperature=None) -> dict[str, Any]:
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
            "map_predicted_level0_inspection_rate_calibrated_beliefs": (
                None
                if level0_temperature is None
                else predicted_level0_inspection_with_beliefs(
                    [r.forced_evidence.episode for r in records],
                    posterior.map_weights,
                    level0_temperature,
                )
            ),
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


def level0_mcnemar(treatment, control) -> dict[str, Any]:
    """Exact two-sided McNemar test on the Level 0 inspect decision (paired by question)."""
    inspect = lambda recs: {
        r.forced_evidence.episode.sample_id: r.demonstration.actions[0] == INSPECT_ACTION for r in recs
    }
    t, c = inspect(treatment), inspect(control)
    stopped = sum(1 for k in c if c[k] and not t[k])   # inspected under control, answered under treatment
    started = sum(1 for k in c if t[k] and not c[k])
    n = stopped + started
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(stopped, started) + 1)) / 2**n)
    return {"inspect_to_answer": stopped, "answer_to_inspect": started, "p_value": p}


def action_agreement(a, b) -> dict[str, Any]:
    by_id = {r.forced_evidence.episode.sample_id: r.demonstration.actions for r in b}
    differ = [
        r.forced_evidence.episode.sample_id for r in a
        if by_id[r.forced_evidence.episode.sample_id] != r.demonstration.actions
    ]
    return {"identical": len(a) - len(differ), "total": len(a), "differ": differ}


# ---------------------------------------------------------------- main


def run(args: argparse.Namespace) -> dict[str, Any]:
    known = {
        **CONDITIONS,
        **LEVEL_COUNTER_ABLATION,
        "unnumbered_inspect": "unnumbered_inspect/all",
    }
    if args.conditions:
        unknown = [name for name in args.conditions if name not in known]
        if unknown:
            raise ValueError(f"unknown conditions: {unknown}")
        active_conditions = {name: known[name] for name in args.conditions}
    else:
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
        "inspection_cost": axis(-1.0, args.inspection_cost_max, 0.1),
        "answer_utility": axis(0.0, 12.0, 0.5),
    }
    candidates = make_weight_grid(
        information_gain_values=grid_axes["information_gain"],
        inspection_cost_values=grid_axes["inspection_cost"],
        answer_utility_values=grid_axes["answer_utility"],
    )
    reference = next(iter(records.values()))
    episodes = tuple(r.forced_evidence.episode for r in reference)
    model = VectorizedHardLikelihood(episodes=episodes, candidates=candidates)
    train, _ = split_observed_records(reference, args.test_fraction, args.split_seed)
    train_ids = {r.forced_evidence.episode.sample_id for r in train}

    level0_temperature = fit_level0_temperature(reference)
    conditions: dict[str, Any] = {}
    matrices: dict[str, dict[str, np.ndarray]] = {}
    for name, recs in records.items():
        ordered = sorted(recs, key=lambda r: [e.sample_id for e in episodes].index(r.forced_evidence.episode.sample_id))
        fits, mats = fit_condition(ordered, model, candidates, grid_axes, train_ids, args, level0_temperature)
        matrices[name] = mats
        conditions[name] = {"behaviour": behaviour(ordered), "fits": fits}

    pairs = args.compare or [
        pair
        for pair in (("stated_cost_high", "stated_cost_low"), ("no_level_counter", "default"))
        if pair[0] in records and pair[1] in records
    ]
    comparisons = {}
    for treatment, control in pairs:
        comparisons[f"{treatment}_vs_{control}"] = {
            "cost_to_utility_ratio_difference": {
                fit_name: paired_ratio_difference(
                    matrices[treatment][fit_name],
                    matrices[control][fit_name],
                    candidates,
                    args.bootstrap,
                    args.seed,
                    args.credible_mass,
                )
                for fit_name in FITS
            },
            "level0_inspection_mcnemar": level0_mcnemar(records[treatment], records[control]),
        }
    return {
        "run": {
            "grid": {k: [v[0], v[-1], len(v)] for k, v in grid_axes.items()},
            "grid_size": len(candidates),
            "bootstrap_resamples": args.bootstrap,
            "credible_mass": args.credible_mass,
            "split": {"test_fraction": args.test_fraction, "seed": args.split_seed, "train_questions": len(train_ids)},
            "features": str(args.predictions_path),
            "level0_belief_temperature": level0_temperature,
        },
        "control_reproducibility": (
            action_agreement(records["default"], records["original"])
            if "default" in records and "original" in records
            else None
        ),
        "forced_probability_drift": {
            name: forced_probability_drift(args.greedy_root / sub / "rollouts.jsonl", args.predictions_path)
            for name, sub in active_conditions.items()
        },
        "conditions": conditions,
        "comparisons": comparisons,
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
                  "| Condition | MAP | Posterior mean | 90% cost | Bootstrap MAP cost | cost/utility (mean) | Pred. L0 inspect | Pred. L0 inspect, calibrated L0 beliefs | Held-out score |",
                  "|---|---|---|---|---|---:|---:|---:|---:|"]
        for name, c in summary["conditions"].items():
            f = c["fits"][fit]
            m, mu = f["map"], f["posterior_mean"]
            ci, bc = f["credible_intervals"]["inspection_cost"], f["question_bootstrap"]["map_intervals"]["inspection_cost"]
            lines.append(
                f"| {name} | ({m['information_gain']:g}, {m['inspection_cost']:g}, {m['answer_utility']:g}) | "
                f"({mu['information_gain']:.1f}, {mu['inspection_cost']:.2f}, {mu['answer_utility']:.1f}) | "
                f"[{ci[0]:g}, {ci[1]:g}] | [{bc[0]:.2g}, {bc[1]:.2g}] | {fmt(f['cost_to_utility_ratio']['posterior_mean'], 3)} | "
                f"{fmt(f['map_predicted_level0_inspection_rate'])} | "
                f"{fmt(f['map_predicted_level0_inspection_rate_calibrated_beliefs'])} | "
                f"{fmt(f['held_out']['test_mean_log_score'], 3)} |")
    for name, comparison in summary["comparisons"].items():
        lines += ["", f"## {name}", ""]
        mc = comparison["level0_inspection_mcnemar"]
        lines.append(f"- Level 0 inspect → answer: {mc['inspect_to_answer']}; answer → inspect: "
                     f"{mc['answer_to_inspect']}; exact McNemar p = {mc['p_value']:.2g}")
        for fit, t in comparison["cost_to_utility_ratio_difference"].items():
            lines.append(f"- cost/utility difference, {fit}: {t['difference']:+.3f}, 90% "
                         f"[{t['interval'][0]:+.3f}, {t['interval'][1]:+.3f}], positive in "
                         f"{100*t['fraction_positive']:.0f}% of resamples")
    lines += ["", "Forced-answer drift vs baseline (max abs diff; states > 0.01; answer changes):"]
    for name, d in summary["forced_probability_drift"].items():
        lines.append(f"- {name}: {d['max_abs_difference']:.3g}; {d['states_over_0.01']}/{d['states']}; {d['predicted_answer_changes']}")
    cr = summary["control_reproducibility"]
    if cr:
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
