"""Compare BIRL with simpler models of the inspect-or-answer decisions.

Every model gives a probability for each legal action at each visited state,
and is scored by the held-out mean log probability of the action Qwen took.

Models
------
base_rate        P(inspect | level) = training frequency (add-0.5 smoothing).
threshold        P(inspect) = sigmoid(a_l + b_l * entropy), per level.
logistic         P(inspect) = sigmoid(w_l . [1, entropy, top prob, margin,
                 spatial]), per level, ridge-penalised.
birl_all         BIRL MAP fitted on all decisions (hard likelihood).
birl_levels12    BIRL MAP fitted on Level 1-2 decisions only.
birl_levels12_by_category
                 Level 1-2 BIRL fitted separately for attribute and spatial.
*_pp             Same BIRL fits, posterior predictive instead of MAP.

The three non-BIRL models choose among answers with the forced-answer belief
raised to a fitted power: q_k proportional to p_k ** tau, so P(answer k) =
(1 - P(inspect)) * q_k. BIRL scores answers with its own Boltzmann policy.

Scores (mean log probability per decision, higher is better):
  full_all       every decision, full action
  full_l12       Level 1 and 2 decisions, full action
  stop_l0        Level 0 inspect-vs-answer only (answers merged)
  stop_l1        Level 1 inspect-vs-answer only (answers merged)
  answer_choice  which answer, given that Qwen answered (any level)

Evaluated on the fit_birl split (135/34, seed 42) and with 5-fold
cross-validation stratified by category (every question is tested once).

Usage:
    PYTHONPATH=src:. uv run python scripts/compare_baselines.py
"""

import argparse
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from birl_multimodal_agents.irl.data import load_observed_inference_records
from birl_multimodal_agents.irl.evaluation import split_observed_records
from birl_multimodal_agents.irl.posterior import make_weight_grid
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood
from birl_multimodal_agents.trajectories.schema import INSPECT_ACTION
from scripts.fit_birl_level_sensitivity import (
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_ROLLOUTS_PATH,
    axis,
)

EPSILON = 1e-12
SCORES = ("full_all", "full_l12", "stop_l0", "stop_l1", "answer_choice")


# ---------------------------------------------------------------- decisions


@dataclass(frozen=True)
class Decision:
    question: int          # index into the record list
    sample_id: str
    category: str
    level: int
    actions: tuple[str, ...]
    chosen: int            # index into actions
    probabilities: np.ndarray  # forced-answer belief at this level
    entropy: float

    @property
    def can_inspect(self) -> bool:
        return INSPECT_ACTION in self.actions

    @property
    def inspected(self) -> bool:
        return self.actions[self.chosen] == INSPECT_ACTION

    def features(self) -> np.ndarray:
        p = np.sort(self.probabilities)[::-1]
        return np.asarray(
            [1.0, self.entropy, p[0], p[0] - p[1], float(self.category == "relative_position")]
        )


def build_decisions(records) -> list[Decision]:
    decisions = []
    for q, r in enumerate(records):
        episode = r.forced_evidence.episode
        for level, action in enumerate(r.demonstration.actions):
            state = episode.state_at(level)
            actions = tuple(state.available_actions)
            decisions.append(
                Decision(
                    question=q,
                    sample_id=episode.sample_id,
                    category=episode.category,
                    level=level,
                    actions=actions,
                    chosen=actions.index(action),
                    probabilities=np.asarray(state.answer_probabilities, dtype=float),
                    entropy=state.normalized_entropy,
                )
            )
    return decisions


# ---------------------------------------------------------------- scoring


def score(decisions: Sequence[Decision], log_policy: Callable[[Decision], np.ndarray]) -> dict[str, Any]:
    """Mean log probability per decision for each score definition."""
    buckets: dict[str, list[float]] = {name: [] for name in SCORES}
    for d in decisions:
        logp = log_policy(d)
        buckets["full_all"].append(float(logp[d.chosen]))
        if d.level >= 1:
            buckets["full_l12"].append(float(logp[d.chosen]))
        p_inspect = 0.0
        if d.can_inspect:
            p_inspect = float(np.exp(logp[d.actions.index(INSPECT_ACTION)]))
            p_inspect = min(max(p_inspect, EPSILON), 1 - EPSILON)
            binary = np.log(p_inspect) if d.inspected else np.log(1 - p_inspect)
            buckets[f"stop_l{d.level}"].append(float(binary))
        if not d.inspected:
            buckets["answer_choice"].append(float(logp[d.chosen] - np.log(1 - p_inspect)))
    return {
        name: {"mean": float(np.mean(v)) if v else None, "n": len(v), "values": v}
        for name, v in buckets.items()
    }


# ---------------------------------------------------------------- simple models


def fit_answer_temperature(train: Sequence[Decision]) -> float:
    """tau maximising the likelihood of the chosen answer given that Qwen answered."""
    answered = [d for d in train if not d.inspected]
    grid = np.exp(np.linspace(np.log(0.05), np.log(5.0), 200))
    best, best_ll = 1.0, -np.inf
    for tau in grid:
        ll = 0.0
        for d in answered:
            logits = tau * np.log(np.clip(d.probabilities, EPSILON, None))
            logits -= logits.max()
            k = d.chosen - (1 if d.can_inspect else 0)
            ll += logits[k] - np.log(np.exp(logits).sum())
        if ll > best_ll:
            best, best_ll = float(tau), ll
    return best


def answer_log_probs(d: Decision, tau: float) -> np.ndarray:
    logits = tau * np.log(np.clip(d.probabilities, EPSILON, None))
    logits -= logits.max()
    return logits - np.log(np.exp(logits).sum())


def compose(d: Decision, p_inspect: float, tau: float) -> np.ndarray:
    answers = answer_log_probs(d, tau)
    if not d.can_inspect:
        return answers
    p = min(max(p_inspect, EPSILON), 1 - EPSILON)
    return np.concatenate([[np.log(p)], np.log(1 - p) + answers])


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge logistic regression by Newton steps (intercept not penalised)."""
    w = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], ridge)
    penalty[0] = 1e-6
    for _ in range(100):
        p = 1 / (1 + np.exp(-x @ w))
        gradient = x.T @ (y - p) - penalty * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def sigmoid(z: float) -> float:
    return float(1 / (1 + np.exp(-z)))


def make_simple_models(train: Sequence[Decision], ridge: float) -> dict[str, Callable[[Decision], np.ndarray]]:
    tau = fit_answer_temperature(train)
    models: dict[str, Callable[[Decision], np.ndarray]] = {}

    rates = {}
    for level in (0, 1):
        ds = [d for d in train if d.level == level and d.can_inspect]
        rates[level] = (sum(d.inspected for d in ds) + 0.5) / (len(ds) + 1.0)
    models["base_rate"] = lambda d: compose(d, rates.get(d.level, 0.0), tau)

    for name, columns in (("threshold", [0, 1]), ("logistic", [0, 1, 2, 3, 4])):
        weights = {}
        for level in (0, 1):
            ds = [d for d in train if d.level == level and d.can_inspect]
            x = np.asarray([d.features()[columns] for d in ds])
            y = np.asarray([float(d.inspected) for d in ds])
            weights[level] = fit_logistic(x, y, ridge)

        def model(d, weights=weights, columns=columns):
            if not d.can_inspect:
                return compose(d, 0.0, tau)
            return compose(d, sigmoid(d.features()[columns] @ weights[d.level]), tau)

        models[name] = model
    models["_tau"] = tau  # type: ignore[assignment]
    return models


# ---------------------------------------------------------------- BIRL models


class BIRLPolicies:
    """Per-decision log policies for every grid candidate, computed once."""

    def __init__(self, records, candidates):
        episodes = tuple(r.forced_evidence.episode for r in records)
        self.model = VectorizedHardLikelihood(episodes=episodes, candidates=candidates)
        self.candidates = candidates

    def log_policy(self, d: Decision) -> np.ndarray:
        # shape [candidate, action]
        return self.model._log_policies[d.question][d.level]

    def train_log_likelihood(self, train: Sequence[Decision], levels: Sequence[int]) -> np.ndarray:
        total = np.zeros(len(self.candidates))
        for d in train:
            if d.level in levels:
                total += self.log_policy(d)[:, d.chosen]
        return total


def make_birl_models(policies: BIRLPolicies, train: Sequence[Decision]) -> dict[str, Callable[[Decision], np.ndarray]]:
    models: dict[str, Callable[[Decision], np.ndarray]] = {}

    def map_and_posterior(ll: np.ndarray):
        index = int(np.argmax(ll))
        w = np.exp(ll - ll.max())
        return index, w / w.sum()

    for name, levels in (("birl_all", (0, 1, 2)), ("birl_levels12", (1, 2))):
        index, posterior = map_and_posterior(policies.train_log_likelihood(train, levels))
        models[name] = lambda d, i=index: policies.log_policy(d)[i]
        models[f"{name}_pp"] = lambda d, w=posterior: np.log(
            np.clip(w @ np.exp(policies.log_policy(d)), EPSILON, None)
        )
        models[f"_{name}_map"] = policies.candidates[index]  # type: ignore[assignment]

    by_category = {}
    for category in ("direct_attributes", "relative_position"):
        subset = [d for d in train if d.category == category]
        by_category[category] = map_and_posterior(policies.train_log_likelihood(subset, (1, 2)))[0]
    models["birl_levels12_by_category"] = lambda d: policies.log_policy(d)[by_category[d.category]]
    models["_birl_levels12_by_category_map"] = {  # type: ignore[assignment]
        c: policies.candidates[i] for c, i in by_category.items()
    }
    return models


# ---------------------------------------------------------------- evaluation

MODEL_ORDER = (
    "base_rate",
    "threshold",
    "logistic",
    "birl_all",
    "birl_all_pp",
    "birl_levels12",
    "birl_levels12_pp",
    "birl_levels12_by_category",
)
PARAMETERS = {
    "base_rate": "2 + tau",
    "threshold": "4 + tau",
    "logistic": "10 + tau",
    "birl_all": "3",
    "birl_all_pp": "3 (posterior)",
    "birl_levels12": "3",
    "birl_levels12_pp": "3 (posterior)",
    "birl_levels12_by_category": "6",
}


def evaluate_fold(decisions, train_q: set[int], policies, ridge) -> tuple[dict, dict]:
    train = [d for d in decisions if d.question in train_q]
    test = [d for d in decisions if d.question not in train_q]
    models = {**make_simple_models(train, ridge), **make_birl_models(policies, train)}
    scores = {name: score(test, models[name]) for name in MODEL_ORDER}
    fitted = {
        "answer_temperature": models["_tau"],
        "birl_all_map": models["_birl_all_map"].as_tuple(),
        "birl_levels12_map": models["_birl_levels12_map"].as_tuple(),
        "birl_levels12_by_category_map": {
            c: w.as_tuple() for c, w in models["_birl_levels12_by_category_map"].items()
        },
    }
    return scores, fitted


def stratified_folds(records, k: int, seed: int) -> list[set[int]]:
    rng = random.Random(seed)
    folds: list[set[int]] = [set() for _ in range(k)]
    for category in sorted({r.forced_evidence.episode.category for r in records}):
        indices = [i for i, r in enumerate(records) if r.forced_evidence.episode.category == category]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % k].add(index)
    return folds


def pooled(scores_by_fold: list[dict]) -> dict:
    out = {}
    for name in MODEL_ORDER:
        out[name] = {}
        for metric in SCORES:
            values = [v for fold in scores_by_fold for v in fold[name][metric]["values"]]
            out[name][metric] = {"mean": float(np.mean(values)) if values else None, "n": len(values), "values": values}
    return out


def paired_bootstrap(values_a, values_b, question_of, resamples: int, seed: int) -> list[float]:
    """90% interval of mean(a) - mean(b), resampling questions."""
    rng = np.random.default_rng(seed)
    questions = sorted(set(question_of))
    by_q: dict[int, list[int]] = {q: [] for q in questions}
    for i, q in enumerate(question_of):
        by_q[q].append(i)
    a, b = np.asarray(values_a), np.asarray(values_b)
    draws = []
    for _ in range(resamples):
        chosen = rng.choice(questions, size=len(questions), replace=True)
        idx = [i for q in chosen for i in by_q[q]]
        draws.append(a[idx].mean() - b[idx].mean())
    return [float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))]


def strip_values(scores: dict) -> dict:
    return {m: {k: {"mean": v["mean"], "n": v["n"]} for k, v in s.items()} for m, s in scores.items()}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions-path", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--rollouts-path", type=Path, default=DEFAULT_ROLLOUTS_PATH)
    parser.add_argument("--forced-probability-tolerance", type=float, default=1e-9)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference/baselines_comparison"))
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = load_observed_inference_records(
        args.predictions_path, args.rollouts_path, args.forced_probability_tolerance
    )
    decisions = build_decisions(records)
    candidates = make_weight_grid(
        information_gain_values=axis(0.0, 20.0, 0.5),
        inspection_cost_values=axis(-1.0, 3.0, 0.1),
        answer_utility_values=axis(0.0, 12.0, 0.5),
    )
    policies = BIRLPolicies(records, candidates)

    train_records, _ = split_observed_records(records, 0.2, args.seed)
    train_ids = {r.sample_id for r in train_records}
    train_q = {i for i, r in enumerate(records) if r.sample_id in train_ids}
    split_scores, split_fit = evaluate_fold(decisions, train_q, policies, args.ridge)

    folds = stratified_folds(records, args.folds, args.seed)
    fold_scores, fold_fits = [], []
    for fold in folds:
        s, f = evaluate_fold(decisions, set(range(len(records))) - fold, policies, args.ridge)
        fold_scores.append(s)
        fold_fits.append(f)
    cv = pooled(fold_scores)

    # paired bootstrap vs birl_levels12, cross-validated, by question
    test_questions = {metric: [] for metric in SCORES}
    for fold in folds:
        test = [d for d in decisions if d.question in fold]
        for metric in SCORES:
            for d in test:
                if (metric == "full_all"
                        or (metric == "full_l12" and d.level >= 1)
                        or (metric == f"stop_l{d.level}" and d.can_inspect)
                        or (metric == "answer_choice" and not d.inspected)):
                    test_questions[metric].append(d.question)
    comparisons = {}
    for name in MODEL_ORDER:
        if name == "birl_levels12":
            continue
        comparisons[name] = {
            metric: paired_bootstrap(
                cv[name][metric]["values"], cv["birl_levels12"][metric]["values"],
                test_questions[metric], args.bootstrap, args.seed,
            )
            for metric in SCORES
            if cv[name][metric]["n"]
        }

    return {
        "run": {
            "rollouts_path": str(args.rollouts_path),
            "predictions_path": str(args.predictions_path),
            "questions": len(records),
            "decisions": len(decisions),
            "grid_size": len(candidates),
            "folds": args.folds,
            "seed": args.seed,
            "ridge": args.ridge,
            "parameters": PARAMETERS,
        },
        "fixed_split": {"scores": strip_values(split_scores), "fitted": split_fit},
        "cross_validation": {"scores": strip_values(cv), "fitted_by_fold": fold_fits},
        "cv_difference_vs_birl_levels12_90pct": comparisons,
    }


def format_report(summary: dict[str, Any]) -> str:
    def table(scores: dict, title: str, diffs: dict | None = None) -> list[str]:
        lines = [f"## {title}", "",
                 "| Model | Params | Full, all levels | Full, Levels 1–2 | Stop at L0 | Stop at L1 | Answer choice |",
                 "|---|---|---:|---:|---:|---:|---:|"]
        for name in MODEL_ORDER:
            cells = []
            for metric in SCORES:
                value = scores[name][metric]["mean"]
                cell = "—" if value is None else f"{value:.3f}"
                if diffs and name in diffs and metric in diffs[name]:
                    lo, hi = diffs[name][metric]
                    cell += f" [{lo:+.3f}, {hi:+.3f}]"
                cells.append(cell)
            lines.append(f"| {name} | {PARAMETERS[name]} | " + " | ".join(cells) + " |")
        n = scores[MODEL_ORDER[0]]
        lines.append("")
        lines.append("Decisions scored: " + ", ".join(f"{m} {n[m]['n']}" for m in SCORES))
        return lines

    lines = table(summary["fixed_split"]["scores"], "Fixed split (135 train / 34 test)")
    lines += [""]
    lines += table(
        summary["cross_validation"]["scores"],
        "5-fold cross-validation (bracket: 90% interval of difference vs birl_levels12)",
        summary["cv_difference_vs_birl_levels12_90pct"],
    )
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
