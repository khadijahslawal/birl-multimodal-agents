"""Fit BIRL jointly with the agent's belief temperature (T0 at Level 0, T12 at Levels 1-2).

Two modes:

    # identifiability check on the real belief sequences
    PYTHONPATH=src:. uv run python scripts/fit_belief_temperature.py --recovery

    # real conditions: joint fit, consistency, Level 0 gap, 5-fold CV vs simple models
    PYTHONPATH=src:. uv run python scripts/fit_belief_temperature.py

See src/birl_multimodal_agents/irl/belief_temperature.py for the model.
Writes outputs/inference/belief_temperature/{recovery,real}/summary.json and report.md.
"""

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from birl_multimodal_agents.irl.belief_temperature import (
    iterate_temperature_policies,
    joint_posterior,
    marginal_interval,
    tempered_episode,
)
from birl_multimodal_agents.irl.data import (
    load_forced_evidence_records,
    load_observed_inference_records,
)
from birl_multimodal_agents.irl.features import RewardWeights
from birl_multimodal_agents.irl.posterior import make_weight_grid
from birl_multimodal_agents.irl.synthetic import sample_demonstration_dataset
from birl_multimodal_agents.trajectories.schema import INSPECT_ACTION
from scripts.compare_baselines import (
    build_decisions,
    make_simple_models,
    score,
    stratified_folds,
)
from scripts.fit_birl_level_sensitivity import DEFAULT_PREDICTIONS_PATH, axis

WEIGHT_NAMES = ("information_gain", "inspection_cost", "answer_utility")
LEVEL0_TEMPERATURES = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0)
LATER_TEMPERATURES = (0.5, 1.0, 2.0)

GREEDY = Path("outputs/trajectories/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy")
POD = Path("outputs/wording_resolution/level_counter_ablation")
POD_448 = POD / "baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
POD_896 = POD / "baselines/qwen3_vl/vstar-evidence-v1-level0-896/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
POD_GREEDY_448 = POD / "qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy"
POD_GREEDY_896 = POD / "qwen3_vl/vstar-evidence-v1-level0-896/vstar_missing_reference_bbox/greedy"

# name: (features file, rollouts file, label)
CONDITIONS: dict[str, tuple[Path, Path, str]] = {
    "original": (DEFAULT_PREDICTIONS_PATH, GREEDY / "all/rollouts.jsonl", "Original run, 448 px"),
    "default": (POD_448, POD_GREEDY_448 / "default/all/rollouts.jsonl", "Default prompt, 448 px"),
    "confidence": (POD_448, GREEDY / "confidence/all/rollouts.jsonl", "Inspect only if unsure, 448 px"),
    "no_level_counter": (POD_448, POD_GREEDY_448 / "no_level_counter/all/rollouts.jsonl", "No counter, 448 px"),
    "unnumbered_inspect": (POD_448, POD_GREEDY_448 / "unnumbered_inspect/all/rollouts.jsonl", "No counter, unnumbered, 448 px"),
    "no_level_counter_896": (POD_896, POD_GREEDY_896 / "no_level_counter/all/rollouts.jsonl", "No counter, 896 px"),
    "unnumbered_inspect_896": (POD_896, POD_GREEDY_896 / "unnumbered_inspect/all/rollouts.jsonl", "No counter, unnumbered, 896 px"),
}


def weight_grid() -> tuple[RewardWeights, ...]:
    return make_weight_grid(
        information_gain_values=axis(0.0, 20.0, 1.0),
        inspection_cost_values=axis(-1.0, 5.0, 0.1),
        answer_utility_values=axis(0.0, 12.0, 0.5),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--forced-probability-tolerance", type=float, default=1e-6)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--recovery-seeds", type=int, default=20)
    parser.add_argument("--credible-mass", type=float, default=0.9)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference/belief_temperature"))
    return parser.parse_args(argv)


# ---------------------------------------------------------------- summaries


def summarise_joint(
    log_likelihood: np.ndarray,  # [i0, i12, candidate]
    candidates: Sequence[RewardWeights],
    mass: float,
) -> dict[str, Any]:
    post = joint_posterior(log_likelihood)
    i0, i12, c = np.unravel_index(int(np.argmax(log_likelihood)), log_likelihood.shape)
    weights = np.asarray([w.as_tuple() for w in candidates])
    over_weights = post.sum(axis=(0, 1))
    marg_t0 = post.sum(axis=(1, 2))
    marg_t12 = post.sum(axis=(0, 2))
    out: dict[str, Any] = {
        "map": {
            "level0_temperature": LEVEL0_TEMPERATURES[i0],
            "later_temperature": LATER_TEMPERATURES[i12],
            **dict(zip(WEIGHT_NAMES, candidates[c].as_tuple())),
        },
        "map_index": [int(i0), int(i12), int(c)],
        "max_log_likelihood": float(log_likelihood.max()),
        "posterior_mean": dict(zip(WEIGHT_NAMES, (over_weights @ weights).tolist())),
        "level0_temperature_marginal": dict(zip(map(str, LEVEL0_TEMPERATURES), marg_t0.tolist())),
        "later_temperature_marginal": dict(zip(map(str, LATER_TEMPERATURES), marg_t12.tolist())),
        "level0_temperature_interval": marginal_interval(LEVEL0_TEMPERATURES, marg_t0, mass),
        "later_temperature_interval": marginal_interval(LATER_TEMPERATURES, marg_t12, mass),
    }
    out["intervals"] = {
        name: marginal_interval(sorted(set(weights[:, j])),
                                np.asarray([over_weights[weights[:, j] == v].sum()
                                            for v in sorted(set(weights[:, j]))]), mass)
        for j, name in enumerate(WEIGHT_NAMES)
    }
    return out


# ---------------------------------------------------------------- recovery


def run_recovery(args: argparse.Namespace) -> dict[str, Any]:
    episodes = tuple(r.episode for r in load_forced_evidence_records(DEFAULT_PREDICTIONS_PATH))
    order = tuple(e.sample_id for e in episodes)
    candidates = weight_grid()
    true_weights = RewardWeights(information_gain=5.0, inspection_cost=1.0, answer_utility=5.0)
    settings = [(t0, 1.0) for t0 in (1.0, 3.0, 10.0)]

    datasets = []  # (setting index, seed, demos)
    for s_index, (t0, t12) in enumerate(settings):
        tempered = tuple(tempered_episode(e, t0, t12) for e in episodes)
        for seed in range(args.recovery_seeds):
            pairs = sample_demonstration_dataset(tempered, true_weights, rollouts_per_episode=1, seed=seed)
            datasets.append((s_index, seed, {e.sample_id: d.actions for e, d in pairs}))

    ll = np.zeros((len(datasets), len(LEVEL0_TEMPERATURES), len(LATER_TEMPERATURES), len(candidates)),
                  dtype=np.float32)
    for i0, i12, policies in iterate_temperature_policies(episodes, candidates, LEVEL0_TEMPERATURES, LATER_TEMPERATURES):
        for d, (_, _, demos) in enumerate(datasets):
            ll[d, i0, i12] = policies.per_episode_log_likelihoods(demos, order).sum(axis=0)
        print(f"recovery: T0={policies.level0_temperature} T12={policies.later_temperature}", flush=True)

    results = []
    for s_index, (t0, t12) in enumerate(settings):
        rows = [d for d, (s, _, _) in enumerate(datasets) if s == s_index]
        fits = [summarise_joint(ll[d].astype(np.float64), candidates, args.credible_mass) for d in rows]
        map_t0 = [f["map"]["level0_temperature"] for f in fits]
        within_step = [abs(math.log(m / t0)) <= math.log(1.6) for m in map_t0]
        cover_t0 = [f["level0_temperature_interval"][0] <= t0 <= f["level0_temperature_interval"][1] for f in fits]
        cover_w = {
            name: float(np.mean([f["intervals"][name][0] <= getattr(true_weights, name) <= f["intervals"][name][1]
                                 for f in fits]))
            for name in WEIGHT_NAMES
        }
        results.append({
            "true": {"level0_temperature": t0, "later_temperature": t12, **dict(zip(WEIGHT_NAMES, true_weights.as_tuple()))},
            "seeds": len(rows),
            "map_level0_temperature": map_t0,
            "map_level0_temperature_median": float(np.median(map_t0)),
            "map_within_one_grid_step": float(np.mean(within_step)),
            "level0_temperature_interval_coverage": float(np.mean(cover_t0)),
            "level0_temperature_interval_median_bounds": [
                float(np.median([f["level0_temperature_interval"][0] for f in fits])),
                float(np.median([f["level0_temperature_interval"][1] for f in fits])),
            ],
            "map_later_temperature": [f["map"]["later_temperature"] for f in fits],
            "weight_interval_coverage": cover_w,
            "posterior_mean_weights_median": {
                name: float(np.median([f["posterior_mean"][name] for f in fits])) for name in WEIGHT_NAMES
            },
        })
    return {
        "run": {
            "grid_size": len(candidates),
            "level0_temperatures": LEVEL0_TEMPERATURES,
            "later_temperatures": LATER_TEMPERATURES,
            "true_weights": true_weights.as_tuple(),
            "rollouts_per_question": 1,
            "features": str(DEFAULT_PREDICTIONS_PATH),
        },
        "settings": results,
    }


def recovery_report(summary: dict[str, Any]) -> str:
    lines = ["| True T0 | Median MAP T0 | MAP within one step | T0 interval coverage | Median T0 interval | "
             "Coverage gain / cost / utility |", "|---:|---:|---:|---:|---|---|"]
    for r in summary["settings"]:
        cw = r["weight_interval_coverage"]
        lo, hi = r["level0_temperature_interval_median_bounds"]
        lines.append(
            f"| {r['true']['level0_temperature']:g} | {r['map_level0_temperature_median']:g} | "
            f"{r['map_within_one_grid_step']:.0%} | {r['level0_temperature_interval_coverage']:.0%} | "
            f"[{lo:g}, {hi:g}] | {cw['information_gain']:.0%} / {cw['inspection_cost']:.0%} / {cw['answer_utility']:.0%} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- real conditions


def binary_stop_log_scores(policies, sample_id: str, actions: Sequence[str], level: int) -> np.ndarray | None:
    if len(actions) <= level or level > 1:
        return None
    episode = policies.model.episodes[policies.episode_index(sample_id)]
    lp = policies.log_policy(sample_id, level)[:, episode.state_at(level).available_actions.index(INSPECT_ACTION)]
    if actions[level] == INSPECT_ACTION:
        return lp
    return np.log(np.clip(-np.expm1(lp), 1e-12, None))


def run_real(args: argparse.Namespace) -> dict[str, Any]:
    candidates = weight_grid()
    n_t0, n_t12, n_c = len(LEVEL0_TEMPERATURES), len(LATER_TEMPERATURES), len(candidates)
    loaded = {}
    for name in args.conditions:
        features, rollouts, label = CONDITIONS[name]
        records = load_observed_inference_records(features, rollouts, args.forced_probability_tolerance)
        folds = stratified_folds(records, args.folds, args.seed)
        fold_of = {i: f for f, members in enumerate(folds) for i in members}
        loaded[name] = {
            "features": features,
            "label": label,
            "records": records,
            "order": tuple(r.forced_evidence.episode.sample_id for r in records),
            "demos": {r.forced_evidence.episode.sample_id: r.demonstration.actions for r in records},
            "fold_of": np.asarray([fold_of[i] for i in range(len(records))]),
            "folds": folds,
        }

    acc = {}
    for name in loaded:
        acc[name] = {
            "all": np.zeros((n_t0, n_t12, n_c)),
            "later": np.zeros((n_t12, n_c)),
            "fold_full": np.zeros((args.folds, n_t0, n_t12, n_c), dtype=np.float32),
            "fold_stop0": np.zeros((args.folds, n_t0, n_t12, n_c), dtype=np.float32),
            "fold_stop1": np.zeros((args.folds, n_t0, n_t12, n_c), dtype=np.float32),
            "fold_later": np.zeros((args.folds, n_t12, n_c), dtype=np.float32),
        }
    pred_l0: dict[Path, np.ndarray] = {}

    by_features: dict[Path, list[str]] = {}
    for name, info in loaded.items():
        by_features.setdefault(info["features"], []).append(name)

    for features, names in by_features.items():
        episodes = tuple(r.forced_evidence.episode for r in loaded[names[0]]["records"])
        pred_l0[features] = np.zeros((n_t0, n_t12, n_c))
        for i0, i12, policies in iterate_temperature_policies(episodes, candidates, LEVEL0_TEMPERATURES, LATER_TEMPERATURES):
            pred_l0[features][i0, i12] = policies.mean_level0_inspection()
            for name in names:
                info, a = loaded[name], acc[name]
                full = policies.per_episode_log_likelihoods(info["demos"], info["order"])
                a["all"][i0, i12] = full.sum(axis=0)
                if i0 == 0:
                    later = policies.per_episode_log_likelihoods(info["demos"], info["order"], levels=(1, 2))
                    a["later"][i12] = later.sum(axis=0)
                for f in range(args.folds):
                    rows = info["fold_of"] == f
                    a["fold_full"][f, i0, i12] = full[rows].sum(axis=0)
                    if i0 == 0:
                        a["fold_later"][f, i12] = later[rows].sum(axis=0)
                for q, sample_id in enumerate(info["order"]):
                    f = info["fold_of"][q]
                    for level, key in ((0, "fold_stop0"), (1, "fold_stop1")):
                        s = binary_stop_log_scores(policies, sample_id, info["demos"][sample_id], level)
                        if s is not None:
                            a[key][f, i0, i12] += s
            print(f"{features.parent.parent.parent.parent.name}: T0={policies.level0_temperature} "
                  f"T12={policies.later_temperature}", flush=True)

    results = {}
    for name, info in loaded.items():
        a = acc[name]
        records = info["records"]
        observed_l0 = float(np.mean([r.demonstration.actions[0] == INSPECT_ACTION for r in records]))
        i_one0, i_one12 = LEVEL0_TEMPERATURES.index(1.0), LATER_TEMPERATURES.index(1.0)

        joint = summarise_joint(a["all"], candidates, args.credible_mass)
        ji0, ji12, jc = joint["map_index"]
        fixed = a["all"][i_one0, i_one12]
        fixed_c = int(np.argmax(fixed))
        later_c = int(np.argmax(a["later"][i_one12]))
        later_joint = np.unravel_index(int(np.argmax(a["later"])), a["later"].shape)

        # cross-validation: fold MAP from train sums, score on the fold's test sums
        decisions = build_decisions(records)
        n_test = {k: np.zeros(args.folds) for k in ("full", "stop0", "stop1")}
        for d in decisions:
            f = info["fold_of"][d.question]
            n_test["full"][f] += 1
            if d.can_inspect and d.level == 0:
                n_test["stop0"][f] += 1
            if d.can_inspect and d.level == 1:
                n_test["stop1"][f] += 1
        total_full = a["fold_full"].sum(axis=0, dtype=np.float64)

        def cv_scores(restrict_unit: bool) -> dict[str, float]:
            sums = {"full": 0.0, "stop0": 0.0, "stop1": 0.0}
            for f in range(args.folds):
                train = total_full - a["fold_full"][f]
                if restrict_unit:
                    idx = (i_one0, i_one12, int(np.argmax(train[i_one0, i_one12])))
                else:
                    idx = np.unravel_index(int(np.argmax(train)), train.shape)
                sums["full"] += float(a["fold_full"][f][idx])
                sums["stop0"] += float(a["fold_stop0"][f][idx])
                sums["stop1"] += float(a["fold_stop1"][f][idx])
            return {k: sums[k] / n_test[k].sum() for k in sums}

        simple = {"base_rate": [], "logistic": []}
        for fold in info["folds"]:
            train = [d for d in decisions if d.question not in fold]
            test = [d for d in decisions if d.question in fold]
            models = make_simple_models(train, ridge=1.0)
            for m in simple:
                simple[m].append(score(test, models[m]))

        def pooled(m: str) -> dict[str, float]:
            out = {}
            for key, metric in (("full", "full_all"), ("stop0", "stop_l0"), ("stop1", "stop_l1")):
                values = [v for s in simple[m] for v in s[metric]["values"]]
                out[key] = float(np.mean(values))
            return out

        results[name] = {
            "label": info["label"],
            "questions": len(records),
            "observed_level0_inspection": observed_l0,
            "joint": joint,
            "joint_predicted_level0_inspection": float(pred_l0[info["features"]][ji0, ji12, jc]),
            "unit_temperature": {
                "map": dict(zip(WEIGHT_NAMES, candidates[fixed_c].as_tuple())),
                "max_log_likelihood": float(fixed.max()),
                "predicted_level0_inspection": float(pred_l0[info["features"]][i_one0, i_one12, fixed_c]),
            },
            "log_likelihood_gain_over_unit_temperature": float(a["all"].max() - fixed.max()),
            "levels_1_2_unit_temperature_map": dict(zip(WEIGHT_NAMES, candidates[later_c].as_tuple())),
            "levels_1_2_joint_map": {
                "later_temperature": LATER_TEMPERATURES[int(later_joint[0])],
                **dict(zip(WEIGHT_NAMES, candidates[int(later_joint[1])].as_tuple())),
            },
            "cross_validation": {
                "birl_joint_temperature": cv_scores(False),
                "birl_unit_temperature": cv_scores(True),
                "base_rate": pooled("base_rate"),
                "logistic": pooled("logistic"),
                "decisions": {k: int(v.sum()) for k, v in n_test.items()},
            },
        }
    return {
        "run": {
            "grid_size": len(candidates),
            "level0_temperatures": LEVEL0_TEMPERATURES,
            "later_temperatures": LATER_TEMPERATURES,
            "folds": args.folds,
            "seed": args.seed,
            "prior": "uniform over the grid (log-spaced temperatures)",
        },
        "conditions": results,
    }


def real_report(summary: dict[str, Any]) -> str:
    lines = [
        "## Joint fit (all decisions)", "",
        "| Condition | MAP T0 [90%] | MAP T12 | MAP (gain, cost, utility) | ΔlogL vs T=1 | Pred. L0 inspect (T fitted / T=1) | Observed |",
        "|---|---|---:|---|---:|---|---:|",
    ]
    for name, r in summary["conditions"].items():
        j, m = r["joint"], r["joint"]["map"]
        lo, hi = j["level0_temperature_interval"]
        lines.append(
            f"| {r['label']} | {m['level0_temperature']:g} [{lo:g}, {hi:g}] | {m['later_temperature']:g} | "
            f"({m['information_gain']:g}, {m['inspection_cost']:.1f}, {m['answer_utility']:g}) | "
            f"{r['log_likelihood_gain_over_unit_temperature']:.1f} | "
            f"{r['joint_predicted_level0_inspection']:.0%} / {r['unit_temperature']['predicted_level0_inspection']:.0%} | "
            f"{r['observed_level0_inspection']:.0%} |")
    lines += ["", "## Consistency: weights from all decisions (joint T) vs Levels 1-2 only", "",
              "| Condition | Joint all-decision MAP | Levels 1–2 MAP (T12 fitted) | Levels 1–2 MAP (T=1) |",
              "|---|---|---|---|"]
    for name, r in summary["conditions"].items():
        m, l2, l1 = r["joint"]["map"], r["levels_1_2_joint_map"], r["levels_1_2_unit_temperature_map"]
        lines.append(f"| {r['label']} | ({m['information_gain']:g}, {m['inspection_cost']:.1f}, {m['answer_utility']:g}) | "
                     f"({l2['information_gain']:g}, {l2['inspection_cost']:.1f}, {l2['answer_utility']:g}), T12={l2['later_temperature']:g} | "
                     f"({l1['information_gain']:g}, {l1['inspection_cost']:.1f}, {l1['answer_utility']:g}) |")
    lines += ["", "## 5-fold CV: held-out mean log score per decision", "",
              "| Condition | Metric | Base rate | Logistic | BIRL, T=1 | BIRL, T fitted |", "|---|---|---:|---:|---:|---:|"]
    for name, r in summary["conditions"].items():
        cv = r["cross_validation"]
        for key, label in (("stop0", "Stop at L0"), ("stop1", "Stop at L1"), ("full", "All decisions")):
            lines.append(f"| {r['label']} | {label} | {cv['base_rate'][key]:.3f} | {cv['logistic'][key]:.3f} | "
                         f"{cv['birl_unit_temperature'][key]:.3f} | {cv['birl_joint_temperature'][key]:.3f} |")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    if args.recovery:
        summary, report, sub = run_recovery(args), None, "recovery"
        report = recovery_report(summary)
    else:
        summary, sub = run_real(args), "real"
        report = real_report(summary)
    out = args.output_dir / sub
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
