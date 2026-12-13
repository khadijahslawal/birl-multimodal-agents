"""Generate the paper figures from the saved experiment outputs.

Run from the repository root:

    PYTHONPATH=src:. python paper/scripts/make_figures.py

Writes PDFs to paper/figures/:
    fig1_environment.pdf   one V*Bench example at Levels 0, 1 and 2
    fig2_calibration.pdf   forced-answer accuracy vs confidence by level, plus reliability
    fig3_posteriors.pdf    posterior marginals: all-levels fit vs Levels 1-2 fit
    fig4_prompt_sensitivity.pdf  inspection rates, Level 0 gap and fitted cost per
                           prompt variant (needs outputs/inference/prompt_sensitivity/summary.json
                           from scripts/analyze_prompt_sensitivity.py)

Fig. 3 refits the hard-action posterior on the level-sensitivity grid, because
outputs/inference/real/level_sensitivity/summary.json stores intervals, not the
full grid. It reuses the functions in scripts/fit_birl_level_sensitivity.py, so
the numbers match that summary exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "paper" / "figures"

BASELINE_PREDICTIONS = (
    ROOT / "outputs/baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/"
    "levels_0-1-2/seed_42_all/predictions.jsonl"
)
CALIBRATION = (
    ROOT / "outputs/calibration/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/"
    "levels_0-1-2/seed_42_all"
)

# Two-colour scheme used throughout: all-levels fit vs Levels 1-2 fit.
C_ALL = "#8a8f98"
C_L12 = "#2f6db5"
C_ACC = "#2f6db5"
C_CONF = "#d0743c"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


# --------------------------------------------------------------------------- Fig. 1
def fig_environment(sample_id: str) -> None:
    from birl_multimodal_agents.data.vstar import load_vstar_examples
    from birl_multimodal_agents.envs.config import EvidenceConfig
    from birl_multimodal_agents.envs.evidence import EvidenceProvider
    from PIL import Image

    examples = load_vstar_examples(
        ROOT / "data/raw/vstar_bench",
        ROOT / "configs/data/vstar_missing_reference_bbox.json",
    )
    example = next(e for e in examples if e.sample_id == sample_id)
    provider = EvidenceProvider(EvidenceConfig.from_yaml(ROOT / "configs/evidence/vstar_v1.yaml"))
    obs = [provider.make_observation(example, level) for level in (0, 1, 2)]
    full = Image.open(example.image_path).convert("RGB")

    # Forced-answer belief at each level, for the panel labels.
    beliefs: dict[int, tuple[str, float]] = {}
    with open(BASELINE_PREDICTIONS) as handle:
        for line in handle:
            record = json.loads(line)
            if record["sample_id"] != sample_id:
                continue
            pred = record["prediction"]
            beliefs[record["evidence"]["level"]] = (pred["text"], pred["top_probability"])

    correct = example.options[example.answer_index]

    def label(level: int, name: str) -> str:
        if level not in beliefs:
            return name
        text, prob = beliefs[level]
        shown = ">0.99" if prob > 0.995 else f"{prob:.2f}"
        mark = "correct" if text == correct else "wrong"
        return f"{name}  |  answer: {text} ({shown}, {mark})"

    fig = plt.figure(figsize=(5.5, 2.05))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1], wspace=0.06, hspace=0.32)
    ax0 = fig.add_subplot(grid[:, 0])
    ax1 = fig.add_subplot(grid[0, 1])
    ax2 = fig.add_subplot(grid[1, 1])
    ax0.imshow(full)
    for o, colour in ((obs[1], "#f2c14e"), (obs[2], "#e4572e")):
        x1, y1, x2, y2 = o.crop_xyxy
        ax0.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.0, ec=colour))
    ax1.imshow(obs[1].image)
    ax2.imshow(obs[2].image)
    for level, (ax, name) in enumerate(
        ((ax0, "Level 0: full image"), (ax1, "Level 1: context crop"), (ax2, "Level 2: tight crop"))
    ):
        ax.set_title(label(level, name), pad=2, fontsize=6.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    opts = "   ".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(example.options))
    fig.text(0.5, 0.06, f"Q: {example.question}   {opts}", ha="center", va="top", fontsize=7)
    fig.savefig(FIG_DIR / "fig1_environment.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 2
def fig_calibration() -> None:
    summary = json.loads((CALIBRATION / "summary.json").read_text())
    by_level = summary["metrics"]["by_level"]
    levels = [0, 1, 2]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.0))

    for key, colour, label in (
        ("accuracy", C_ACC, "Accuracy"),
        ("mean_confidence", C_CONF, "Mean confidence"),
    ):
        vals = [by_level[str(l)][key] for l in levels]
        lo = [by_level[str(l)]["intervals"][key][0] for l in levels]
        hi = [by_level[str(l)]["intervals"][key][1] for l in levels]
        ax1.plot(levels, vals, marker="o", ms=3.5, color=colour, label=label)
        ax1.fill_between(levels, lo, hi, color=colour, alpha=0.18, lw=0)
    ax1.set_xticks(levels)
    ax1.set_xlabel("Evidence level (forced answer)")
    ax1.set_ylim(0.35, 1.02)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
               borderaxespad=0.2, handletextpad=0.4, columnspacing=0.8)

    rows = [
        json.loads(line)
        for line in (CALIBRATION / "reliability.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ax2.plot([0, 1], [0, 1], ls="--", lw=0.7, color="#999999")
    for level, colour in ((0, C_CONF), (2, C_ACC)):
        pts = [
            r
            for r in rows
            if r["evidence_level"] == level and r["scheme"] == "equal_width" and r["count"]
        ]
        x = [r["mean_confidence"] for r in pts]
        y = [r["accuracy"] for r in pts]
        s = [6 + 1.2 * r["count"] for r in pts]
        ece = by_level[str(level)]["ece_equal_width"]
        ax2.scatter(x, y, s=s, color=colour, alpha=0.75, lw=0,
                    label=f"Level {level} (ECE {ece:.2f})")
    ax2.set_xlim(0.3, 1.03)
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("Confidence (bin mean)")
    ax2.set_ylabel("Accuracy")
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
               borderaxespad=0.2, handletextpad=0.2, columnspacing=0.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 3
def fig_posteriors() -> None:
    import scripts.fit_birl_level_sensitivity as ls
    from birl_multimodal_agents.irl.data import load_observed_inference_records
    from birl_multimodal_agents.irl.posterior import make_weight_grid
    from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood

    args = ls.parse_args([])
    records = load_observed_inference_records(
        ROOT / args.predictions_path, ROOT / args.rollouts_path
    )
    pairs = tuple((r.forced_evidence.episode, r.demonstration) for r in records)
    axes_vals = {
        "information_gain": ls.axis(*args.information_gain_grid),
        "inspection_cost": ls.axis(*args.inspection_cost_grid),
        "answer_utility": ls.axis(*args.answer_utility_grid),
    }
    candidates = make_weight_grid(
        information_gain_values=axes_vals["information_gain"],
        inspection_cost_values=axes_vals["inspection_cost"],
        answer_utility_values=axes_vals["answer_utility"],
    )
    model = VectorizedHardLikelihood(
        episodes=(e for e, _ in pairs),
        candidates=candidates,
        inverse_temperature=args.inverse_temperature,
    )
    weights = np.asarray([c.as_tuple() for c in candidates], dtype=float)

    def marginals(levels: tuple[int, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
        # Uniform prior, so the posterior is the normalised likelihood
        # (same as infer_grid_posterior_from_log_likelihoods, without per-point lookups).
        ll = ls.per_episode_log_likelihoods(model, pairs, levels).sum(axis=0)
        p = np.exp(ll - ll.max())
        p /= p.sum()
        out = []
        for i, name in enumerate(ls.WEIGHT_NAMES):
            grid = np.asarray(axes_vals[name])
            mass = np.asarray([p[weights[:, i] == v].sum() for v in grid])
            out.append((grid, mass))
        return out

    fits = {
        "All levels (naive)": (marginals((0, 1, 2)), C_ALL),
        "Levels 1–2 only": (marginals((1, 2)), C_L12),
    }
    labels = (
        "Information gain $\\theta_{\\mathrm{gain}}$",
        "Inspection cost $\\theta_{\\mathrm{cost}}$",
        "Answer utility $\\theta_{\\mathrm{util}}$",
    )
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.8))
    for i, ax in enumerate(axes):
        for name, (marg, colour) in fits.items():
            grid, mass = marg[i]
            step = grid[1] - grid[0]
            ax.fill_between(grid, mass / step, step="mid", color=colour, alpha=0.30, lw=0)
            ax.step(grid, mass / step, where="mid", color=colour, lw=0.9, label=name)
        ax.set_xlabel(labels[i])
        ax.set_yticks([])
    axes[1].axvline(0, color="#444444", lw=0.5, ls=":")
    axes[0].set_ylabel("Posterior density")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG_DIR / "fig3_posteriors.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- Fig. 4
VARIANT_LABELS = {
    "default": "Control",
    "answer_first": "Answers listed first",
    "stated_cost_low": "Stated cost: 1 pt",
    "stated_cost_high": "Stated cost: 5 pts",
    "confidence": "Inspect only if unsure",
}


def fig_prompt_sensitivity() -> None:
    summary = json.loads(
        (ROOT / "outputs/inference/prompt_sensitivity/summary.json").read_text()
    )
    variants = list(VARIANT_LABELS)
    conds = [summary["conditions"][v] for v in variants]
    y = np.arange(len(variants))
    l0 = [c["behaviour"]["overall"]["level0_inspect_rate"] for c in conds]
    l1 = [c["behaviour"]["overall"]["level1_inspect_rate"] for c in conds]
    fits = [c["fits"]["levels_1_2"] for c in conds]
    l0_pred = [f["map_predicted_level0_inspection_rate"] for f in fits]
    mean = np.asarray([f["posterior_mean"]["inspection_cost"] for f in fits])
    lo = np.asarray([f["credible_intervals"]["inspection_cost"][0] for f in fits])
    hi = np.asarray([f["credible_intervals"]["inspection_cost"][1] for f in fits])

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(5.5, 1.95), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    left.hlines(y, l0_pred, l0, color="#e3c6b4", lw=1.5, zorder=1)
    left.scatter(l1, y, s=18, marker="s", color=C_L12, zorder=3, label="Inspect at L1")
    left.scatter(l0_pred, y, s=18, facecolor="white", edgecolor=C_CONF, lw=1.0, zorder=3,
                 label="L0, predicted by L1–2 fit")
    left.scatter(l0, y, s=18, color=C_CONF, zorder=3, label="Inspect at L0, observed")
    left.set_xlim(0, 1.04)
    left.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", ".25", ".5", ".75", "1"])
    left.set_yticks(y, [VARIANT_LABELS[v] for v in variants])
    left.invert_yaxis()
    left.set_xlabel("Inspection rate")
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3,
                handletextpad=0.1, columnspacing=0.6, fontsize=6.3)

    colours = [C_CONF if v == "confidence" else C_L12 for v in variants]
    right.axvspan(lo[0], hi[0], color="#eef0f2", zorder=0, lw=0)
    right.axvline(mean[0], color=C_ALL, lw=0.7, ls="--", zorder=1)
    right.hlines(y, lo, hi, color=colours, lw=1.6, zorder=2)
    right.scatter(mean, y, s=16, color=colours, zorder=3)
    right.set_xlim(0.6, 3.0)
    right.set_xlabel("Inferred $\\theta_{\\mathrm{cost}}$")
    right.tick_params(axis="y", length=0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_prompt_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=("fig1", "fig2", "fig3", "fig4"), nargs="*")
    parser.add_argument("--example", default="relative_position/sa_40977")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    todo = set(args.only or ("fig1", "fig2", "fig3", "fig4"))
    if "fig1" in todo:
        fig_environment(args.example)
    if "fig2" in todo:
        fig_calibration()
    if "fig3" in todo:
        fig_posteriors()
    if "fig4" in todo:
        fig_prompt_sensitivity()
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
