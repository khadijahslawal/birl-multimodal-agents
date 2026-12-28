"""Generate the README figures (PNG) from saved experiment outputs.

    PYTHONPATH=src:. uv run --with matplotlib python scripts/make_readme_figures.py

Writes to docs/figures/:
    fig1_environment.png         attribute example at Levels 0, 1 and 2
    spatial_environment.png     hard spatial example at Levels 0, 1 and 2
    stopping_behaviour.png      where greedy episodes stop, by category
    prompt_sensitivity.png      inspection rates and fitted cost per prompt variant
    level0_gap.png              observed vs predicted Level 0 inspection
    baseline_comparison.png     held-out log score: BIRL vs simpler models

fig2_calibration.png and fig3_posteriors.png are PNG renders of the paper
figures (paper/scripts/make_figures.py).

Inputs (run the analyses first):
    outputs/trajectories/.../greedy/all/rollouts.jsonl
    outputs/inference/prompt_sensitivity/summary.json   (analyze_prompt_sensitivity.py)
    outputs/inference/baselines_comparison/summary.json (compare_baselines.py)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
ROLLOUTS = ROOT / (
    "outputs/trajectories/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/"
    "greedy/all/rollouts.jsonl"
)
PROMPT_SUMMARY = ROOT / "outputs/inference/prompt_sensitivity/summary.json"
BASELINE_SUMMARY = ROOT / "outputs/inference/baselines_comparison/summary.json"
CUE_ROOT = ROOT / "outputs/wording_resolution/level_counter_ablation"
TEMPERATURE_SUMMARY = ROOT / "outputs/inference/belief_temperature/real/summary.json"
ATTRIBUTE_ENVIRONMENT_SAMPLE_ID = "direct_attributes/sa_4690"
SPATIAL_ENVIRONMENT_SAMPLE_ID = "relative_position/sa_40977"

# Same two-colour scheme as the paper figures.
BLUE = "#2f6db5"    # main series / Levels 1-2 fit / BIRL
ORANGE = "#d0743c"  # contrast series / observed / highlight
GRAY = "#8a8f98"    # reference and simple baselines
INK = "#2b2b2b"
MUTED = "#6b6f76"
LEVEL_RAMP = ("#c9daf0", "#7fa6d9", "#2f6db5")  # Level 0, 1, 2: one hue, light -> dark

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#b5b8bd",
        "xtick.color": MUTED,
        "ytick.color": INK,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e7e9",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

VARIANT_LABELS = {
    "default": "Control",
    "no_level_counter": "No level counter",
    "answer_first": "Answers listed first",
    "stated_cost_low": "Cost: 1 point",
    "stated_cost_high": "Cost: 5 points",
    "confidence": "Inspect only if unsure",
}


def environment_example(
    sample_id: str,
    output_filename: str,
) -> None:
    """Render one real question across all three evidence levels."""
    from PIL import Image

    from birl_multimodal_agents.data.vstar import (
        load_vstar_examples,
    )
    from birl_multimodal_agents.envs.config import (
        EvidenceConfig,
    )
    from birl_multimodal_agents.envs.evidence import (
        EvidenceProvider,
    )

    examples = load_vstar_examples(
        ROOT / "data/raw/vstar_bench",
        ROOT
        / "configs/data/vstar_missing_reference_bbox.json",
    )
    example = next(
        example
        for example in examples
        if example.sample_id == sample_id
    )
    provider = EvidenceProvider(
        EvidenceConfig.from_yaml(
            ROOT / "configs/evidence/vstar_v1.yaml"
        )
    )
    observations = tuple(
        provider.make_observation(example, level)
        for level in (0, 1, 2)
    )
    full_image = Image.open(example.image_path).convert("RGB")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(11.2, 3.3),
        gridspec_kw={"width_ratios": [1.45, 1.45, 1.45]},
    )
    axes[0].imshow(full_image)
    for observation, color in (
        (observations[1], "#f2c14e"),
        (observations[2], "#e4572e"),
    ):
        x1, y1, x2, y2 = observation.crop_xyxy
        axes[0].add_patch(
            Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                linewidth=2.5,
                edgecolor=color,
            )
        )

    axes[1].imshow(observations[1].image)
    axes[2].imshow(observations[2].image)
    titles = (
        (
            "Level 0: full image "
            f"({observations[0].image.width}×"
            f"{observations[0].image.height})"
        ),
        "Level 1: context crop",
        "Level 2: tight crop",
    )
    for axis, title in zip(axes, titles, strict=True):
        axis.set_title(title, color=INK, pad=8)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    options = "   ".join(
        f"({chr(65 + index)}) {option}"
        for index, option in enumerate(example.options)
    )
    correct_label = chr(65 + example.answer_index)
    fig.text(
        0.5,
        0.065,
        f"Q: {example.question}",
        ha="center",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.01,
        f"{options}   ·   Correct: ({correct_label}) "
        f"{example.options[example.answer_index]}",
        ha="center",
        color=MUTED,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(
        FIG_DIR / output_filename,
        dpi=150,
    )
    plt.close(fig)


def stopping_behaviour() -> None:
    records = [json.loads(line) for line in ROLLOUTS.open()]
    groups = {"Attribute\n(115)": "direct_attributes", "Spatial\n(54)": "relative_position"}
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    ax.grid(axis="y", visible=False)
    for row, (label, category) in enumerate(groups.items()):
        levels = [r["trajectory"]["terminal_evidence_level"] for r in records if r["category"] == category]
        shares = [levels.count(level) / len(levels) for level in (0, 1, 2)]
        left = 0.0
        for level, share in enumerate(shares):
            ax.barh(row, share, left=left, color=LEVEL_RAMP[level], height=0.6,
                    edgecolor="white", linewidth=2)
            if share > 0.06:
                ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                        color="white" if level == 2 else INK, fontsize=9)
            left += share
    ax.set_yticks([0, 1], list(groups))
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of episodes")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LEVEL_RAMP]
    ax.legend(handles, ["Answered at Level 0", "Level 1 (one inspection)", "Level 2 (two inspections)"],
              ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), handlelength=1.2)
    fig.savefig(FIG_DIR / "stopping_behaviour.png")
    plt.close(fig)


def prompt_sensitivity(summary: dict) -> None:
    variants = [
        variant
        for variant in VARIANT_LABELS
        if variant in summary["conditions"]
    ]
    y = np.arange(len(variants))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True,
                                      gridspec_kw={"width_ratios": [1.15, 1]})

    l0 = [summary["conditions"][v]["behaviour"]["overall"]["level0_inspect_rate"] for v in variants]
    l1 = [summary["conditions"][v]["behaviour"]["overall"]["level1_inspect_rate"] for v in variants]
    left.grid(axis="y", visible=False)
    left.hlines(y, l1, l0, color="#d5d7da", linewidth=2, zorder=1)
    left.scatter(l0, y, s=60, color=ORANGE, zorder=3, label="Inspect at Level 0",
                 edgecolor="white", linewidth=1.5)
    left.scatter(l1, y, s=60, color=BLUE, zorder=3, label="Inspect at Level 1 (if reached)",
                 marker="s", edgecolor="white", linewidth=1.5)
    for yi, a, b in zip(y, l0, l1):
        left.text(a + 0.03, yi, f"{a:.0%}", va="center", fontsize=8.5, color=INK)
        left.text(b - 0.03, yi, f"{b:.0%}", va="center", ha="right", fontsize=8.5, color=INK)
    left.set_xlim(-0.1, 1.12)
    left.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    left.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    left.set_yticks(y, [VARIANT_LABELS[v] for v in variants])
    left.invert_yaxis()
    left.set_title("How often the model inspects")
    left.legend(loc="lower left", bbox_to_anchor=(0, -0.42), ncol=2, handletextpad=0.3)

    fits = [summary["conditions"][v]["fits"]["levels_1_2"] for v in variants]
    mean = np.asarray([f["posterior_mean"]["inspection_cost"] for f in fits])
    lo = np.asarray([f["credible_intervals"]["inspection_cost"][0] for f in fits])
    hi = np.asarray([f["credible_intervals"]["inspection_cost"][1] for f in fits])
    control = mean[0]
    right.grid(axis="y", visible=False)
    right.axvspan(lo[0], hi[0], color="#eef0f2", zorder=0)
    right.axvline(control, color=GRAY, linewidth=1, linestyle="--", zorder=1)
    colors = [ORANGE if v in ("confidence", "no_level_counter") else BLUE for v in variants]
    right.hlines(y, lo, hi, color=colors, linewidth=2.5, zorder=2)
    right.scatter(mean, y, s=55, color=colors, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, m, h in zip(y, mean, hi):
        right.text(h + 0.05, yi, f"{m:.2f}", va="center", fontsize=8.5, color=INK)
    right.set_xlim(0.6, max(3.0, float(hi.max()) + 0.5))
    right.set_xlabel("Inspection cost (posterior mean, 90% interval)")
    right.set_title("Inferred inspection cost (Levels 1–2 fit)")
    right.text((lo[0] + hi[0]) / 2, -0.65, "control interval", ha="center", fontsize=8, color=MUTED,
               bbox=dict(facecolor="#eef0f2", edgecolor="none", pad=1.5), zorder=4)
    right.set_ylim(len(variants) - 0.5, -0.9)
    fig.savefig(FIG_DIR / "prompt_sensitivity.png")
    plt.close(fig)


def level0_gap(summary: dict) -> None:
    variants = [
        variant
        for variant in VARIANT_LABELS
        if variant in summary["conditions"]
    ]
    y = np.arange(len(variants))
    observed = [summary["conditions"][v]["behaviour"]["overall"]["level0_inspect_rate"] for v in variants]
    predicted = [summary["conditions"][v]["fits"]["levels_1_2"]["map_predicted_level0_inspection_rate"]
                 for v in variants]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.grid(axis="y", visible=False)
    ax.hlines(y, predicted, observed, color="#d5d7da", linewidth=6, zorder=1)
    ax.scatter(predicted, y, s=70, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5,
               label="Predicted by the reward fitted to later decisions")
    ax.scatter(observed, y, s=70, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.5,
               marker="D", label="Observed")
    for yi, p, o in zip(y, predicted, observed):
        ax.text(p - 0.025, yi, f"{p:.0%}", ha="right", va="center", fontsize=8.5, color=INK)
        ax.text(o + 0.025, yi, f"{o:.0%}", ha="left", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [VARIANT_LABELS[v] for v in variants])
    ax.invert_yaxis()
    ax.set_xlim(0.2, 1.08)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Inspection rate at Level 0")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, handletextpad=0.3)
    fig.savefig(FIG_DIR / "level0_gap.png")
    plt.close(fig)


def baseline_comparison(summary: dict) -> None:
    scores = summary["cross_validation"]["scores"]
    models = [
        ("base_rate", "Base rate (2)"),
        ("threshold", "Entropy threshold (4)"),
        ("logistic", "Logistic regression (10)"),
        ("birl_levels12", "BIRL, Levels 1–2 (3)"),
        ("birl_levels12_by_category", "BIRL by category (6)"),
    ]
    y = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.8), sharey=True)
    for ax, (metric, title, xlim) in zip(
        axes,
        (("stop_l1", "Second decision (Level 1): inspect again?", (-0.62, -0.42)),
         ("stop_l0", "First decision (Level 0): inspect?", (-1.0, 0.0))),
    ):
        values = [scores[name][metric]["mean"] for name, _ in models]
        colors = [BLUE if name.startswith("birl") else GRAY for name, _ in models]
        ax.grid(axis="y", visible=False)
        ax.hlines(y, xlim[0], values, color="#e6e7e9", linewidth=1.5, zorder=1)
        ax.scatter(values, y, s=60, color=colors, zorder=3, edgecolor="white", linewidth=1.5)
        for yi, v in zip(y, values):
            ax.text(v + (xlim[1] - xlim[0]) * 0.03, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
        ax.set_xlim(*xlim)
        ax.set_title(title)
        ax.set_xlabel("Held-out log score per decision (higher is better)")
    axes[0].set_yticks(y, [label for _, label in models])
    axes[0].invert_yaxis()
    fig.text(0.0, -0.12, "Parameter counts in brackets. 5-fold cross-validation over 169 questions. "
             "Grey: simple models; blue: BIRL.", fontsize=8.5, color=MUTED)
    fig.savefig(FIG_DIR / "baseline_comparison.png")
    plt.close(fig)


def level0_cues() -> None:
    """Level 0 inspection and accuracy as level cues are removed and resolution rises."""
    import json as _json

    conditions = [
        ("Default\nprompt\n448 px", "vstar-evidence-v1", "default"),
        ("No\ncounter\n448 px", "vstar-evidence-v1", "no_level_counter"),
        ("No counter,\nunnumbered\n448 px", "vstar-evidence-v1", "unnumbered_inspect"),
        ("No\ncounter\n896 px", "vstar-evidence-v1-level0-896", "no_level_counter"),
        ("No counter,\nunnumbered\n896 px", "vstar-evidence-v1-level0-896", "unnumbered_inspect"),
    ]
    rows = []
    for label, version, variant in conditions:
        path = (CUE_ROOT / "qwen3_vl" / version / "vstar_missing_reference_bbox" / "greedy"
                / variant / "all" / "rollouts.jsonl")
        if not path.exists():
            return
        records = [_json.loads(line) for line in path.open()]
        inspect = sum(r["trajectory"]["steps"][0]["selected_action"] == "I" for r in records) / len(records)
        answered = [r for r in records if r["trajectory"]["steps"][0]["selected_action"] != "I"]
        early_acc = (sum(r["trajectory"]["correct"] for r in answered) / len(answered)) if answered else None
        accuracy = sum(r["trajectory"]["correct"] for r in records) / len(records)
        rows.append((label, inspect, accuracy, early_acc, len(answered)))

    x = np.arange(len(rows))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.6))
    colors = [GRAY, BLUE, BLUE, ORANGE, ORANGE]
    left.grid(axis="x", visible=False)
    left.bar(x, [r[1] for r in rows], color=colors, width=0.62, edgecolor="white", linewidth=2)
    for xi, r in zip(x, rows):
        left.text(xi, r[1] + 0.02, f"{r[1]:.0%}", ha="center", fontsize=8.5, color=INK)
    left.set_ylim(0, 1.1)
    left.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    left.set_xticks(x, [r[0] for r in rows], fontsize=7.5)
    left.set_title("Inspects first (Level 0)")

    right.grid(axis="x", visible=False)
    right.plot(x, [r[2] for r in rows], color=INK, linewidth=2, marker="o", markersize=7,
               markeredgecolor="white", label="Final accuracy, all questions")
    early = [(xi, r[3]) for xi, r in zip(x, rows) if r[3] is not None and r[4] >= 10]
    right.scatter([e[0] for e in early], [e[1] for e in early], s=60, color=colors[1:len(early) + 1]
                  if len(early) == len(rows) - 1 else ORANGE, marker="D", edgecolor="white",
                  linewidth=1.5, zorder=3, label="Accuracy of answers given at Level 0")
    for xi, r in zip(x, rows):
        right.text(xi, r[2] + 0.015, f"{r[2]:.1%}", ha="center", fontsize=8.5, color=INK)
    for xi, value in early:
        right.text(xi + 0.12, value - 0.035, f"{value:.0%}", fontsize=8.5, color=INK)
    right.set_ylim(0.5, 1.0)
    right.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    right.set_xticks(x, [r[0] for r in rows], fontsize=7.5)
    right.set_title("Accuracy")
    right.legend(loc="lower right", fontsize=8)
    fig.text(0.0, -0.12, "Grey: original prompt. Blue: level cues removed at 448 px. "
             "Orange: same prompts with a 896 px first view.", fontsize=8.5, color=MUTED)
    fig.savefig(FIG_DIR / "level0_cues.png")
    plt.close(fig)


def accuracy_calibrated_temperature(predictions_path: Path) -> float:
    """Level 0 temperature that makes forced-answer confidence match accuracy (min NLL)."""
    from birl_multimodal_agents.irl.belief_temperature import temper

    rows = [json.loads(line) for line in predictions_path.open()]
    rows = [r for r in rows if r["evidence"]["level"] == 0]
    grid = np.exp(np.linspace(np.log(0.5), np.log(50.0), 300))

    def nll(t: float) -> float:
        return -float(np.mean([np.log(max(temper(r["prediction"]["probabilities"], t)[r["answer"]["index"]], 1e-12))
                               for r in rows]))

    return float(min(grid, key=nll))


def belief_temperature() -> None:
    if not TEMPERATURE_SUMMARY.exists():
        return
    summary = json.loads(TEMPERATURE_SUMMARY.read_text())["conditions"]
    order = ["default", "confidence", "no_level_counter", "unnumbered_inspect",
             "no_level_counter_896", "unnumbered_inspect_896"]
    labels = {
        "default": "Default prompt, 448 px",
        "confidence": "Inspect only if unsure, 448 px",
        "no_level_counter": "No counter, 448 px",
        "unnumbered_inspect": "No counter, unnumbered, 448 px",
        "no_level_counter_896": "No counter, 896 px",
        "unnumbered_inspect_896": "No counter, unnumbered, 896 px",
    }
    names = [n for n in order if n in summary]
    y = np.arange(len(names))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.3), sharey=True,
                                      gridspec_kw={"width_ratios": [1.1, 1]})

    observed = [summary[n]["observed_level0_inspection"] for n in names]
    fixed = [summary[n]["unit_temperature"]["predicted_level0_inspection"] for n in names]
    fitted = [summary[n]["joint_predicted_level0_inspection"] for n in names]
    left.grid(axis="y", visible=False)
    left.hlines(y, fixed, observed, color="#e3e4e6", linewidth=5, zorder=1)
    left.scatter(fixed, y, s=55, color=GRAY, zorder=3, edgecolor="white", linewidth=1.5,
                 label="BIRL, raw beliefs (T = 1)")
    left.scatter(observed, y, s=130, color=ORANGE, zorder=4, marker="D", edgecolor="white",
                 linewidth=1.5, label="Observed")
    left.scatter(fitted, y, s=30, color=BLUE, zorder=5, edgecolor="white", linewidth=1,
                 label="BIRL, fitted belief temperature")
    for yi, o, f in zip(y, observed, fitted):
        left.text(max(o, f) + 0.03, yi, f"{o:.0%}", va="center", fontsize=8.5, color=INK)
    left.set_xlim(0.4, 1.06)
    left.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    left.set_yticks(y, [labels[n] for n in names])
    left.invert_yaxis()
    left.set_title("Inspects first: predicted vs observed")
    left.legend(loc="lower left", bbox_to_anchor=(0, -0.42), ncol=3, fontsize=8, handletextpad=0.2)

    t0 = [summary[n]["joint"]["map"]["level0_temperature"] for n in names]
    lo = [summary[n]["joint"]["level0_temperature_interval"][0] for n in names]
    hi = [summary[n]["joint"]["level0_temperature_interval"][1] for n in names]
    base = ROOT / "outputs/wording_resolution/level_counter_ablation/baselines/qwen3_vl"
    tail = "vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
    calibrated = {
        "448": accuracy_calibrated_temperature(base / "vstar-evidence-v1" / tail),
        "896": accuracy_calibrated_temperature(base / "vstar-evidence-v1-level0-896" / tail),
    }
    right.grid(axis="y", visible=False)
    right.set_xscale("log")
    right.axvline(1.0, color=GRAY, linestyle="--", linewidth=1)
    right.text(1.05, -0.75, "raw belief", fontsize=8, color=MUTED)
    for yi, n in zip(y, names):
        c = calibrated["896" if n.endswith("896") else "448"]
        right.scatter([c], [yi], marker="|", s=220, color=INK, linewidth=1.5, zorder=2)
    right.hlines(y, lo, hi, color=BLUE, linewidth=2.5, zorder=3)
    right.scatter(t0, y, s=55, color=BLUE, zorder=4, edgecolor="white", linewidth=1.5)
    for yi, v in zip(y, t0):
        right.text(v, yi - 0.3, f"{v:g}", ha="center", fontsize=8.5, color=INK)
    right.set_xlim(0.8, 16)
    right.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    right.set_xlabel("Level 0 belief temperature (log scale)")
    right.set_title("How confident the agent acts at Level 0")
    right.text(calibrated["448"] * 1.08, -0.75, "accuracy-calibrated", fontsize=8, color=MUTED, ha="center")
    right.set_ylim(len(names) - 0.5, -1.0)
    fig.savefig(FIG_DIR / "belief_temperature.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    environment_example(
        ATTRIBUTE_ENVIRONMENT_SAMPLE_ID,
        "fig1_environment.png",
    )
    environment_example(
        SPATIAL_ENVIRONMENT_SAMPLE_ID,
        "spatial_environment.png",
    )
    stopping_behaviour()
    prompt = json.loads(PROMPT_SUMMARY.read_text())
    prompt_sensitivity(prompt)
    level0_gap(prompt)
    baseline_comparison(json.loads(BASELINE_SUMMARY.read_text()))
    level0_cues()
    belief_temperature()
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
