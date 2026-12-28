# INSPECT wording and Level 0 resolution

The `no_level_counter` ablation ([results](level_counter_results.md)) brought first
inspection down from 166 to 134 of 169 questions (98% → 79%). This follow-up asks what
drives the remaining first inspections. It tests two candidates separately against the
same control, using the same 169 questions and pinned model:

| Condition | Action prompt | Level 0 long-side cap |
|---|---|---:|
| Control | `no_level_counter` | 448 px |
| Wording treatment | `unnumbered_inspect` | 448 px |
| Resolution treatment | `no_level_counter` | 896 px |

- **Wording treatment:** identical to the control except that INSPECT reads
  `I = INSPECT: reveal more evidence and continue the episode.` instead of
  `reveal evidence Level ℓ+1`. After this change, no level number remains in the
  Level 0 or Level 1 prompts. The Level 2 prompt still says "No further inspection is
  available at evidence Level 2", but Level 2 has no stopping decision and prompts
  carry nothing between steps, so it cannot affect the decisions being compared.
- **Combined cell (added before the run):** `unnumbered_inspect` at 896 px. It completes
  a 2×2 design and gives the condition with the fewest level cues. Prediction: if the
  level cues and the low resolution together explain the remaining first inspections,
  this cell has the lowest Level 0 inspection rate of the four.
- **Resolution treatment:** `configs/evidence/vstar_v1_level0_896.yaml` doubles the
  full-image cap at Level 0 and keeps Levels 1 and 2 unchanged. Its evidence version
  (`vstar-evidence-v1-level0-896`) keeps its outputs separate.

## Predictions fixed before collection

**Wording.** If the level number in the INSPECT description still works as a cue that
more evidence is expected, Level 0 inspection falls below the control's 79%, with
questions moving from inspect to answer. Accuracy should then fall further, for the same
reason as in the counter ablation: the extra immediate answers are overconfident. No
change means the remaining inspections are not driven by the numbering.

**Resolution.** If first inspections reflect how unreliable the first view is:

1. Level 0 forced-answer accuracy rises above the control's 46.7%.
2. Level 0 inspection falls below 79%.
3. The questions that switch to answering are mostly ones whose Level 0 forced answer
   is now correct.

Level 0 calibration (ECE, mean confidence vs accuracy) is reported for both resolutions.

| Outcome | Interpretation |
|---|---|
| Accuracy up, inspection down | Inspection responds to the quality of the first view |
| Accuracy up, inspection unchanged | Remaining inspections are a default that doesn't depend on the image |
| Accuracy unchanged | 896 px doesn't add usable detail; the test is uninformative about resolution |

## Run on the GPU pod

### 0. Check where the existing control lives

`--resume` reuses a completed control only if it is at exactly this path:

```bash
DATASET_ROOT=/workspace/data/raw/vstar_bench
RUN_ROOT=/workspace/outputs/level_counter_ablation
ls "$RUN_ROOT"/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy/no_level_counter/all/
```

If that lists `rollouts.jsonl` and `summary.json` and this is the same pod and software
environment, the control is reused. Otherwise point `RUN_ROOT` at the earlier output
folder, or let the control rerun. Rerunning costs one run and guarantees that all three
conditions share the same hardware.

### 1. Forced-answer baselines on the same pod

The BIRL features need forced-answer beliefs at all three levels for every question.
The 896 px treatment changes Level 0, so it needs its own file. Running both baselines
on this pod also means the rollouts match their baseline to bf16 precision, so the
loader's tolerance can stay strict.

```bash
for CONFIG in vstar_v1 vstar_v1_level0_896; do
  uv run python scripts/run_evidence_baseline.py --backend qwen3_vl --levels 0 1 2 \
    --dataset-root "$DATASET_ROOT" \
    --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
    --evidence-config configs/evidence/$CONFIG.yaml \
    --output-dir "$RUN_ROOT/baselines"
done
```

Outputs: `$RUN_ROOT/baselines/qwen3_vl/<evidence version>/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl`.

### 2. Smoke tests, then the full runs

```bash
run_policy() {
  uv run python scripts/run_sequential_policy.py \
    --dataset-root "$DATASET_ROOT" \
    --output-dir "$RUN_ROOT" \
    "$@"
}

run_policy --action-prompt-variant unnumbered_inspect --limit 1 &&
run_policy --action-prompt-variant no_level_counter \
  --evidence-config configs/evidence/vstar_v1_level0_896.yaml --limit 1 &&
run_policy --action-prompt-variant no_level_counter --resume &&
run_policy --action-prompt-variant unnumbered_inspect --resume &&
run_policy --action-prompt-variant no_level_counter \
  --evidence-config configs/evidence/vstar_v1_level0_896.yaml --resume
```

Set `DATASET_ROOT=data/raw/vstar_bench` if the dataset was downloaded with the
repository script. Each condition writes its own `rollouts.jsonl` and `summary.json`
under `$RUN_ROOT`, keyed by evidence version and prompt variant.

## Compare the three runs

```bash
uv run python - "$RUN_ROOT" <<'PY'
import sys
from pathlib import Path

from scripts.run_sequential_policy import load_rollout_records

root = Path(sys.argv[1]) / "qwen3_vl"
conditions = (
    ("Control", "vstar-evidence-v1", "no_level_counter"),
    ("Wording", "vstar-evidence-v1", "unnumbered_inspect"),
    ("Resolution", "vstar-evidence-v1-level0-896", "no_level_counter"),
)
control = None
for label, version, variant in conditions:
    path = root / version / "vstar_missing_reference_bbox/greedy" / variant / "all/rollouts.jsonl"
    records = load_rollout_records(path)
    if len(records) != 169:
        raise SystemExit(f"{label} has {len(records)}/169 questions in {path}")

    first_steps = [record["trajectory"]["steps"][0] for record in records]
    inspected = {
        record["sample_id"]: step["selected_action"] == "I"
        for record, step in zip(records, first_steps, strict=True)
    }
    forced_correct = sum(
        step["answer_uncertainty"]["predicted_index"] == record["answer"]["index"]
        for record, step in zip(records, first_steps, strict=True)
    )
    final_correct = sum(record["trajectory"]["correct"] for record in records)
    n = len(records)
    print(f"{label}: {sum(inspected.values())}/{n} inspected first, "
          f"{forced_correct/n:.1%} Level 0 forced-answer accuracy, "
          f"{final_correct/n:.1%} final accuracy")

    if control is None:
        control = inspected
    else:
        if inspected.keys() != control.keys():
            raise SystemExit(f"{label} and control contain different questions")
        stopped = sum(control[k] and not inspected[k] for k in control)
        started = sum(inspected[k] and not control[k] for k in control)
        print(f"  vs control: {100*(started-stopped)/n:+.1f} pp, "
              f"{stopped} inspect to answer, {started} answer to inspect")
PY
```

### Calibration at each resolution

```bash
for VERSION in vstar-evidence-v1 vstar-evidence-v1-level0-896; do
  PYTHONPATH=src:. uv run python scripts/compute_calibration.py --bootstrap 1000 \
    --predictions "$RUN_ROOT/baselines/qwen3_vl/$VERSION/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
done
```

### BIRL

Wording pair (448 px, same features). This gives the McNemar test and the paired
cost-to-utility bootstrap:

```bash
BASE448="$RUN_ROOT/baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl"
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --predictions-path "$BASE448" \
  --greedy-root "$RUN_ROOT/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy" \
  --conditions no_level_counter unnumbered_inspect \
  --compare unnumbered_inspect no_level_counter \
  --inspection-cost-max 5.0 \
  --output-dir outputs/inference/inspect_wording
```

Resolution treatment. Both conditions are named `no_level_counter`, so they can't share
one run of the script; fit each against its own baseline:

```bash
for VERSION in vstar-evidence-v1 vstar-evidence-v1-level0-896; do
  PYTHONPATH=src:. uv run python scripts/fit_birl_level_sensitivity.py \
    --predictions-path "$RUN_ROOT/baselines/qwen3_vl/$VERSION/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl" \
    --rollouts-path "$RUN_ROOT/qwen3_vl/$VERSION/vstar_missing_reference_bbox/greedy/no_level_counter/all/rollouts.jsonl" \
    --inspection-cost-grid -1 5 0.1 \
    --output-dir outputs/inference/level0_resolution/$VERSION
done
```

If you reuse a control collected on another pod, add `--forced-probability-tolerance 0.2`
to both scripts, as in the earlier prompt analysis.

## Reading the results

- **Run-to-run variation:** two same-pod controls differed on 0 of 169 questions;
  runs on different pods differed on 5 of 169. Treat a change of a few questions as
  weak evidence, and report the McNemar p-value for each treatment.
- **Separate effects:** each treatment changes one factor against the control. They are
  not run together, so an interaction between wording and resolution is not tested.
- **896 px features:** the resolution fit uses its own forced-answer beliefs, so a
  change in fitted weights can come from new beliefs as well as from new decisions.
  Compare the Level 0 inspection rates directly as well as through BIRL.
