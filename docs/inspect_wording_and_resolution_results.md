# INSPECT wording and Level 0 resolution: results

Results for [`inspect_wording_and_resolution_plan.md`](inspect_wording_and_resolution_plan.md),
plus the fourth cell (896 px with unnumbered INSPECT) added before the run, which
completes a 2×2 design.

```bash
R=outputs/wording_resolution/level_counter_ablation
for V in vstar-evidence-v1 vstar-evidence-v1-level0-896; do
  PYTHONPATH=src:. uv run python scripts/compute_calibration.py \
    --predictions $R/baselines/qwen3_vl/$V/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl \
    --output-dir outputs/inference/wording_resolution/calibration/$V
done
# 448 px: default, no counter, unnumbered
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --predictions-path $R/baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl \
  --greedy-root $R/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy \
  --conditions default no_level_counter unnumbered_inspect \
  --compare unnumbered_inspect no_level_counter --compare no_level_counter default \
  --inspection-cost-max 5.0 --forced-probability-tolerance 1e-6 \
  --output-dir outputs/inference/wording_resolution/birl/vstar-evidence-v1
# 896 px: no counter, unnumbered (own baseline)
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --predictions-path $R/baselines/qwen3_vl/vstar-evidence-v1-level0-896/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl \
  --greedy-root $R/qwen3_vl/vstar-evidence-v1-level0-896/vstar_missing_reference_bbox/greedy \
  --conditions no_level_counter unnumbered_inspect \
  --compare unnumbered_inspect no_level_counter \
  --inspection-cost-max 5.0 --forced-probability-tolerance 1e-6 \
  --output-dir outputs/inference/wording_resolution/birl/vstar-evidence-v1-level0-896
```

## Reproducibility

- **Same environment as the earlier runs.** This pod's `default` and `no_level_counter`
  runs matched the earlier ones on **169 of 169** action sequences each.
- **Baselines.** Both forced-answer baselines were collected on the same pod. Every
  rollout's forced-answer pass matched its baseline exactly (0 drift), so the BIRL fits
  use strict matching. The new 448 px baseline differs from the original baseline file by
  the same bf16 drift seen before (up to 0.14), but its accuracy is unchanged at Levels
  0 and 1 (46.7%, 94.7%). Level 2 is 97.0% here vs 97.6% before: one question changes.

## The first view at 896 px

| Level 0 forced answer | 448 px | 896 px |
|---|---:|---:|
| Accuracy | 46.7% | **61.5%** |
| Mean confidence | 0.84 | 0.89 |
| ECE | 0.37 [0.31, 0.44] | 0.28 [0.22, 0.34] |
| Wrong answers with confidence ≥ 0.99 | 19 | 13 |

A sharper first view makes the Level 0 answer much more accurate. It is still badly
overconfident, though less so. Levels 1 and 2 are unchanged by design.

## Behaviour: the 2×2

**Level 0 inspection** (the plan's primary outcome):

|  | Numbered INSPECT ("reveal evidence Level 1") | Unnumbered ("reveal more evidence") |
|---|---:|---:|
| **448 px** | 134/169 (79%), control | 123/169 (73%) |
| **896 px** | 109/169 (64%) | **95/169 (56%)** |

For reference, the original prompt (with the counter) gives 166/169 (98%).

| Condition | L1 inspect | Mean inspections | Final accuracy | Answered at L0 | …of which correct |
|---|---:|---:|---:|---:|---:|
| Default prompt, 448 px | 41/166 | 1.22 | 94.7% | 3 | 2 |
| No counter, 448 px (control) | 14/134 | 0.88 | 88.8% | 35 | 23 (66%) |
| No counter, unnumbered, 448 px | 13/123 | 0.80 | 84.6% | 46 | 28 (61%) |
| No counter, 896 px | 13/109 | 0.72 | **91.1%** | 60 | 50 (**83%**) |
| No counter, unnumbered, 896 px | 13/95 | 0.64 | 86.4% | 74 | 57 (77%) |

**Paired tests on the Level 0 decision** (exact McNemar):

| Comparison | Inspect → answer | Answer → inspect | p |
|---|---:|---:|---:|
| Unnumbered vs control (448 px) | 13 | 2 | 0.007 |
| 896 px vs control (no counter) | 36 | 11 | 0.0004 |
| Unnumbered + 896 px vs control | 45 | 6 | 2×10⁻⁸ |
| Unnumbered vs numbered, at 896 px | 16 | 2 | 0.001 |
| 896 px vs 448 px, unnumbered | 37 | 9 | 4×10⁻⁵ |

![Level 0 inspection and accuracy as cues are removed and resolution rises](figures/level0_cues.png)

## Results against the predictions

### Wording: prediction supported

- Removing the level number from the INSPECT description lowered Level 0 inspection by
  6 points at 448 px (79% → 73%) and 8 points at 896 px (64% → 56%). Both changes are
  significant and point the same way.
- As predicted, the extra immediate answers are overconfident and often wrong: only 61%
  of the Level 0 answers are correct at 448 px, and final accuracy drops a further
  4 points (88.8% → 84.6%).
- **Conclusion:** the numbering in the INSPECT description is a second, weaker level
  cue. Together with the counter, the two cues account for about 25 of the
  98 points of first inspection at 448 px.

### Resolution: prediction supported, on all three counts

1. Level 0 forced-answer accuracy rose from 46.7% to 61.5%.
2. Level 0 inspection fell by 15 points with numbered INSPECT (79% → 64%) and 17 points
   with unnumbered (73% → 56%).
3. The questions answered immediately are mostly answered correctly: 83% at 896 px vs
   66% at 448 px (numbered). Final accuracy **rose** to 91.1%, the only cue-removal
   condition that recovered accuracy.

Resolution also moves questions the other way: 11 questions that were answered at
448 px are inspected at 896 px. It changes *which* questions the model stops on, not
only how many. This matches the first row of the plan's interpretation table:
**first inspection responds to the quality of the first view.**

### Interaction

The two effects add up: wording −6 / −8 points and resolution −15 / −17 points, in
either order. There is no sign of an interaction at this sample size.

## BIRL fits

Levels 1–2 fit:

| Condition | MAP (gain, cost, utility) | 90% cost | Cost / utility | Predicted L0 inspect | …with calibrated L0 beliefs | Observed |
|---|---|---|---:|---:|---:|---:|
| Default, 448 | (4.5, 1.3, 4.5) | [1.0, 1.7] | 0.28 | 57% | 98% | 98% |
| No counter, 448 | (6, 2.9, 5) | [2.3, 3.7] | 0.54 | 43% | 97% | 79% |
| Unnumbered, 448 | (4, 2.5, 4.5) | [2.0, 3.2] | 0.55 | 38% | 91% | 73% |
| No counter, 896 | (4.5, 2.6, 5) | [2.0, 3.4] | 0.51 | 29% | 77% | 64% |
| Unnumbered, 896 | (2.5, 2.1, 5) | [1.6, 2.8] | 0.42 | 28% | 69% | 56% |

The 896 px fits use the 896 px baseline, so their Level 0 beliefs and their calibration
temperature are their own. The paired cost/utility difference, unnumbered minus
numbered, is +0.007 [−0.10, +0.16] at 448 px and −0.09 [−0.23, +0.05] at 896 px.

- **The wording change doesn't move the inferred preferences.** Removing the number
  changes behaviour at Level 0, but the Level 1–2 cost-to-utility ratio is unchanged.
  This fits a cue that acts on the first decision, not a change in what the model
  values.
- **The Level 0 gap narrows but persists.** Every cue removed and every gain in
  resolution brings observed Level 0 inspection closer to what the later decisions
  predict. The gap above the raw-belief prediction shrinks from 41 points (default) to
  35–36 (cues partly removed) and 28 (no cues, 896 px), but it never closes.
- **Observed behaviour sits between the two belief models.** Without cues, the model
  inspects less than calibrated beliefs predict (56% vs 69% at 896 px, unnumbered) but
  far more than its raw, overconfident beliefs predict (28%). Both 896 px conditions
  are 13 points below the calibrated prediction, against 18 points for both 448 px
  conditions without the counter.

## What this adds to the story

1. **The 98% first inspection has three identifiable parts.** At 448 px, the level
   counter accounts for about 19 points and the INSPECT numbering for about 6. A
   sharper first view removes another 15–17 points. With all three changed, the model
   inspects first on 56% of questions.
2. **Explicit level cues make the agent over-inspect, and removing them reveals
   premature commitment.** At 448 px, the immediate answers that appear when cues are
   removed are only 61–66% correct.
3. **When the first view is better, stopping early is justified.** At 896 px the
   immediate answers are 77–83% correct, and with only the counter removed, overall
   accuracy recovers to 91%. The agent's stopping decision responds to the information
   in the view, but its confidence still overstates it.
4. **Implication for evaluation:** how often an agent gathers more evidence depends
   strongly on how the task is framed. In this setup the framing effect (about 25
   points) is comparable to doubling the image resolution (about 16 points).

## Caveats

- One greedy run per condition. All the main effects are far larger than the
  run-to-run variation (0 of 169 questions between same-pod controls) and significant by
  McNemar, but small differences between cells, such as the size of the interaction,
  are not reliable.
- 169 questions; 54 spatial.
- The calibrated-belief predictions use one in-sample temperature per resolution,
  fitted with the true answers.
