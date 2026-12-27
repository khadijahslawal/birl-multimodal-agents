# Level-counter ablation results

This tests the prespecified follow-up in
[`level_counter_ablation_plan.md`](level_counter_ablation_plan.md). `no_level_counter`
removes only the line `Current evidence level: ℓ of 2.` from the action prompt, at
every level. The INSPECT action still says "reveal evidence Level ℓ+1", as the plan
specifies.

```bash
# copy the run beside the other prompt variants, then:
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --include-level-counter-ablation --inspection-cost-max 5.0
# same-pod pair only:
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --greedy-root outputs/level_counter_ablation_new_pod \
  --conditions default no_level_counter --inspection-cost-max 5.0 \
  --output-dir outputs/inference/level_counter_ablation
```

Outputs: `outputs/inference/prompt_sensitivity/` (all variants) and
`outputs/inference/level_counter_ablation/` (the pair).

## Setup

- **Control.** The `default` rerun on this pod matched the earlier prompt-sensitivity
  `default` on **169 of 169** action sequences, and the forced-answer drift from the
  baseline file is identical (up to 0.14). So `no_level_counter` can be compared with
  all earlier variants, not just its own control.
- **Grid.** The inspection-cost grid now runs from −1 to 5. The `no_level_counter` cost
  interval reached the old edge at 3.0. Results for the earlier variants are unchanged
  (to ±0.01).

## Behaviour

| | Default | No level counter |
|---|---:|---:|
| Inspect at Level 0 | 166/169 (98%) | **134/169 (79%)** |
| Inspect at Level 1 (if reached) | 41/166 (25%) | 14/134 (10%) |
| Mean inspections | 1.22 | 0.88 |
| Accuracy | 94.7% | **88.8%** |
| corr(Level 1 entropy, inspect) | 0.51 | 0.77 |

- **Level 0:** all 32 questions that changed went from inspect to answer, and none the
  other way (exact McNemar p = 5×10⁻¹⁰).
- **By category:** attribute questions inspected at Level 0 fell from 112/115 to 88/115,
  and at Level 1 from 14/112 to **0/88**. Spatial questions fell from 54/54 to 46/54 at
  Level 0, and from 27/54 to 14/46 at Level 1.
- **Who answers immediately:** the 35 questions answered at Level 0 are the ones the
  model is most confident about (mean forced-answer confidence 0.96, against 0.81 for
  those it inspects). They really are easier at Level 0, with 69% forced-answer accuracy
  against 41%. But at 0.96 confidence they are badly overconfident: 12 of the 35 are
  answered wrongly, which accounts for most of the 6-point accuracy drop. 27 of the 35
  are attribute questions.
- **Level 1:** the remaining second inspections track uncertainty much more closely
  (correlation 0.51 → 0.77).

## BIRL fits

| Fit | Default | No level counter |
|---|---|---|
| Levels 1–2: MAP (gain, cost, utility) | (4.5, 1.3, 4.5) | (6.5, 2.9, 5) |
| Levels 1–2: 90% cost | [1.0, 1.7] | **[2.3, 3.7]** |
| All levels: MAP | (6, −0.2, 4.5) | (5, 1.0, 5.5) |
| All levels: 90% cost | [−0.3, 0.4] | **[0.7, 1.3]** |
| Level 0 inspection predicted by Levels 1–2 MAP | 57% | 44% |
| … with calibrated Level 0 beliefs | 98% | 98% |
| Level 0 inspection predicted by all-levels MAP | 83% | 64% |
| Observed Level 0 inspection | 98% | 79% |

The paired bootstrap of the cost-to-utility ratio, no counter minus default, is
+0.27 [+0.06, +0.48] for the Levels 1–2 fit and +0.17 [+0.08, +0.26] for the
all-levels fit.

"Calibrated Level 0 beliefs" scales the Level 0 forced-answer probabilities by a single
temperature (T ≈ 10.1) fitted so that confidence matches accuracy; mean confidence then
becomes 0.46 against 47% accuracy. This is a diagnostic: it uses the true answers.

## Findings against the plan

1. **Prediction supported: the counter drives much of the near-universal first
   inspection.** Removing it cut Level 0 inspection by 19 points, the largest Level 0
   change of any prompt variant. Every earlier variant kept the counter, which explains
   why none of them moved Level 0 inspection.
2. **The counter also drives second inspections.** Without "1 of 2", Level 1 inspection
   fell from 25% to 10%, and to zero for attribute questions. BIRL picks this up: the
   Levels 1–2 inspection cost rises from 1.3 to 2.9, with non-overlapping intervals.
   The model acts as if a stated "of 2" makes inspecting cheaper.
3. **Without the cue, the model stops on its own confidence, and that confidence is
   miscalibrated.** It answers the questions it is most sure about, but at 0.96
   confidence only 69% are right. This is the failure the proposal set out to detect:
   stopping early with unjustified high confidence. Removing the cue makes it visible.
4. **Decisions become more consistent with one reward.** The all-levels fit no longer
   puts the cost at zero; it is now clearly positive (1.0 [0.7, 1.3]), so the fit no
   longer has to treat inspection as free to explain Level 0. Its Level 0 prediction
   is still about 15 points below what is observed (64% vs 79%, as 83% vs 98% with
   the counter), and the Levels 1–2 weights still under-predict Level 0 inspection
   (44% vs 79%). Some inconsistency remains.
5. **Calibrated beliefs don't explain Level 0 on their own.** With the counter, a
   calibrated Level 0 belief reproduces the 98% rate. Without it, the same calculation
   still predicts 98%, but only 79% is observed. Across the earlier variants the
   calibrated prediction ranges from 78% to 98% while the observed rate stays at
   96–99%. The earlier match was therefore partly a coincidence: the counter was
   pushing the model to inspect, and that happened to land near what a calibrated agent
   would do. Without the counter, the model sits between an agent that uses its raw,
   overconfident belief (44%) and one that uses a calibrated belief (98%).

## What this changes in the write-up

- Replace "the first inspection is a fixed default that no prompt change removes"
  with: **the near-universal first inspection is largely a response to the explicit
  level counter.** Without the counter, the model stops early when confident, inherits
  the overconfidence of its Level 0 answers, and loses accuracy.
- The level counter is also the strongest lever on the inferred inspection cost found
  so far (1.3 → 2.9), stronger than the confidence instruction (1.3 → 2.2).
- About 79% Level 0 inspection remains without the counter. The INSPECT description
  still names the next level, and the Level 0 image is low resolution; either could
  account for the rest.

## Caveats

- One greedy run. The change at Level 0 (32 questions, all in one direction) is far
  beyond the run-to-run variation seen before (0 of 169 between same-pod controls,
  5 of 169 between pods).
- 169 questions; only 8 spatial questions are answered at Level 0.
- The calibrated-belief diagnostic uses one in-sample temperature fitted with the true
  answers.
