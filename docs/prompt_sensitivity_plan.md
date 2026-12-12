# Prompt-sensitivity analysis plan

This document fixes the prompt variants, hypotheses, and comparison metrics
before collecting any variant trajectories. Only the sequential action prompt
changes. The forced-answer prompt, evidence images, available action codes,
single-token scoring, greedy action selection, and inference model remain
unchanged.

## Why this experiment

Two results motivate it:

- **Calibration** (`calibration_results.md`): at Level 0 the forced-answer belief
  is badly overconfident (mean confidence 0.84 against 47% accuracy), yet the
  greedy policy inspects in 166 of 169 episodes.
- **Level sensitivity** (`level_sensitivity_results.md`): the weights fitted to
  Level 1–2 decisions alone, about (gain 4–4.5, cost 1.3–1.4, utility 5), predict
  Level 0 inspection of **56%**, against **98%** observed. Level 0 behaviour is
  not explained by the preferences that explain the model's later decisions.

The leading explanation is that the action prompt itself drives Level 0
inspection. These runs test that, and test whether BIRL tracks an incentive
that is changed on purpose.

## Control and variants

`default` is the control. Its prompt is byte-for-byte identical to the one used
for the original 169-question greedy run. This was checked for all 169 questions
at all 3 levels.

Each treatment makes one conceptual change from the control:

| CLI value | Treatment | Exact change at Levels 0 and 1 |
|---|---|---|
| `answer_first` | Order and framing | Replace "You may inspect for more visual evidence or answer now." with "You may answer now or inspect for more visual evidence." List answer actions A–D before `I = INSPECT`. |
| `confidence` | Confidence instruction | Add "Inspect only if you are not confident in your answer from the current image." |
| `stated_cost_low` | Explicit incentive, low cost | Add "Each inspection costs 1 point. A correct answer earns 10 points, and an incorrect answer earns 0 points." |
| `stated_cost_high` | Explicit incentive, high cost | Same sentence with "costs 5 points". The two cost prompts differ only in that number. |

At Level 2, inspection is unavailable, so every variant uses the unchanged
control wording and lists only the answer actions. Every prompt keeps the same
final instruction and suffix:

```text
Respond with exactly one available action code and no additional text.
Action:
```

## Choosing the two costs

Using the forced-evidence baseline accuracies, here is the expected gain from
one inspection, in points out of 10:

| Step | All questions | Attribute | Spatial |
|---|---:|---:|---:|
| Level 0 → 1 | +4.8 (47% → 95%) | +5.9 (41% → 100%) | +2.4 (59% → 83%) |
| Level 1 → 2 | +0.3 (95% → 98%) | ≈ 0 (100% → 99%) | +1.1 (83% → 94%) |

A model that maximised the stated points would therefore:

- **at cost 1:** still inspect at Level 0 for both categories; at Level 1, answer
  attribute questions and treat spatial ones as roughly break-even.
- **at cost 5:** inspect at Level 0 for attribute questions (5.9 > 5) but answer
  spatial ones (2.4 < 5); answer at Level 1.

These are reference points, not claims about what Qwen will do. Qwen does not
know these accuracies. The main tests below are directional and compare the
two cost conditions with each other. That avoids depending on the model's
unknown built-in cost: the control's Level 1–2 fit already implies a
cost-to-utility ratio of about 1.4 / 5 ≈ 0.28, which is higher than the stated
1/10, so a comparison of a single cost condition with the control would have no
predictable direction.

## Predictions fixed before collection

### `answer_first`

- **Primary:** Level 0 inspection falls below the control's 98%, moving toward
  the ~56% that the control's Level 1–2 weights predict. A large drop supports
  the prompt explanation of the Level 0 gap.
- Mean inspections decrease.
- The Level 1–2 BIRL fit stays close to the control's. Ordering should mainly
  affect the Level 0 default, not later trade-offs.

### `confidence`

- Inspection becomes more selective: low-entropy states are answered earlier.
- The point-biserial correlation between Level 1 normalized answer entropy and
  the Level 1 inspect decision is more positive than in the control (0.54).
- Level 0 inspection rises with Level 0 entropy. Because the Level 0 belief is
  overconfident, any drop in Level 0 inspection may come with lower accuracy
  for questions answered at Level 0.

### `stated_cost_low` vs `stated_cost_high`

- **Behaviour:** inspection at Level 1 and mean inspections are lower under
  `stated_cost_high` than under `stated_cost_low`. Level 0 inspection drops
  clearly only under `stated_cost_high`, with spatial questions dropping more
  than attribute questions.
- **BIRL validity (primary):** the fitted cost-to-utility ratio
  `posterior_mean(inspection_cost) / posterior_mean(answer_utility)` is higher
  under `stated_cost_high` than under `stated_cost_low`. Check this for both
  the all-levels fit and the Level 1–2 fit. The MAP-weight ratio is a
  secondary check.
- If behaviour responds to the cost but the fitted ratio does not move up, the
  reward parameterization is not tracking the intervention as intended.
- Each cost condition vs. the control is reported descriptively, with no
  directional prediction.

## Prespecified comparisons

For each variant, report:

1. Level 0 inspection rate over all questions, overall and by category.
2. Level 1 inspection rate among questions that reach Level 1, overall and by
   category.
3. Mean inspections per question.
4. Final-answer accuracy, overall and by terminal level.
5. Point-biserial correlation between Level 1 normalized answer entropy and the
   Level 1 inspect indicator among questions that reach Level 1.
6. Hard-action BIRL on the refined grid, fitted two ways: **all levels** and
   **Levels 1–2 only** (`scripts/fit_birl_level_sensitivity.py`). Report MAP,
   posterior mean, 90% credible intervals and 90% question-bootstrap intervals.
7. **Level 0 gap:** the Level 0 inspection rate predicted by the Level 1–2 MAP
   weights vs. the observed rate.
8. Held-out mean action log score.
9. Cost-to-utility ratio from posterior means and from MAP weights. A pointwise
   posterior ratio is not used, because the grid includes zero utility.

We would use the same 169 questions, evidence configuration, model revision, greedy
single-token policy, split seed, grid and forced-answer feature file for every
run. The forced-answer features come from the baseline file, so they are the
same in every analysis.

## Run protocol

1. **Smoke test each variant** with `--limit 5`. Check that
   `summary.json` records the right `action_prompt_variant`, and that the
   forced-answer probabilities in the rollouts match the baseline
   `predictions.jsonl`.
2. **Control reproducibility check:** rerun `default` with `--limit 20` and
   compare its actions with the original run in `greedy/all/`. 14 of the
   original 335 inspect-or-answer decisions had INSPECT and the best answer
   within 0.5 logits (bf16), so a few flips are possible.
   - If the actions match (or nearly so), the original run in `greedy/all/` is
     the control.
   - If not, rerun `default` in full and use `greedy/default/all/` as the
     control.
3. **Full runs, in priority order:** `answer_first`, `stated_cost_high`,
   `stated_cost_low`, `confidence`. If compute allows only two, run
   `answer_first` and `stated_cost_high`, and report the cost result as
   descriptive only, since the directional test needs both costs.

Outputs go to
`outputs/trajectories/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/greedy/<variant>/all/`.

```bash
for VARIANT in answer_first stated_cost_high stated_cost_low confidence; do
  uv run python scripts/run_sequential_policy.py \
    --dataset-root /workspace/data/raw/vstar_bench \
    --evidence-config configs/evidence/vstar_v1.yaml \
    --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
    --model-config configs/models/qwen3_vl_4b.yaml \
    --action-prompt-variant "$VARIANT" \
    --output-dir /workspace/outputs/trajectories
done
```

## Known details that apply to every run

- **Tie-breaking:** when INSPECT and an answer have exactly equal scores, the
  greedy policy picks the first action in the legal-action order, which is
  always INSPECT. This is the order of the scored actions, not the order in the
  prompt, so it is the same in every variant (`answer_first` included). It
  affected 2 of 335 decisions in the original run.
- **Each run recomputes the forced-answer pass.** It should match the baseline
  file. Any mismatch is a reproducibility issue to report, not a treatment
  effect.
