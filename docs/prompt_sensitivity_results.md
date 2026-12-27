# Prompt-sensitivity results

These runs test the hypotheses fixed in `prompt_sensitivity_plan.md`. Only the
sequential action prompt changed. All runs used the same 169 questions, model
revision and greedy single-token policy. All BIRL fits use the same reward
features, taken from the forced-evidence baseline file.

```bash
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py
```

Outputs: `outputs/inference/prompt_sensitivity/summary.json` and `report.md`.

## Setup and reproducibility

- **Conditions:** `original` (the first greedy run, older pod), `default` (control,
  rerun on the new pod), `answer_first`, `stated_cost_low` (1 point per inspection),
  `stated_cost_high` (5 points), `confidence`.
- **The control reproduces.** `default` matches `original` on 164 of 169 action
  sequences. Its Level 1–2 fit is (4.5, 1.3, 4.5) vs (4, 1.3, 5), with the same cost
  interval [1, 1.7].
- **Forced-answer drift.** On the new pod, the forced-answer pass differs from the
  baseline file by up to 0.14 in probability. 71 of about 376 states differ by more
  than 0.01, almost all uncertain Level 0 states, and the predicted answer changes in
  2 states. The drift is identical in all five new runs, so it comes from the new
  pod's hardware or library versions, not from the prompts. All conditions are
  compared with the `default` rerun from the same pod. The loader's
  `forced_probability_tolerance` was set to 0.2 for this analysis.
- **BIRL grid:** gain 0–20 (step 0.5), cost −1 to 3 (step 0.1), utility 0–12
  (step 0.5); 500 bootstrap resamples of questions; held-out scores use the
  135/34 split (seed 42).

## Behaviour

| Condition | L0 inspect | L1 inspect | Mean inspections | Accuracy | corr(L1 entropy, inspect) |
|---|---:|---:|---:|---:|---:|
| original | 0.98 | 0.25 | 1.22 | 0.953 | 0.51 |
| **default (control)** | **0.98** | **0.25** | **1.22** | **0.947** | **0.51** |
| answer_first | 0.98 | 0.26 | 1.23 | 0.947 | 0.53 |
| stated_cost_low | 0.99 | 0.20 | 1.19 | 0.941 | 0.40 |
| stated_cost_high | 0.99 | 0.26 | 1.24 | 0.941 | 0.43 |
| confidence | 0.96 | 0.13 | 1.08 | 0.935 | 0.57 |

Level 1 inspection rate by category (attribute / spatial):

| Condition | Attribute | Spatial |
|---|---:|---:|
| default | 0.12 | 0.50 |
| answer_first | 0.04 | 0.72 |
| stated_cost_low | 0.10 | 0.43 |
| stated_cost_high | 0.15 | 0.48 |
| confidence | 0.04 | 0.31 |

Level 0 inspection is 0.94–0.98 for attribute questions and 1.00 for spatial
questions in every condition.

## BIRL fits (hard likelihood)

**Levels 1–2 only (main estimate):**

| Condition | MAP (gain, cost, utility) | Posterior mean | 90% cost | Bootstrap 90% MAP cost | Cost / utility | Predicted L0 inspect | Held-out log score |
|---|---|---|---|---|---:|---:|---:|
| default | (4.5, 1.3, 4.5) | (4.8, 1.33, 4.8) | [1.0, 1.7] | [1.0, 1.7] | 0.275 | 0.57 | −0.441 |
| answer_first | (4, 1.2, 4.5) | (4.2, 1.24, 4.8) | [0.9, 1.6] | [0.9, 1.6] | 0.255 | 0.57 | −0.703 |
| stated_cost_low | (1, 1.5, 5) | (1.5, 1.49, 4.9) | [1.2, 1.8] | [1.1, 1.9] | 0.303 | 0.38 | −0.442 |
| stated_cost_high | (2, 1.2, 5) | (2.5, 1.20, 4.9) | [0.9, 1.5] | [0.9, 1.5] | 0.244 | 0.50 | −0.438 |
| confidence | (2.5, 2.1, 4.5) | (2.5, 2.16, 4.9) | [1.7, 2.6] | [1.7, 2.7] | 0.444 | 0.35 | −0.295 |

**All levels:**

| Condition | MAP | 90% cost | Cost / utility | Predicted L0 inspect | Held-out log score |
|---|---|---|---:|---:|---:|
| default | (6, −0.2, 4.5) | [−0.3, 0.4] | 0.008 | 0.83 | −0.564 |
| answer_first | (5.5, −0.2, 4.5) | [−0.3, 0.3] | −0.010 | 0.82 | −0.762 |
| stated_cost_low | (3, −0.2, 4.5) | [−0.4, 0.2] | −0.041 | 0.79 | −0.598 |
| stated_cost_high | (4, −0.3, 4.5) | [−0.4, 0.0] | −0.051 | 0.83 | −0.506 |
| confidence | (5.5, 0.5, 5) | [0.3, 0.7] | 0.103 | 0.71 | −0.554 |

**Primary cost test** (`stated_cost_high` minus `stated_cost_low`, posterior-mean
cost/utility, paired question bootstrap):

- Levels 1–2: **−0.059**, 90% [−0.096, −0.027]; positive in 0% of resamples.
- All levels: −0.010, 90% [−0.055, +0.016].

## Results against the prespecified predictions

### `answer_first`: prediction not supported

- Level 0 inspection stayed at **98%**. The predicted drop toward ~56% did not
  happen. Action order and "answer now" framing do **not** explain the Level 0
  default.
- Overall Level 1 inspection was also unchanged (0.26 vs 0.25), but only because two
  opposite changes cancelled out. Attribute questions dropped from 0.12 to 0.04 and
  spatial questions rose from 0.50 to 0.72. Putting the answers first made the
  policy *more* category-dependent.
- The Level 1–2 weights barely moved (cost 1.24 vs 1.33), as predicted. But held-out
  fit got much worse (−0.70 vs −0.44): one shared reward can't describe the
  stronger attribute/spatial split. A category-specific fit would be needed.

### `stated_cost_low` vs `stated_cost_high`: the incentive did not work

- **Behaviour didn't respond to the stated cost.** Level 0 inspection was 99% at
  both costs, including spatial questions at cost 5, where a points-maximising
  agent should answer (+2.4 expected points < 5). The high-cost run inspected
  slightly *more* at Level 1 (0.26 vs 0.20). Both cost prompts weakened the link
  between inspecting and entropy (0.40–0.43 vs 0.51).
- **BIRL followed the behaviour, not the instruction.** The Level 1–2
  cost-to-utility ratio is lower under the high cost (difference −0.059, interval
  excludes 0). That matches the high-cost run's slightly higher Level 1 inspection.
- **Interpretation:** this is a failed manipulation, not a failure of BIRL. The plan's
  validity test assumed the stated cost would change behaviour; Qwen3-VL-4B didn't
  act on the stated points. The result shows the inferred reward follows what the
  model *does*, rather than what the prompt says it should value. That is the
  intended property, but this experiment can't confirm that BIRL recovers a real
  change in preference, because none occurred. Under the plan's rules, the cost
  comparison is reported as inconclusive for validity.

### `confidence`: prediction supported

- The only treatment with a clear effect. Level 1 inspection roughly halved
  (0.25 → 0.13; attribute 0.12 → 0.04, spatial 0.50 → 0.31). Mean inspections fell
  1.22 → 1.08. Accuracy dropped slightly (94.7% → 93.5%; spatial 85% → 83%).
- Inspection became more selective, as predicted: the entropy–inspect correlation
  rose 0.51 → 0.57.
- **BIRL picked up the change.** Level 1–2 inspection cost rose from 1.33 [1.0, 1.7]
  to 2.16 [1.7, 2.6], with little overlap; cost/utility rose 0.275 → 0.444. Under
  the all-levels fit, the cost moved from about 0 to 0.5 [0.3, 0.7]. This is the
  clearest evidence that the inferred reward tracks a behavioural change produced
  by the prompt.
- Level 0 inspection fell only slightly (98% → 96%, all from attribute questions),
  even though the instruction applies there too and the model's Level 0 answers are
  usually high-confidence.

## Overall conclusions

> **Follow-up (27 Dec):** the untested candidate in conclusion 2 was tested. Removing
> "Current evidence level: ℓ of 2" cut Level 0 inspection from 98% to 79% and raised the
> fitted Levels 1–2 inspection cost from 1.3 to 2.9. See
> [`level_counter_results.md`](level_counter_results.md).

1. **Level 0 inspection is a robust default.** It stays at 96–99% under every prompt
   tested: answer-first ordering, stated costs, and an explicit instruction to
   inspect only when unsure. In every condition the Level 1–2 weights predict much
   less Level 0 inspection (35–57%) than observed. The gap is real, but it isn't
   explained by action order, framing or stated incentives.
2. **Remaining candidate explanations, untested here:** the "Current evidence
   level: 0 of 2" line, which was kept in every variant and signals unfinished
   evidence; or the downsampled 448-px Level 0 image itself, which the model may
   recognise as low resolution regardless of its answer confidence. A variant
   without the level counter would test the first.
3. **The later stopping decision is prompt-sensitive, and BIRL tracks it.** The
   confidence instruction made the model stop earlier, and the fitted inspection
   cost rose accordingly. Answer-first ordering changed *which* questions get a
   second look, which a single shared reward fits poorly.
4. **Stated numerical incentives were ignored.** Neither 1 nor 5 points per
   inspection changed behaviour in the expected direction.
5. **For the write-up:** report the `default` Level 1–2 fit as the main estimate,
   the confidence result as the positive validity check, the cost result as a
   failed manipulation, and the Level 0 default as robust to these prompt changes.
   Mention the pod-to-pod forced-answer drift and that the control reproduced on
   164/169 questions.

## Caveats

- Greedy decoding, one run per condition. Differences of a few questions (for
  example 0.20 vs 0.26 in Level 1 inspection, about 10 decisions) are close in size to
  the control-vs-original difference (5 of 169 action sequences), so this would be treayted  as
  weak evidence. Only the `confidence` changes and the `answer_first`
  category split are large compared with control-vs-original differences.
- 169 questions; spatial results rest on 54 questions.
- The BIRL results assume the hard-max Boltzmann model with belief-based utility.
  The `answer_first` held-out drop points to category heterogeneity that this model
  doesn't capture.
