# Level 0 vs. later decisions: sensitivity of the BIRL fit

**Why:** `docs/calibration_results.md` shows that the forced-answer belief is badly
overconfident at Level 0 (ECE 0.37, mean confidence 0.84 against 47% accuracy), and that
the greedy policy still inspects at Level 0 in 166 of 169 episodes. Answer utility uses
that belief, so the Level 0 decisions might be forcing the reward fit into an unusual
shape. This analysis fits the same hard-action BIRL model on different subsets of
decisions to check.

```bash
PYTHONPATH=src uv run python scripts/fit_birl_level_sensitivity.py
```

Output: `outputs/inference/real/level_sensitivity/summary.json`. Code:
`scripts/fit_birl_level_sensitivity.py`; tests: `tests/test_fit_birl_level_sensitivity.py`.

## Setup

- Same model as `fit_birl.py`: belief-based utility, hard Bellman backup, Boltzmann
  policy, $\beta = 1$, uniform prior. The planner is unchanged; Level 0 Q-values still
  look ahead to Levels 1 and 2. **Only the likelihood terms are filtered.**
- Decision subsets: **all** levels; **level1+** (Level 1 and 2 decisions only); **level0**
  (Level 0 decisions only).
- Question sets: all 169 questions, and the 135-question `fit_birl` train split
  (seed 42, 20% test). The train-split, all-levels fit reproduces the refined-grid
  result in `inference_results.md` exactly: MAP (11, 0.4, 5).
- Grid: gain 0–20 in steps of 0.5, cost −1 to 2 in steps of 0.1, utility 0–12 in steps
  of 0.5 (31,775 candidates). Utility now has a half-step, which addresses the
  utility-coverage gap found in the off-grid recovery.
- **Question bootstrap:** 500 resamples of questions with replacement, refitting each
  time. It gives the spread of the MAP across datasets. This is a different quantity
  from the credible interval, which assumes the model is correct.
- "Predicted L0 inspect" = mean Level 0 INSPECT probability over all 169 questions under
  the fit's MAP weights. The observed rate is **0.982**.

## Results

| Questions | Decisions used | N | MAP (gain, cost, utility) | 90% credible: gain | cost | utility | Bootstrap 90% of MAP: gain | cost | Predicted L0 inspect |
|---|---|---:|---|---|---|---|---|---|---:|
| 169 | all | 376 | (5.5, −0.2, 5) | [4, 10.5] | [−0.3, 0.4] | [4, 6.5] | [3, 19] | [−0.3, 0.5] | 0.83 |
| 169 | level1+ | 207 | (4, 1.3, 5) | [2, 8] | [1.0, 1.7] | [4.5, 6.5] | [1.5, 9.5] | [1.0, 1.8] | 0.56 |
| 169 | level0 | 169 | (2.5, −1.0\*, 8.5) | [0.5, 9.5] | [−1.0\*, −0.9] | [3.5, 12\*] | — | — | 0.94 |
| 135 train | all | 301 | (11, 0.4, 5) | [7, 16.5] | [0, 0.6] | [4, 6.5] | [4.5, 20\*] | [−0.3, 0.7] | 0.78 |
| 135 train | level1+ | 166 | (4.5, 1.4, 5) | [2, 8.5] | [1.0, 1.8] | [4, 6.5] | [1.5, 11.5] | [1.0, 1.8] | 0.56 |
| 135 train | level0 | 135 | (20\*, −1.0\*, 12\*) | [6.5, 20\*] | [−1.0\*, −0.7] | [3, 12\*] | — | — | 0.96 |

\* at the edge of the grid. The Level 0-only posterior keeps pushing toward rewarding
inspection more, so it is not bounded on this grid.

## Findings

1. **Level 0 and later decisions imply incompatible preferences.** Decisions at
   Levels 1–2 alone give a clearly **positive inspection cost** (about 1.3–1.4,
   interval [1.0, 1.8]). Level 0 decisions alone want the cost as **negative** as the
   grid allows, meaning inspection is rewarded for its own sake. The all-levels fit
   (cost about −0.2 to 0.4) is a compromise between two regimes rather than a single
   preference.

2. **The preferences that explain later choices don't explain Level 0.** Under the
   level1+ weights, the model would inspect at Level 0 about **56%** of the time; it
   actually inspects **98%** of the time. Roughly 40 percentage points of Level 0
   inspection is unexplained by the preferences behind its other decisions. This fits a
   prompt or default effect, the same pattern the calibration analysis showed:
   inspection at Level 0 is largely disconnected from the model's (overconfident) belief.

3. **The level1+ fit is stable; the all-levels fit isn't.**
   - **Level1+:** essentially the same on all 169 questions and on the 135-question
     train split, about (4–4.5, 1.3–1.4, 5). Its cost survives the question bootstrap,
     with [1.0, 1.8] in both question sets.
   - **All levels:** the MAP gain moves from **11** (train split) to **5.5** (all
     questions), after adding just 34 questions. The question bootstrap puts the MAP
     gain anywhere in **[3, 19]**, far wider than the credible interval [4, 10.5].
     The credible intervals therefore understate how much the main result depends on
     which questions are included.

4. **Answer utility is robust.** It is about 5 with an interval near [4, 6.5] in every
   fit that uses later decisions. Gain is the weakly identified weight. Its credible
   and bootstrap intervals are wide in every fit, consistent with the gain/utility
   trade-off seen in the recovery runs.

5. **How this squares with the recovery results.** Recovery coverage was close to 90%
   because the synthetic data came from a single, correctly specified reward. The real
   data does not: Level 0 and later decisions behave as if they came from different
   rewards. Recovery shows the method works when the model is right. This analysis
   shows where the model is wrong for this VLM.

## Recommendation for the write-up

- Report the **level1+ fit as the main reward estimate**: cost ≈ 1.3–1.4 [1.0, 1.8],
  utility ≈ 5 [4.5, 6.5], gain ≈ 4–5 with a wide interval. Report the all-levels fit as
  the naive fit and explain why it is unstable.
- Report the Level 0 gap (56% predicted vs 98% observed) as a behavioural finding:
  inspection at Level 0 isn't explained by the preferences that explain the model's
  other decisions.
- Report bootstrap intervals by question alongside the credible intervals.
- The prompt-sensitivity runs can test the interpretation directly. If the "answer
  first" variant brings Level 0 inspection close to 56%, that supports the prompt
  explanation.

**Follow-up (27 Dec):** the prompt-sensitivity runs and the level-counter ablation
([`level_counter_results.md`](level_counter_results.md)) show that much of the Level 0
gap comes from the "Current evidence level: 0 of 2" line. Without it, Level 0
inspection falls from 98% to 79%.
