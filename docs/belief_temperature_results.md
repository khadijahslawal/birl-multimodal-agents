# BIRL with an inferred belief temperature

**Question.** Earlier fits used the forced-answer belief directly as the agent's
belief. That belief is badly overconfident at Level 0, and no reward fitted to the later
decisions explained how often the model inspects first. Here BIRL also infers how
confident the agent *acts*.

```bash
PYTHONPATH=src:. uv run python scripts/fit_belief_temperature.py --recovery   # identifiability
PYTHONPATH=src:. uv run python scripts/fit_belief_temperature.py              # real conditions
```

Each command takes a few minutes on a laptop CPU. Outputs:
`outputs/inference/belief_temperature/{recovery,real}/` (`summary.json`, `report.md`).
Code: `src/birl_multimodal_agents/irl/belief_temperature.py`,
`scripts/fit_belief_temperature.py`; tests: `tests/irl/test_belief_temperature.py`.

## Model

The forced-answer belief at each level is tempered before it enters the reward:

$$\tilde p_\ell(k) \propto p_\ell(k)^{1/T_\ell},\qquad T_\ell = T_0 \text{ at Level 0},\quad T_\ell = T_{12} \text{ at Levels 1–2}$$

The tempered belief feeds both answer utility ($\theta_{\text{util}}\,\tilde p_\ell(k)$) and
information gain (through the normalized entropy of $\tilde p$). The planner, Boltzmann
policy and hard likelihood are unchanged.

- $T = 1$ is the original model (raw beliefs).
- $T > 1$: the agent acts less confident than its forced answer says.
- $T < 1$: it acts more confident.

**Grid:** gain 0–20 (step 1), cost −1 to 5 (step 0.1), utility 0–12 (step 0.5);
T0 ∈ {0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 14, 20, 30}; T12 ∈ {0.5, 1, 2}. That is 32,025
weight vectors × 36 temperature pairs, with a uniform prior over the grid (log-uniform in
T).

**Reference point:** the *accuracy-calibrated* Level 0 temperature, the single T that
makes forced-answer confidence match accuracy, is **10.1 at 448 px** and **5.3 at 896 px**.

## 1. Recovery: T0 can be identified

Simulated agents with weights (5, 1.0, 5), T12 = 1 and a known T0, using the real
169 belief sequences, one episode per question, 20 seeds each:

| True T0 | Median MAP T0 | MAP within one grid step | 90% interval covers truth | Median 90% interval | Weight coverage (gain / cost / utility) |
|---:|---:|---:|---:|---|---|
| 1 | 1 | 85% | 95% | [1, 1] | 85% / 85% / 90% |
| 3 | 3 | 95% | 100% | [2, 3] | 95% / 90% / 90% |
| 10 | 14 | 60% | 95% | [8, 30] | 90% / 95% / 100% |

T0 is well identified in the range the real fits land in (3–6). At high temperatures
the beliefs are already nearly flat, so T0 = 10 can't be told apart from 14–30. Its
intervals are wide but still cover the truth. Weight coverage stays at 85–100%.

## 2. Real conditions: the Level 0 gap closes

| Condition | MAP T0 [90%] | MAP T12 | MAP (gain, cost, utility) | Log-lik gain vs T = 1 | Predicted L0 inspect: fitted T / T = 1 | Observed |
|---|---|---:|---|---:|---|---:|
| Original run, 448 px | 6 [4, 8] | 1 | (6, 1.3, 5) | +66.9 | **98%** / 83% | 98% |
| Default prompt, 448 px | 6 [4, 8] | 1 | (6, 1.3, 4.5) | +66.4 | **98%** / 78% | 98% |
| Inspect only if unsure, 448 px | 4 [4, 6] | 0.5 | (8, 2.0, 4.5) | +88.6 | **94%** / 71% | 96% |
| No counter, 448 px | 3 [3, 4] | 0.5 | (4, 2.3, 5.5) | +45.1 | **79%** / 64% | 79% |
| No counter, unnumbered, 448 px | 4 [3, 4] | 0.5 | (3, 2.5, 5) | +41.2 | **75%** / 59% | 73% |
| No counter, 896 px | 3 [3, 4] | 0.5 | (4, 2.3, 5.5) | +45.8 | **64%** / 53% | 64% |
| No counter, unnumbered, 896 px | 4 [3, 4] | 1 | (2, 2.2, 5.5) | +39.0 | **58%** / 48% | 56% |

![Predicted vs observed first inspection, and the fitted Level 0 temperature](figures/belief_temperature.png)

- **The fitted T0 is above 1 in every condition**, with 90% intervals that exclude 1. The
  log-likelihood gain over raw beliefs is 39–89 units for two extra parameters.
- **With T0 fitted, BIRL reproduces the observed first-inspection rate in every
  condition**, to within 2 points. With raw beliefs it under-predicts by 8–25 points.
- **The agent acts between its raw belief and a calibrated one.** At 448 px, T0 is 3–6
  against an accuracy-calibrated 10.1. At 896 px, it is 3–4 against 5.3. The agent
  discounts its overconfident first-view belief, but not as much as accuracy would
  justify.
- **Level cues raise the effective temperature.** With the counter, T0 = 6 [4, 8]; without
  it, T0 = 3 [3, 4]. In this model, part of the cue's effect is to make the agent act less
  sure of its first view. Removing the counter also raises the inferred inspection cost
  (1.3 → 2.3), consistent with the earlier finding that the counter makes inspecting look
  cheap.
- **Resolution changes neither.** At 896 px, T0 (3–4) and cost (2.2–2.3) are the same as at
  448 px. The resolution effect comes through the beliefs themselves: the forced answers
  are better, so answering early is genuinely more attractive.
- **T12 is 0.5–1.** At Levels 1–2, where the beliefs are already close to calibrated, the
  agent acts as confident as its belief or slightly more.

## 3. Consistency: one reward now explains all decisions

| Condition | All decisions, T fitted | Levels 1–2 only, T = 1 |
|---|---|---|
| Original run | (6, 1.3, 5) | (4, 1.3, 5) |
| Default prompt | (6, 1.3, 4.5) | (4, 1.3, 4.5) |
| Inspect only if unsure | (8, 2.0, 4.5) | (3, 2.2, 4.5) |
| No counter, 448 px | (4, 2.3, 5.5) | (6, 2.9, 5) |
| No counter, unnumbered, 448 px | (3, 2.5, 5) | (4, 2.5, 4.5) |
| No counter, 896 px | (4, 2.3, 5.5) | (5, 2.6, 5) |
| No counter, unnumbered, 896 px | (2, 2.2, 5.5) | (3, 2.2, 5) |

With raw beliefs, the all-decision fit put inspection cost near 0 (for example −0.2 for
the original run), against 1.3 from Levels 1–2, and was unstable across question
resamples. With T0 fitted, the **inspection cost from all decisions matches the Levels 1–2
cost** in every condition (within 0–0.6), and utility agrees within 0.5. The original run's
90% intervals are now cost [1.0, 1.6] and utility [4.5, 7.5]. Gain remains the
least-determined weight, as before.

## 4. Held-out prediction (5-fold cross-validation)

Mean held-out log probability per decision; higher is better. Temperatures and weights
are refitted in each fold.

| Condition | Decision | Base rate | Logistic | BIRL, T = 1 | **BIRL, T fitted** |
|---|---|---:|---:|---:|---:|
| Default prompt | Stop at L0 | −0.092 | −0.086 | −0.297 | **−0.086** |
|  | Stop at L1 | −0.572 | −0.457 | −0.697 | −0.550 |
|  | All decisions | −0.327 | −0.274 | −0.496 | −0.342 |
| No counter, 448 px | Stop at L0 | −0.518 | −0.444 | −0.538 | **−0.370** |
|  | Stop at L1 | −0.342 | −0.185 | −0.389 | −0.261 |
|  | All decisions | −0.463 | −0.357 | −0.499 | −0.361 |
| No counter, 896 px | Stop at L0 | −0.658 | −0.551 | −0.593 | **−0.390** |
|  | Stop at L1 | −0.373 | −0.218 | −0.430 | −0.314 |
|  | All decisions | −0.583 | −0.462 | −0.574 | **−0.418** |
| No counter, unnumbered, 896 px | Stop at L0 | −0.697 | −0.617 | −0.641 | **−0.508** |
|  | All decisions | −0.649 | −0.538 | −0.668 | −0.542 |

The full table for all seven conditions is in `outputs/inference/belief_temperature/real/report.md`.

- **At Level 0, the fitted-temperature BIRL is now the best or tied-best model.**
  - With the counter, it ties the logistic regression and the base rate (−0.086). Raw
    beliefs scored −0.297.
  - Without the counter, where Level 0 decisions actually vary, it **beats logistic
    regression clearly**: −0.370 vs −0.444 at 448 px, −0.390 vs −0.551 at 896 px. A
    3-weight reward with two temperatures predicts the first stopping decision better
    than a 10-parameter regression on the same features.
- **Across all decisions**, it matches logistic regression in the no-counter conditions
  (−0.361 vs −0.357; −0.542 vs −0.538) and beats it at 896 px (−0.418 vs −0.462).
- **At Level 1, logistic regression still wins** (for example −0.185 vs −0.261). As
  before, most of that comes from treating attribute and spatial questions differently.

## What this changes

1. **The Level 0 "default" was mostly a belief-confidence mismatch.** The model doesn't
   act on its raw first-view belief. It acts as if that belief were substantially
   flatter (T0 ≈ 3–6), though still more confident than accuracy justifies. With that
   one adjustment, a single reward explains the first and the later stopping decisions
   together.
2. **Framing and image quality act through different channels.** The level counter
   changes how the agent behaves: it acts less sure of its first view (T0 6 vs 3) and
   treats inspecting as cheaper (cost 1.3 vs 2.3). A sharper first view changes neither
   T0 nor the weights; it works through better beliefs. Answer utility stays near 5 in
   every condition.
3. **BIRL with a belief temperature is the strongest model of the first decision**, and
   competitive overall. The remaining gap is the attribute/spatial difference at
   Level 1.

## Caveats

- **Interpretation of T.** T is a behavioural parameter: it describes how confident the
  agent acts, not a measured internal belief. It can also absorb other things that make
  answering early less attractive, such as a general caution at the first step.
- **Identifiability.** Recovery is good for T0 ≤ 4–6 and weaker for high T0. The real
  fits land in the well-identified range. The coarse gain grid (step 1) and the
  log-spaced T grid limit precision.
- **One run per condition, 169 questions.** The cross-validation folds are stratified by
  category, with temperatures refitted in each fold.
