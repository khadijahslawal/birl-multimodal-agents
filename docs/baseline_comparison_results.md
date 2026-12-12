# BIRL vs. simpler models of the stopping decisions

Until now, BIRL's held-out score (−0.58 per decision) had only been compared with a
uniform policy (−1.38). This compares it with simpler models that a reader would
reasonably expect to do as well.

```bash
PYTHONPATH=src:. uv run python scripts/compare_baselines.py
```

Outputs: `outputs/inference/baselines_comparison/summary.json` and `report.md`.
Code: `scripts/compare_baselines.py`; tests: `tests/test_compare_baselines.py`.
Data: the original greedy run (169 questions, 376 decisions) with forced-evidence
features.

## Models

| Model | What it assumes | Free parameters |
|---|---|---|
| `base_rate` | P(inspect) is a constant per level | 2 |
| `threshold` | P(inspect) = σ(a + b · entropy), per level | 4 |
| `logistic` | P(inspect) = σ(w · [1, entropy, top prob, margin, spatial]), per level, ridge 1.0 | 10 |
| `birl_all` | BIRL MAP, fitted on all decisions | 3 |
| `birl_levels12` | BIRL MAP, fitted on Level 1–2 decisions (the main estimate) | 3 |
| `*_pp` | same fits, posterior predictive instead of MAP | 3 |
| `birl_levels12_by_category` | Level 1–2 BIRL fitted separately for attribute and spatial questions | 6 |

The three non-BIRL models choose among answers with the forced-answer belief
raised to a fitted power (q_k ∝ p_k^τ; τ ≈ 0.5 in every fold). BIRL uses its own
Boltzmann policy for answers. The BIRL grid is gain 0–20, cost −1 to 3, utility
0–12.

**Scores** are the mean held-out log probability per decision (higher is better):
- **Full, all levels:** every decision, all actions.
- **Full, Levels 1–2.**
- **Stop at L0 / Stop at L1:** only inspect vs answer, with the answers merged.
  This isolates the stopping decision.
- **Answer choice:** which answer, given that Qwen answered.

**Evaluation:** 5-fold cross-validation stratified by category, so every question is
tested once (main result). The 135/34 `fit_birl` split is also reported in
`report.md`. Brackets give 90% intervals of the difference from `birl_levels12`,
from a paired bootstrap by question. A positive difference means the model beats
`birl_levels12`.

## Results (5-fold cross-validation)

| Model | Params | Full, all levels | Full, L1–2 | Stop at L0 | **Stop at L1** | Answer choice |
|---|---|---:|---:|---:|---:|---:|
| base_rate | 2 | −0.321 | −0.507 | **−0.092** | −0.570 [−0.107, +0.025] | −0.061 |
| threshold | 4 | −0.281 | −0.438 | −0.089 | −0.485 [−0.011, +0.108] | −0.061 |
| logistic | 10 | **−0.267** | **−0.415** | −0.086 | **−0.456** [+0.010, +0.147] | −0.061 |
| birl_all | 3 | −0.489 | −0.643 | −0.299 | −0.704 [−0.242, −0.112] | −0.096 |
| birl_levels12 | 3 | −0.625 | −0.499 | −0.778 | −0.527 | −0.094 |
| birl_levels12_pp | 3 | −0.617 | −0.499 | −0.761 | −0.525 [−0.002, +0.006] | −0.095 |
| birl_levels12_by_category | 6 | −0.667 | −0.458 | −0.922 | −0.502 [−0.026, +0.080] | −0.068 |

Decisions scored: 376 in total; 207 at Levels 1–2; 169 Level 0 and 166 Level 1
stopping decisions; 169 answer choices.

## Findings

1. **At Level 1, where the stopping decision is informative, BIRL is about as
   good as a simple threshold rule, but not as good as logistic regression.**
   - BIRL (3 weights): −0.527.
   - It edges out the base rate (−0.570), but that difference isn't reliable
     (interval [−0.107, +0.025] includes zero).
   - It isn't reliably different from the entropy threshold (−0.485).
   - Logistic regression is reliably better (−0.456; difference +0.071, interval
     [+0.010, +0.147]).
2. **Most of logistic regression's edge comes from the category.** Fitting BIRL
   separately for attribute and spatial questions narrows the gap to about 0.05
   (−0.502). The per-category weights differ a lot. On the train split, attribute
   questions give (gain 0, cost 1.8, utility 10) and spatial questions give
   (3.5, 0.5, 3.0): spatial questions behave as if inspecting is cheaper and
   answering less rewarding. This matches the `answer_first` result.
3. **At Level 0 every BIRL fit is far worse than a constant.** The base rate scores
   −0.09; BIRL scores −0.30 (all levels) to −0.92 (by category). A reward that also
   explains later decisions can't produce "almost always inspect first". This is the
   same Level 0 gap as before, now measured against a baseline. It also dominates
   the all-levels scores, where every simple model wins by a wide margin.
4. **Answer choice is a minor difference.** The tempered belief (τ ≈ 0.5) slightly
   beats BIRL's utility-weighted Boltzmann answers (−0.061 vs −0.094). Most of the
   Levels 1–2 gap comes from the stopping decision, not answer selection.
5. **MAP vs posterior predictive makes no practical difference**
   (differences of 0.01 or less).
6. **The fixed 34-question split agrees in direction** (Stop at L1: base rate
   −0.554, threshold −0.501, logistic −0.432, BIRL −0.549, BIRL by category −0.454),
   but with only 33 Level 1 decisions it is too small for firm conclusions.

## What this means for the write-up

- BIRL's value here is **interpretability and tracking interventions**, not
  predictive accuracy. With 3 interpretable weights, it predicts the informative
  stopping decision about as well as a one-feature threshold rule. It responded in
  the right direction to the confidence instruction (`prompt_sensitivity_results.md`).
- An unconstrained logistic regression predicts better, mostly because it can treat
  categories differently. We would report the category-specific BIRL fit as the natural
  extension and note the different weights.
- The Level 0 behaviour is better described by a constant default than by any
  reward-maximising policy in this model family. We would present it as a limitation of the
  reward model, and as a finding about the VLM.

## Caveats

- 169 questions; spatial results rest on 54 questions and 54 Level 1
  decisions.
- The baselines use the same forced-answer features as BIRL, so the comparison is
  about model structure, not information.
- The logistic ridge penalty (1.0) was not tuned. A tuned model could only widen
  its lead.
