# Calibration of forced-answer probabilities

Calibration of Qwen3-VL-4B's forced-answer distribution at each evidence level,
measured separately from the reward model, as the README's section 5 plans.

```bash
PYTHONPATH=src uv run python scripts/compute_calibration.py
```

Inputs: `outputs/baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all/predictions.jsonl`
(169 questions × 3 levels). Outputs: `outputs/calibration/<same path>/summary.json` and
`reliability.jsonl`. Code: `src/birl_multimodal_agents/analysis/calibration.py`;
tests: `tests/test_calibration.py`.

## Definitions

For question $i$: $p_i$ is the softmax over the answer-letter tokens,
$\hat y_i=\arg\max_k p_{ik}$, confidence $c_i=\max_k p_{ik}$, $y_i$ is the true answer.

- **Brier (multiclass)** $=\frac1N\sum_i\sum_k (p_{ik}-\mathbb 1[k=y_i])^2$, range 0–2.
  Attribute questions have $K=4$ and spatial questions $K=2$, so compare categories with care.
- **NLL** $=-\frac1N\sum_i \log\max(p_{iy_i},10^{-12})$
- **ECE** $=\sum_b \frac{|S_b|}{N}\,|\text{acc}(S_b)-\text{conf}(S_b)|$ (top-label), with 10 equal-width bins
  on $[0,1]$ and 10 equal-mass bins.
- 90% intervals come from 1,000 bootstrap resamples of questions (seed 42).

## Results by level

| Level | Accuracy | Mean confidence | Brier | NLL | ECE (equal width) | ECE (equal mass) | Errors | Errors with confidence ≥ 0.99 |
|---|---|---|---|---|---|---|---:|---:|
| 0 | 0.467 [0.408, 0.533] | 0.840 [0.817, 0.863] | 0.856 [0.749, 0.962] | 2.728 [2.254, 3.261] | 0.373 [0.318, 0.446] | 0.373 [0.312, 0.441] | 90 | 18 |
| 1 | 0.947 [0.917, 0.971] | 0.983 [0.974, 0.991] | 0.075 [0.037, 0.122] | 0.157 [0.065, 0.276] | 0.038 [0.018, 0.066] | 0.037 [0.015, 0.063] | 9 | 1 |
| 2 | 0.976 [0.959, 0.994] | 0.990 [0.984, 0.996] | 0.044 [0.014, 0.080] | 0.076 [0.025, 0.141] | 0.023 [0.009, 0.044] | 0.014 [0.001, 0.035] | 4 | 0 |

## By level and category

| Level | Category | N | Accuracy | Mean confidence | ECE (equal width) | Errors | Mean confidence when wrong |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | attribute | 115 | 0.409 | 0.849 | 0.440 | 68 | 0.824 |
| 0 | spatial | 54 | 0.593 | 0.823 | 0.230 | 22 | 0.797 |
| 1 | attribute | 115 | 1.000 | 1.000 | 0.000 | 0 | — |
| 1 | spatial | 54 | 0.833 | 0.948 | 0.119 | 9 | 0.811 |
| 2 | attribute | 115 | 0.991 | 0.995 | 0.012 | 1 | 0.927 |
| 2 | spatial | 54 | 0.944 | 0.981 | 0.047 | 3 | 0.901 |

## What this shows

- **Level 0 is badly overconfident.** Mean confidence is 0.84 against 47% accuracy.
  87 of 169 predictions have confidence above 0.9, and only 52% of those are correct.
  18 wrong answers had confidence of at least 0.99.
- **Levels 1 and 2 are close to calibrated.** ECE is under 0.04 at both. The remaining
  miscalibration is in spatial questions at Level 1 (confidence 0.95 against 83% accuracy).
- **Link to the stopping behaviour.** The greedy policy inspects at Level 0 in 166 of 169
  episodes, even when the forced-answer belief is above 0.99. So the policy does not commit
  prematurely on its overconfident Level 0 belief. Its inspect decision there is largely
  disconnected from that belief, which is consistent with the action prompt favouring
  inspection.
- **Consequence for the reward model.** Answer utility uses this belief $p_\ell(k)$. At
  Level 0 the belief overstates the value of answering, so the fit must give inspection
  extra value to explain near-universal inspection. That may inflate $\theta_{\text{gain}}$.
  
  Note: This should be kept in mind when interpret the fitted weights, and consider a sensitivity fit
  that excludes Level 0 decisions.

**Follow-up:** `docs/level_sensitivity_results.md` runs that sensitivity fit. Without the
Level 0 decisions, the fitted inspection cost becomes clearly positive, about 1.3
[1.0, 1.8]. Those weights predict Level 0 inspection of 56%, against 98% observed.
