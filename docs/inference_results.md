# Reward Inference Results

This document records the first reward-weight inference run on the 169 valid
V*Bench sequential trajectories. The inferred weights describe behavior under
the chosen state, reward, transition, and policy model. They are not estimates
of an internal reward function inside Qwen.

## Inputs and split

- Forced-answer predictions: 169 questions at each of Levels 0, 1, and 2
- Greedy sequential demonstrations: 169 trajectories and 376 visited states
- Question-level split: 135 train and 34 test questions
- Split seed: 42, stratified by question category
- Inverse temperature: fixed at `1.0`
- Prior: uniform over the finite candidate grid
- Grid size: 2,079 reward-weight triples

The test set contains 23 direct-attribute and 11 relative-position questions.
No rollouts from a question occur in both train and test.

## Recovery on real feature geometry

Recovery was tested on the actual 169 V*Bench belief sequences. The states,
answer probabilities, normalized entropies, information gains, category mix,
and two-versus-four-choice structure therefore come from the real
forced-evidence output rather than the four hand-built synthetic episodes.

The coverage study uses the exact 2,079-point `fit_birl` grid, a uniform grid
prior, `beta = 1`, and one sampled trajectory per question. For each of three
generating settings, it repeats sampling and inference over seeds 0–49. The
first setting is the fitted hard-likelihood MAP; the other two are deliberately
off-grid stress tests.

### Bias across 50 seeds

Bias is the mean estimate minus the generating value. The posterior-mean bias
was:

| Generating `(gain, cost, utility)` | On grid | Gain bias | Cost bias | Utility bias |
|---|---:|---:|---:|---:|
| `(12, 0.5, 5)` | yes | +0.860 | -0.019 | +0.641 |
| `(8.5, 0.25, 4.5)` | no | +1.161 | -0.025 | +0.254 |
| `(4.5, 1.25, 7.5)` | no | +0.033 | -0.043 | +0.363 |

For comparison, the MAP-estimator biases were `(0.58, -0.03, 0.56)`,
`(0.44, -0.08, 0.10)`, and `(-0.38, -0.08, 0.80)`, respectively. At the fitted
on-grid setting, the exact triple was the MAP in 14% of runs; exact recovery is
a stricter criterion than interval coverage and is not defined for off-grid
truths.

### 90% interval coverage and width

Each marginal cell reports `coverage / mean interval width`. Joint coverage is
the fraction of runs in which all three marginal intervals contain the true
values simultaneously.

| Generating weights | Gain | Cost | Utility | Joint coverage |
|---|---:|---:|---:|---:|
| `(12, 0.5, 5)` | 94% / 8.26 | 100% / 0.25 | 90% / 2.58 | 86% |
| `(8.5, 0.25, 4.5)` | 78% / 7.06 | 66% / 0.34 | 86% / 1.62 | 54% |
| `(4.5, 1.25, 7.5)` | 94% / 3.66 | 70% / 0.42 | 98% / 3.84 | 66% |

With 50 replicates, a coverage rate near 90% has a Monte Carlo standard error
of about 4.2 percentage points. The fitted MAP setting reaches nominal or
better marginal coverage for all three weights, so the reported real-data
intervals are defensible under the fitted grid model. The off-grid tests expose
an important qualification: the cost grid is spaced by 0.5, and its narrow
discrete intervals under-cover true costs between grid points. Continuous
precision claims therefore require a finer grid (especially for inspection
cost), even though the fitted on-grid result is recoverable.

### Refined-grid sensitivity

The hard-action posterior was therefore refit locally with gain from `6` to
`18` in steps of `0.5` and inspection cost from `-0.5` to `1.5` in steps of
`0.1`. The full utility axis `0` to `10` was retained. This produces 5,775
candidates and does not truncate any of the resulting 90% intervals.

| Quantity | Coarse grid | Refined grid |
|---|---:|---:|
| MAP | `(12, 0.5, 5)` | `(11, 0.4, 5)` |
| Posterior mean | `(12.05, 0.45, 5.08)` | `(11.43, 0.357, 5.05)` |
| 90% gain interval | `[8, 17]` | `[7.5, 16]` |
| 90% cost interval | `[0, 0.5]` | `[0.1, 0.6]` |
| 90% utility interval | `[4, 6]` | `[4, 6]` |
| Held-out mean action log score | -0.583 | -0.567 |

The cost interval remains about `0.5` units wide but now spans six values
instead of only two. Its width is therefore supported by the likelihood rather
than imposed by the coarse spacing.

The 50-seed recovery sweep was then repeated on this refined grid. Each
marginal entry below is `coverage / mean width`.

| Generating weights | Gain | Cost | Utility | Joint coverage |
|---|---:|---:|---:|---:|
| `(11, 0.4, 5)` | 98% / 7.62 | 100% / 0.498 | 86% / 2.50 | 84% |
| `(11.25, 0.35, 4.5)` | 98% / 7.62 | 88% / 0.494 | 70% / 1.58 | 60% |
| `(8.25, 0.75, 6.5)` | 94% / 5.80 | 94% / 0.530 | 96% / 3.64 | 86% |

Inspection-cost coverage is now close to nominal even for off-grid costs,
which resolves the original discretization concern. The 70% utility coverage
at the first off-grid setting exposes the analogous remaining limitation:
utility is still evaluated only at integer values, so a continuous utility
claim would require a finer utility axis as well.

## Model

For answer probabilities `p` over `K` choices, normalized entropy is

```text
H_bar(p) = -sum_k p_k log(p_k) / log(K).
```

The reward features are

```text
INSPECT: (H_bar(current) - H_bar(next), -1, 0)
ANSWER_k: (0, 0, p_k).
```

The linear reward is

```text
R_theta(s, a) = theta_gain f_gain
              + theta_cost f_cost
              + theta_utility f_utility.
```

Because `f_cost = -1` on inspection, a positive `theta_cost` penalizes
inspection. Answer utility uses the model's forced-answer belief rather than
the reference answer.

The planner uses a finite-horizon hard Bellman backup:

```text
Q(s_l, ANSWER_k) = R(s_l, ANSWER_k)
Q(s_l, INSPECT) = R(s_l, INSPECT) + max_a Q(s_(l+1), a).
```

Action probabilities are Boltzmann-rational:

```text
pi_theta(a | s) = exp(beta Q_theta(s, a))
                  / sum_b exp(beta Q_theta(s, b)).
```

Reward scale and inverse temperature are not separately identifiable, so
`beta` is fixed at one.

## Observation objectives

The hard BIRL objective uses the greedily selected action at each visited
state:

```text
log p(D | theta) = sum_(i,t) log pi_theta(a_it | s_it).
```

The soft logged-policy objective uses every action probability saved from the
VLM:

```text
L_soft(theta) = sum_(i,t) sum_a
                pi_VLM(a | s_it) log pi_theta(a | s_it).
```

The second expression is a negative cross-entropy score. Exponentiating it on
the grid produces a generalized posterior, not a conventional sampling
likelihood. It is reported as a sensitivity analysis alongside hard BIRL.

Both use

```text
p(theta | D) proportional to exp(L(theta)) p(theta).
```

## First held-out result

| Objective | MAP `(gain, cost, utility)` | Posterior mean | 90% interval: gain | cost | utility |
|---|---|---|---:|---:|---:|
| Hard selected action | `(12, 0.5, 5)` | `(12.05, 0.45, 5.08)` | `[8, 17]` | `[0, 0.5]` | `[4, 6]` |
| Soft logged policy | `(8, 0.5, 5)` | `(7.61, 0.30, 4.83)` | `[5, 11]` | `[0, 0.5]` | `[4, 6]` |

Neither MAP estimate lies on a grid boundary.

### Mean log score per visited state

| Weights | Train hard | Test hard | Train soft | Test soft |
|---|---:|---:|---:|---:|
| Zero-reward uniform baseline | -1.364 | -1.380 | -1.364 | -1.380 |
| Hard-posterior MAP | -0.450 | -0.583 | -0.498 | -0.619 |
| Soft-posterior MAP | -0.455 | -0.552 | -0.490 | -0.579 |

The held-out scores show that the reward model predicts unseen stopping and
answer decisions better than the uniform-policy baseline. They do not by
themselves establish that the individual reward weights have a causal or
mechanistic interpretation.

## Artifacts

The default command is

```bash
PYTHONPATH=src uv run python scripts/fit_birl.py
```

Real-feature recovery is reproduced with

```bash
PYTHONPATH=src uv run python scripts/run_real_feature_recovery.py
```

The 50-seed coverage study is reproduced with

```bash
PYTHONPATH=src uv run python scripts/run_real_feature_recovery_sweep.py
```

It writes

```text
outputs/inference/real/both_beta_1_seed_42_test_0p2/
├── summary.json
├── posterior_hard.jsonl
└── posterior_soft.jsonl
```

The recovery runner writes a separate `summary.json` and `posterior.jsonl`
under `outputs/inference/recovery_real_features/`.

The sweep writes its aggregate `summary.json` and 150 per-seed records to
`outputs/inference/recovery_real_features_sweep/scenarios_3_seeds_50_beta_1_rollouts_1/`.

The refined fit and coverage artifacts are in
`outputs/inference/real/hard_refined_gain_0p5_cost_0p1/` and
`outputs/inference/recovery_real_features_sweep/refined_gain_0p5_cost_0p1_scenarios_3_seeds_50/`.

`summary.json` contains data and split diagnostics, the grid, zero-reward
baseline scores, MAP and posterior-mean weights, 90% credible intervals,
held-out scores, top posterior points, and boundary warnings. The JSONL files
contain every grid point in descending posterior order.

## Interpretation limits and next analyses

- The action prompt strongly favors an initial inspection, so inferred
  preferences include prompt effects.
- The evidence sequence uses oracle target crops and measures when to stop,
  not where to look.
- The soft objective treats each logged distribution as one state-level
  pseudo-observation; its posterior scale should not be compared directly with
  the hard posterior probability scale.
- The posterior is conditional on the fixed feature set, hard Bellman model,
  inverse temperature, grid, and uniform grid prior.
- Calibration, prompt sensitivity, question-level bootstrap intervals, and
  subgroup fits should precede stronger behavioral claims.
