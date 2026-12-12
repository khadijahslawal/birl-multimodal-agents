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

It writes

```text
outputs/inference/real/both_beta_1_seed_42_test_0p2/
├── summary.json
├── posterior_hard.jsonl
└── posterior_soft.jsonl
```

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
