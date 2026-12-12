# Sequential Greedy Policy Results

This document records the first complete sequential `INSPECT` versus `ANSWER`
evaluation on the filtered V*Bench pilot. It is a descriptive baseline for the
later reward-recovery and BIRL stages, not an inferred reward model.

## Experiment configuration

- Dataset: V*Bench, filtered from 191 to 169 valid examples
- Model: `Qwen/Qwen3-VL-4B-Instruct`
- Model revision: `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- Evidence configuration: `configs/evidence/vstar_v1.yaml`
- Exclusion manifest: `configs/data/vstar_missing_reference_bbox.json`
- Policy: greedy selection over the legal single-token action codes
  `I/A/B/C/D`
- Evidence transitions: Level 0 to Level 1 to Level 2
- Level 2 constraint: `I` is unavailable, so the policy must answer
- Rollouts: one deterministic greedy trajectory per example

At every visited evidence level, the model was evaluated twice with different
prompts. The forced-answer prompt produced the answer-choice distribution and
uncertainty features. The sequential action prompt produced scores and
probabilities over the currently legal actions. The action with maximum
probability was selected.

## Result artifacts

The complete local result is stored under:

```text
outputs/trajectories/
└── qwen3_vl/
    └── vstar-evidence-v1/
        └── vstar_missing_reference_bbox/
            └── greedy/
                └── all/
                    ├── rollouts.jsonl
                    └── summary.json
```

This control run predates the prompt-variant directory level. New collections
write to `greedy/<variant>/all/`, leaving this original artifact untouched.

`rollouts.jsonl` contains 169 unique sample IDs. Each record contains the
visited states, evidence levels, legal actions, forced-answer uncertainty,
action scores and probabilities, selected actions, and terminal correctness.

## Aggregate result

| Metric | Result |
|---|---:|
| Examples | 169 |
| Correct | 161 |
| Accuracy | 95.27% |
| Mean inspections | 1.225 |

The sequential policy made four more errors than forced Level 2, while using
fewer than two inspections on average.

## Stopping-depth distribution

| Terminal evidence level | Inspections | Episodes | Share | Correct | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3 | 1.78% | 2 | 66.67% |
| 1 | 1 | 125 | 73.96% | 123 | 98.40% |
| 2 | 2 | 41 | 24.26% | 36 | 87.80% |

The model selected `I` at the initial state in 166 of 169 episodes. The three
immediate answers were one `B` action and two `C` actions. Of the 166 episodes
that reached Level 1, 41 selected `I` again and continued to Level 2.

The lower accuracy among Level-2 stops must not be interpreted as evidence that
Level 2 harms performance. Reaching Level 2 is policy-selected: the harder or
more ambiguous examples are more likely to remain in that cohort.

## Results by category

| Category | Episodes | Correct | Accuracy | Mean inspections |
|---|---:|---:|---:|---:|
| Direct attributes | 115 | 114 | 99.13% | 1.096 |
| Relative position | 54 | 47 | 87.04% | 1.500 |

The relative-position subset was both less accurate and more inspection-heavy.
It contributed seven of the eight terminal errors.

### Category by stopping depth

| Category | Terminal level | Episodes | Correct | Accuracy |
|---|---:|---:|---:|---:|
| Direct attributes | 0 | 3 | 2 | 66.67% |
| Direct attributes | 1 | 98 | 98 | 100.00% |
| Direct attributes | 2 | 14 | 14 | 100.00% |
| Relative position | 1 | 27 | 25 | 92.59% |
| Relative position | 2 | 27 | 22 | 81.48% |

No relative-position example terminated at Level 0. Exactly half of the
relative-position examples reached Level 2.

## Comparison with forced evidence

| Evaluation policy | Correct | Accuracy | Inspections per episode |
|---|---:|---:|---:|
| Forced Level 0 | 79/169 | 46.75% | 0 |
| Forced Level 1 | 160/169 | 94.67% | 1 |
| Sequential greedy | 161/169 | 95.27% | 1.225 mean |
| Forced Level 2 | 165/169 | 97.63% | 2 |

The sequential policy slightly exceeded forced Level-1 accuracy while using
additional evidence on about one quarter of the dataset. It did not match the
accuracy of always inspecting to Level 2. This is the initial empirical
accuracy-cost tradeoff; it is not yet a reward estimate.

## Terminal errors

The eight incorrect trajectories were:

```text
direct_attributes/sa_10720
relative_position/sa_7826
relative_position/sa_5156
relative_position/sa_69634
relative_position/sa_3796
relative_position/sa_65804
relative_position/sa_64257
relative_position/sa_33280
```

## Preliminary interpretation

1. **The policy strongly favors at least one inspection.** Only 3 of 169
   episodes answered immediately, even though the separate forced-answer pass
   can report high answer confidence at Level 0. This may reflect a genuine
   action preference, prompt-induced inspection bias, or both.
2. **One inspection captures most of the available performance gain.** The
   forced Level-1 baseline already reached 94.67%, and the sequential policy
   stopped at Level 1 for nearly three quarters of the dataset.
3. **Relative-position questions remain the primary failure mode.** They
   required more evidence and accounted for seven of eight errors.
4. **Stopping-depth accuracy is affected by selection.** Comparisons between
   Level-1 and Level-2 stopping cohorts do not isolate the causal effect of an
   additional inspection.

## Validity checks

- The rollout file contains 169 records and 169 unique sample IDs.
- Every trajectory begins at Level 0 and terminates with an answer.
- Evidence levels advance by exactly one after `I`.
- No Level-2 state exposes `I` as an available action.
- Action probabilities are normalized over the legal action codes only.
- Answer probabilities are normalized over the answer choices only.

## Limitations and next analyses

- The greedy policy produces one deterministic trajectory per question and
  does not measure within-question action variability.
- Answer uncertainty and action preference come from separate prompts and
  should not be interpreted as a single joint probability distribution.
- The target crops use annotation-derived oracle localization, so the task
  measures when to stop rather than where to search.
- The observed action distribution may be sensitive to prompt wording,
  especially the strong initial preference for `I`.
- Calibration, confidence-threshold baselines, error-level trajectory review,
  and prompt-sensitivity checks should precede behavioral claims.
- Synthetic reward-recovery experiments should precede fitting or interpreting
  the BIRL posterior on these trajectories.

## Reproduction command

```bash
uv run python scripts/run_sequential_policy.py \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --action-prompt-variant default \
  --output-dir /workspace/outputs/trajectories
```

If interrupted, rerun the identical command with `--resume`.

The preregistered prompt-sensitivity treatments, directional predictions, and
comparison metrics are recorded in `docs/prompt_sensitivity_plan.md`.
