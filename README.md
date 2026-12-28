# Inferring Information-Gathering Preferences in Multimodal Agents via Bayesian Inverse Reinforcement Learning

**TTIC 31170: Planning, Learning, and Estimation for Robotics and AI (Autumn 2026)**

When an agent can either act on what it currently sees or pay to look more
closely, what does it actually value? This project treats a vision-language
model (VLM) as an agent that repeatedly chooses between **INSPECT** (reveal a
sharper view) and **ANSWER**, and uses **Bayesian inverse reinforcement learning
(BIRL)** to infer the preferences behind its stopping decisions from the
trajectories it produces.

**Main results** (Qwen3-VL-4B on 169 V\*Bench questions):

- A three-weight reward fitted to the model's later decisions is stable and
  recoverable: **inspection cost ≈ 1.3 [1.0, 1.7]** and **answer utility ≈ 5
  [4.5, 6.5]**. Roughly, each inspection costs about a quarter of the value of
  answering with full confidence.
- The model inspects first in **98%** of questions, even though those same
  preferences predict only **56%**. That first inspection has three
  identifiable drivers. Two are level cues in the prompt: removing "Current
  evidence level: 0 of 2" drops it to 79%, and also removing the level number
  from the INSPECT action drops it to 73%. The third is the quality of the first
  view: doubling its resolution takes it to 56%.
- Without the cues, the model answers immediately when it feels confident. At
  low resolution that confidence is badly miscalibrated (47% accurate at 0.84
  mean confidence), so only 61–66% of those early answers are right and accuracy
  drops. With a sharper first view, 77–83% are right, and accuracy largely
  recovers.
- **The model doesn't act on its raw first-view confidence.** Letting BIRL also
  infer a belief temperature shows that it acts much less sure of its Level 0
  answer than its forced answer says (temperature 3–6, where 1 means "as
  stated"), though still more sure than its accuracy justifies (about 10). With that one adjustment, **a single reward
  explains the first and later decisions together** and reproduces the observed
  first-inspection rate in every condition (within 2 points). Level cues make
  the agent act less sure of its first view (temperature 6 vs 3).
- BIRL follows changes in behaviour. Removing the counter raises the inferred
  inspection cost from 1.3 to about 2.3–2.9; an instruction to inspect only when
  unsure raises it to about 2.2. Explicit point costs in the prompt are ignored.
- On held-out questions, BIRL with a fitted belief temperature is the best
  model of the first stopping decision. Without level cues, it beats a
  10-parameter logistic regression. For the second decision, logistic
  regression is still better, mainly because attribute and spatial questions
  behave differently.

The original proposal is archived in [`docs/project_proposal.md`](docs/project_proposal.md).

### At a glance

```mermaid
flowchart LR
    A["V*Bench question<br/>169 high-res images"] --> B["3 evidence levels<br/>full image → crop → close-up"]
    B --> C["Qwen3-VL-4B at each level<br/>belief over answers +<br/>INSPECT or ANSWER"]
    C --> D["Trajectories<br/>where each episode stopped"]
    D --> E["BIRL<br/>posterior over reward weights<br/>gain · cost · utility"]
    E --> F["Checks<br/>recovery · calibration ·<br/>prompt changes · baselines"]
```

## Problem

Robots, medical decision aids and VLMs answering questions about large,
cluttered images all face the same trade-off: act on uncertain evidence now, or
pay a cost to gather more. Final accuracy is easy to measure. The preferences
behind *when* an agent stops are not: two agents with the same accuracy can stop
for different reasons, such as under-valuing evidence or being miscalibrated.

**Question:** can BIRL recover interpretable information-gathering preferences
from a VLM's stopping behaviour, and where does a single preference fail to
explain it?

The conclusions are **behavioural, not mechanistic**: an inferred reward
describes what is consistent with the observed choices under the assumed model,
not a reward function inside the network.

## Data and environment

**Dataset: [V\*Bench](https://github.com/penghao-wu/vstar)**, high-resolution
images (about 2246 × 1582 on average) where the relevant detail is small.
- 191 multiple-choice questions: 115 attribute questions (4 choices) and 76
  spatial-relation questions (2 choices).
- **169 are used.** 22 spatial questions are excluded because one of the two
  objects has no bounding box
  ([`configs/data/vstar_missing_reference_bbox.json`](configs/data/vstar_missing_reference_bbox.json)).
  That leaves 115 attribute and 54 spatial questions.

**Sequential environment** ([`configs/evidence/vstar_v1.yaml`](configs/evidence/vstar_v1.yaml)).
Each episode shows one question at up to three evidence levels:

| Level | Observation |
|---|---|
| 0 | Full image, downsampled to 448 px on the long side |
| 1 | Crop around the target box(es), expanded 3× around the centre, up to 896 px |
| 2 | Tighter crop (1.5×) at native resolution |

**Fine-detail attribute example.** The glove occupies a small part of a busy
market scene; the successive crops make its material visually accessible.

![A fine-detail attribute episode across the three evidence levels](docs/figures/fig1_environment.png)

**Spatial-relation example.** The vehicle and blue umbrella are almost
invisible in the downsampled full scene. The model's forced answer is initially
wrong (`right`), then flips to the correct relation (`left`) after the first
crop; the greedy policy uses both inspections.

![A difficult spatial-relation episode across the three evidence levels](docs/figures/spatial_environment.png)

Together, the examples show the two kinds of small-target evidence gathering
in V\*Bench: resolving an object's attribute and comparing the positions of two
objects.

At Levels 0 and 1 the agent chooses `I` (inspect: go to the next level) or an
answer `A`–`D`. At Level 2 it must answer. Crops use the annotated boxes, so
the agent always knows *where* to look. The experiment measures **when to stop**,
not where to look.

## Method

### The agent

We use a  **Qwen/Qwen3-VL-4B-Instruct** (pinned revision, bf16) model. 
At every state the model is queried twice, each time reading only the next-token logits of single-token
labels:

1. **Forced-answer prompt** → belief $p_\ell$ over the answer choices.
2. **Action prompt** ("Current evidence level: ℓ of 2 … I = INSPECT, A = ANSWER …") →
   a distribution over the legal actions. The greedy action is taken.

### Reward model

The following features are extracted from the forced-answer beliefs of the baseline run, with $\bar H$ the entropy normalized to [0, 1]:

| Action | Information gain | Inspection cost | Answer utility |
|---|---|---|---|
| INSPECT at level ℓ | $\bar H(p_\ell) - \bar H(p_{\ell+1})$ | −1 | 0 |
| ANSWER k at level ℓ | 0 | 0 | $p_\ell(k)$, the agent's own belief |

$$R_\theta(s,a)=\theta_{\text{gain}}f_{\text{gain}}+\theta_{\text{cost}}f_{\text{cost}}+\theta_{\text{util}}f_{\text{util}}$$

**Policy model:** a finite-horizon hard Bellman backup over the three levels,
with a Boltzmann policy $\pi_\theta(a\mid s)\propto e^{\beta Q_\theta(s,a)}$ and $\beta=1$
(scale lives in θ). The evidence sequence is deterministic, so Q-values are
computed exactly for every question, including levels the agent never reached.

**Inference:** a grid posterior $p(\theta\mid D)\propto p(D\mid\theta)\,p(\theta)$
with a uniform prior, using the hard (selected-action) likelihood. The main grid
has 31,775 points: gain 0–20 (step 0.5), cost −1 to 3 (step 0.1), utility 0–12
(step 0.5). The tables report the MAP, the posterior mean, 90% credible intervals
and 90% intervals from resampling questions.

### Validation and analyses

| Step | Purpose |
|---|---|
| Forced-evidence baseline | Accuracy and belief at every level for every question |
| Calibration | ECE, Brier score and NLL of the beliefs per level, measured separately from the reward |
| Recovery on real features | Simulate agents with known θ on the real 169 belief sequences, refit, and check bias and coverage |
| Level sensitivity | Fit on all decisions vs Level 1–2 decisions only |
| Prompt sensitivity | Four prespecified changes to the action prompt ([plan](docs/prompt_sensitivity_plan.md)) |
| Baseline comparison | Held-out log score against base-rate, threshold and logistic models (5-fold CV) |

## Findings

### The model almost always looks closer first, even though its first answer is unreliable

![Where greedy episodes stop, by question type](docs/figures/stopping_behaviour.png)

The greedy policy reaches 95.3% accuracy with 1.22 inspections on average. It
inspects at Level 0 in 166 of 169 episodes. The second inspection is selective:
it is more likely when the model is uncertain, and far more common for spatial
questions.

![Accuracy vs confidence by level, and reliability at Levels 0 and 2](docs/figures/fig2_calibration.png)

At Level 0 the model is badly **overconfident**: 47% accurate at a mean
confidence of 0.84 (ECE 0.37). Once it sees a crop it is close to calibrated
(ECE 0.04 at Level 1, 0.02 at Level 2).

### The reward can be recovered from data like this

Agents were simulated with known weights on the real 169 belief sequences (one
episode per question, 50 seeds per setting) and then refitted. 90% intervals
cover the true **inspection cost 88–100%** of the time and the true **answer
utility 70–96%** of the time. The lower utility coverage comes from integer
utility grids, so the main fits use half steps. Information gain is the
weakest-identified weight. Details: [`inference_results.md`](docs/inference_results.md).

### Later decisions reveal a clear preference; the first decision doesn't fit it

![Posterior marginals: all decisions vs Level 1–2 decisions](docs/figures/fig3_posteriors.png)

Fitted to **Level 1–2 decisions**, the posterior is clear and stable: inspection
cost ≈ 1.3 [1.0, 1.7], answer utility ≈ 5 [4.5, 6.5]. Fitted to **all
decisions**, the cost collapses to about 0 and the gain spreads out. Level 0
decisions alone would need inspection to be *rewarded*. The two kinds of
decision imply incompatible preferences.

![Observed vs predicted Level 0 inspection](docs/figures/level0_gap.png)

The preferences that explain the later decisions predict that the model would
inspect first only 35–57% of the time. With the level counter in the prompt, it
actually does so 96–99% of the time. Without the counter, it is 79% (next
section).

### Level cues and image quality drive the first inspection; other prompt changes move only the second

![Inspection rates and inferred cost under each prompt variant](docs/figures/prompt_sensitivity.png)

- **Removing "Current evidence level: ℓ of 2"** cut the first inspection from 98%
  to 79%. All 32 questions that changed went from inspecting to answering
  (McNemar p ≈ 5×10⁻¹⁰). It also cut the second inspection from 25% to 10%, and
  BIRL's inferred inspection cost rose from 1.3 to 2.9. The model now answers
  immediately on the questions it feels most sure about (0.96 mean confidence),
  but only 69% of those answers are right, so accuracy drops by 6 points. This is
  the "stopping early with unjustified confidence" failure the project set out
  to detect.
- **"Inspect only if unsure"** halved the second inspection (25% → 13%), and
  BIRL inferred a higher inspection cost (1.33 → 2.17).
- **Stated point costs** (1 or 5 points per inspection) were ignored.
- **Listing the answers first** left the overall rates unchanged, but split
  behaviour by category: attribute questions were inspected less, spatial more.
- None of the variants that kept the counter moved the first inspection.

All variants ran on the same setup; control reruns matched each other on 169
of 169 questions and the original run on 164. Details:
[`prompt_sensitivity_results.md`](docs/prompt_sensitivity_results.md) and
[`level_counter_results.md`](docs/level_counter_results.md).

**Follow-up: what drives the remaining first inspections?** Starting from the
no-counter prompt, two further factors were tested in a 2×2 design: the level
number in the INSPECT action ("reveal evidence Level 1" vs "reveal more
evidence") and the resolution of the first view (448 vs 896 px).

![Level 0 inspection and accuracy as cues are removed and resolution rises](docs/figures/level0_cues.png)

- **Removing the INSPECT numbering** cut first inspection by a further 6–8
  points. The extra early answers were mostly overconfident misses, so accuracy
  fell again (88.8% → 84.6% at 448 px).
- **Doubling the first view's resolution** raised Level 0 answer accuracy from
  47% to 62% and cut first inspection by 15–17 points. The model now stops on
  questions it can answer: 83% of its early answers are correct, and accuracy
  rises to 91.1%.
- **The two effects add up.** With no level cues and the sharper view, the model
  inspects first on 56% of questions.
- **BIRL:** the INSPECT wording changed behaviour without changing the inferred
  Level 1–2 cost-to-utility ratio, which is what you'd expect from a cue acting on
  the first decision rather than from a change in preferences.

Details: [`inspect_wording_and_resolution_results.md`](docs/inspect_wording_and_resolution_results.md).

### BIRL predicts as well as a simple rule, but not better

![Held-out log score: BIRL vs simpler models](docs/figures/baseline_comparison.png)

For the second decision, BIRL with 3 weights is statistically tied with an
entropy-threshold rule. A 10-parameter logistic regression is reliably better,
mostly because it treats attribute and spatial questions differently; a
per-category BIRL narrows the gap. For the first decision, a constant beats
every reward model that uses raw beliefs; the next section fixes that. Details:
[`baseline_comparison_results.md`](docs/baseline_comparison_results.md).

### Inferring how confident the agent acts closes the Level 0 gap

The fits above used the forced-answer belief as the agent's belief. Here BIRL also
infers a **belief temperature**: the agent's beliefs are scaled as
$\tilde p \propto p^{1/T}$ before entering the reward, with one temperature for Level 0
and one for Levels 1–2. T = 1 means raw beliefs; larger T means the agent acts less
confident. A recovery check on the real belief sequences shows the Level 0
temperature is identifiable in the range where the real fits land.

![Predicted vs observed first inspection, and the fitted Level 0 temperature](docs/figures/belief_temperature.png)

- **Every condition fits T0 > 1** (3–6, with intervals excluding 1), and the
  likelihood improves by 39–89 log units. The agent discounts its overconfident first
  view, but less than its accuracy would justify: the accuracy-calibrated temperature
  is 10.1 at 448 px and 5.3 at 896 px.
- **The first-inspection rate is now reproduced in every condition** (within 2
  points; raw beliefs missed by 8–25).
- **One reward explains all decisions.** The inspection cost fitted to all decisions
  now matches the cost from Levels 1–2 alone (for example 1.3 vs 1.3 for the original
  run, where raw beliefs gave about 0).
- **Cues and resolution act through different channels.** The level counter raises T0
  (6 vs 3) and lowers the inferred cost (1.3 vs 2.3). The sharper first view changes
  neither; it works through better beliefs.
- **Prediction:** at Level 0 the fitted-temperature BIRL ties the best baselines when
  the counter is present (−0.086). Without it, it beats logistic regression
  (−0.370 vs −0.444 at 448 px, −0.390 vs −0.551 at 896 px).

Details: [`belief_temperature_results.md`](docs/belief_temperature_results.md).

### Takeaways

1. BIRL gives a compact, recoverable and interpretable description of the
   agent's stopping decisions. Once it also infers how confident the agent acts,
   one reward explains the first and later decisions together, moves in the right
   direction when the instruction changes, and predicts the first decision better
   than the simple models.
2. The near-universal first inspection comes largely from level cues in the
   prompt (about 25 points) and from the low-resolution first view (about 16
   points). Behind both is a mismatch between what the agent says and how it
   acts: it inspects as if much less sure than its stated answer, and the cues
   widen that gap. Inferring preferences across decision points exposes this; an
   accuracy-only evaluation would not.
3. Without the cues, the model stops on its own confidence. At low resolution
   that confidence is badly miscalibrated, so it answers early and wrongly. With
   a sharper first view its early answers are mostly right. How much an agent
   looks before it answers depends on framing as much as on what it can see, and
   the cost of stopping early depends on how well calibrated its confidence is.

## Limitations

- **Oracle crops:** the project measures *when* to stop, not *where* to look.
- **Small sample:** 169 questions, only 54 spatial; one greedy run per
  condition. Differences of a few questions are within run-to-run variation.
- **Model assumptions:** results assume a linear three-feature reward,
  belief-based utility, hard Bellman backup, Boltzmann rationality with β = 1,
  and a uniform grid prior. A single shared reward fits attribute and spatial
  questions poorly.
- **Prompt effects:** the action prompt shapes behaviour. Inferred preferences are
  conditional on it.
- **Hardware drift:** on a different pod, forced-answer probabilities differed by
  up to 0.14 on uncertain Level 0 states (bf16). All prompt variants are compared
  with a control run on the same pod.

## Reproducing the results

### Setup

```bash
uv sync                      # analysis (CPU)
uv sync --extra qwen         # model inference (GPU); see docs/runpod.md
uv run python scripts/download_vstar.py   # pinned dataset revision → data/raw/vstar_bench
uv run python -m unittest discover -s tests
```

### GPU runs

The project used the Qwen3-VL-4B model executed on a cloud GPU (a 16GB GPU should be enough)

```bash
COMMON="--dataset-root data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --model-config configs/models/qwen3_vl_4b.yaml"

# 1. Forced-answer beliefs at every level (also gives all reward features)
uv run python scripts/run_evidence_baseline.py $COMMON --backend qwen3_vl --levels 0 1 2

# 2. Greedy sequential rollouts: control and prompt variants
for V in default answer_first stated_cost_low stated_cost_high confidence; do
  uv run python scripts/run_sequential_policy.py $COMMON --action-prompt-variant $V
done

# 3. Follow-up ablation: remove only the evidence-level counter
uv run python scripts/run_sequential_policy.py $COMMON \
  --action-prompt-variant no_level_counter
```

The analysis scripts read the original greedy run from
`outputs/trajectories/.../greedy/all/rollouts.jsonl`. New runs are written to
`greedy/<variant>/all/`; pass `--rollouts-path` to analyse them.

### Analyses (executed on CPU)

```bash
export PYTHONPATH=src:.
uv run python scripts/compute_calibration.py               # looking closer first
uv run python scripts/run_real_feature_recovery_sweep.py   # reward recovery (default grid)
uv run python scripts/run_real_feature_recovery_sweep.py \
  --information-gain-grid $(seq 6 0.5 18) \
  --inspection-cost-grid $(seq -0.5 0.1 1.5) \
  --true-weights 11 0.4 5 --true-weights 11.25 0.35 4.5 --true-weights 8.25 0.75 6.5   # reward recovery, refined
uv run python scripts/fit_birl.py                          # all-decision fit, hard and soft, fixed split
uv run python scripts/fit_birl_level_sensitivity.py        # level sensitivity
uv run python scripts/analyze_prompt_sensitivity.py \
  --include-level-counter-ablation --inspection-cost-max 5.0   # prompt variants + level counter
uv run python scripts/compare_baselines.py                 # baselines
# INSPECT wording x resolution: see docs/inspect_wording_and_resolution_results.md
uv run python scripts/fit_belief_temperature.py --recovery # belief temperature: identifiability
uv run python scripts/fit_belief_temperature.py            # belief temperature: all conditions + CV
uv run --with matplotlib python scripts/make_readme_figures.py   # README figures
```

Outputs are written under `outputs/` (not tracked by Git).

## Repository layout

```text
configs/                 evidence levels, model, dataset exclusions
src/birl_multimodal_agents/
  data/                  V*Bench loading and filtering
  envs/                  evidence crops and the sequential INSPECT/ANSWER environment
  models/                Qwen3-VL wrapper, prompts, scoring (softmax, entropy, margin)
  trajectories/          episode runner, rollout collector, serialization
  irl/                   features, planning, likelihoods, grid posterior, recovery, evaluation
  analysis/              calibration
scripts/                 every experiment and analysis entry point
tests/                   unit tests (no GPU needed)
docs/                    detailed results and references (below)
docs/figures/            README figures
```

## Documentation

| Document | Contents |
|---|---|
| [`pipeline_walkthrough.md`](docs/pipeline_walkthrough.md) | End-to-end code walkthrough with every formula |
| [`sequential_policy_results.md`](docs/sequential_policy_results.md) | Greedy rollout behaviour |
| [`calibration_results.md`](docs/calibration_results.md) | Calibration per level and category |
| [`inference_results.md`](docs/inference_results.md) | BIRL fits, recovery studies, refined grid |
| [`level_sensitivity_results.md`](docs/level_sensitivity_results.md) | Level 0 vs later decisions; bootstrap by question |
| [`prompt_sensitivity_plan.md`](docs/prompt_sensitivity_plan.md) / [`_results.md`](docs/prompt_sensitivity_results.md) | Prespecified prompt experiment and outcomes |
| [`level_counter_ablation_plan.md`](docs/level_counter_ablation_plan.md) / [`level_counter_results.md`](docs/level_counter_results.md) | Prespecified follow-up removing the evidence-level counter, and its results |
| [`inspect_wording_and_resolution_plan.md`](docs/inspect_wording_and_resolution_plan.md) / [`_results.md`](docs/inspect_wording_and_resolution_results.md) | INSPECT numbering × first-view resolution (2×2), and its results |
| [`belief_temperature_results.md`](docs/belief_temperature_results.md) | BIRL with an inferred belief temperature: recovery, fits, cross-validation |
| [`baseline_comparison_results.md`](docs/baseline_comparison_results.md) | BIRL vs base rate, threshold and logistic models |
| [`runpod.md`](docs/runpod.md) | GPU setup and run commands |
| [`project_proposal.md`](docs/project_proposal.md) | Original proposal |

## Next steps

- Category-specific belief temperatures and rewards, to close the remaining
  Level 1 gap to logistic regression.
- Repeat the cue and resolution ablations on other VLMs, to see whether the same
  framing effect appears.
- Hierarchical rewards across task types.
- Scale up to an MME-RealWorld subset; non-oracle crops (fixed tiles or learned
  localization); other VLMs and sizes; stochastic rollouts.

## References

- Ramachandran & Amir (2007). *Bayesian Inverse Reinforcement Learning.* IJCAI.
- Ziebart et al. (2008). *Maximum Entropy Inverse Reinforcement Learning.* AAAI.
- Wu & Xie (2024). *V\*: Guided Visual Search as a Core Mechanism in Multimodal LLMs.* CVPR.
- Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Qwen Team (2025). *Qwen3-VL.* Hugging Face model `Qwen/Qwen3-VL-4B-Instruct`.
