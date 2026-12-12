# Pipeline walkthrough: from raw V*Bench to a saved trajectory

This is the reference to keep open while coding. It sits between the
architecture board (what the project is) and the source code (how each piece
is validated). It follows **one run from start to finish** and gives each
step's file, function, inputs, outputs and formula.

> **Reading tip:** most of the code's length is `__post_init__` checks and
> `raise ValueError(...)`. Those are invariants, such as "probabilities sum to
> one" or "Level 2 has no INSPECT", not logic. You can skip them when you're
> trying to follow the flow.

Status as of 11 Dec 2026: sections 1–7 are implemented and run. Section 9 is
planned and not yet in code.

---

## 1. The whole run on one page

```mermaid
flowchart TD
    CLI["scripts/run_sequential_policy.py<br/>run(args)"] --> RT["VStarEvidenceRuntime.from_paths<br/>envs/runtime.py"]
    RT --> LOAD["load_vstar_examples<br/>data/vstar.py<br/>191 → 169 examples"]
    RT --> EP["EvidenceProvider<br/>envs/evidence.py<br/>crop + resize per level"]
    CLI --> M["QwenVLModel.from_config<br/>models/qwen3_vl.py"]
    CLI --> COL["SequentialRolloutCollector<br/>trajectories/collector.py"]
    COL -->|"for each sample_id"| RUN["SequentialEpisodeRunner.run<br/>trajectories/runner.py"]
    RUN -->|reset / step| ENV["SequentialEvidenceEnvironment<br/>envs/sequential.py"]
    ENV -->|make_item| RT
    RUN -->|"predict (forced answer)"| M
    RUN -->|predict_action| M
    M --> SC["scoring.py<br/>softmax, entropy, margin"]
    RUN --> TR["EpisodeTrajectory<br/>trajectories/schema.py"]
    COL --> SER["write_rollouts_jsonl<br/>trajectories/serialization.py"]
    SER --> OUT[("rollouts.jsonl + summary.json")]
```

In one sentence: **the script builds a runtime (data + cropping), a model, an
environment and a runner. The collector calls the runner once per question.
At each evidence level the runner asks the model two questions ("what's the
answer?" and "what's your next action?"), steps the environment, and records
everything in a trajectory. The collector streams trajectories to JSONL.**

---

## 2. Stage 0: loading the data

| | |
|---|---|
| **File** | `src/birl_multimodal_agents/data/vstar.py` |
| **Entry point** | `load_vstar_examples(dataset_root, exclusion_manifest_path)` |
| **Input** | `data/raw/vstar_bench/{direct_attributes,relative_position}/*.jpg + *.json`, `test_questions.jsonl` |
| **Filter** | `configs/data/vstar_missing_reference_bbox.json` removes 22 relative-position questions whose second object has no bounding box |
| **Output** | `tuple[VStarExample, ...]` with 169 items: 115 attribute and 54 relative-position |

`VStarExample` (`data/schema.py`) is the unit of data everywhere downstream:

```text
sample_id      "direct_attributes/sa_4690"
category       "direct_attributes" | "relative_position"
image_path     Path to the full-resolution image (~2246 x 1582 on average)
target_objects ("glove",)
bboxes_xy_wh   ((x, y, w, h), ...)   one box per target object
question       "What is the material of the glove?"
options        ("rubber", "cotton", "kevlar", "leather")   K = 2 or 4
answer_index   0
```

---

## 3. Stage 1: building an observation for a level

| | |
|---|---|
| **File** | `src/birl_multimodal_agents/envs/evidence.py` |
| **Entry point** | `EvidenceProvider.make_observation(example, level)` |
| **Config** | `configs/evidence/vstar_v1.yaml`, loaded by `EvidenceConfig.from_yaml` (`envs/config.py`) |
| **Output** | `EvidenceObservation(sample_id, level, image, crop_xyxy, original_size, transform_version)` |

| Level | Crop | Context scale $s$ | Max side after resize |
|---|---|---|---|
| 0 | full image | 1.0 | 448 px |
| 1 | union of target boxes, expanded | 3.0 | 896 px |
| 2 | union of target boxes, expanded | 1.5 | none (native) |

**Formulas for Levels 1 and 2** (`_make_target_observation`):

1. Union of the target boxes, where each box is $(x_i, y_i, w_i, h_i)$:

$$
x_1=\min_i x_i,\quad y_1=\min_i y_i,\quad x_2=\max_i (x_i+w_i),\quad y_2=\max_i (y_i+h_i)
$$

2. Expand around the centre by $s$:

$$
c_x=\tfrac{x_1+x_2}{2},\; c_y=\tfrac{y_1+y_2}{2},\quad
W'=s\,(x_2-x_1),\; H'=s\,(y_2-y_1),\quad
\text{box}=\big(c_x-\tfrac{W'}{2},\,c_y-\tfrac{H'}{2},\,c_x+\tfrac{W'}{2},\,c_y+\tfrac{H'}{2}\big)
$$

3. `shift_box_inside_image`: if the box runs off the edge, **slide** it back
   inside, keeping its size, rather than clipping it. If it's bigger than the
   image, use the whole axis. In 1D, with $n=\lceil\text{end}\rceil-\lfloor\text{start}\rfloor$
   and image length $L$:

$$
\text{start}' = \min\big(\max(\lfloor\text{start}\rfloor, 0),\; L-n\big),\qquad \text{end}'=\text{start}'+n \quad(\text{or } [0,L] \text{ if } n\ge L)
$$

4. `resize_to_max_side`: downscale only, keeping the aspect ratio. With
   $m$ = max side:

$$
\text{scale}=\frac{m}{\max(W,H)} \;\text{ if } \max(W,H)>m,\;\text{ else no change}
$$

Level 0 is step 4 alone, applied to the full image.

`VStarEvidenceRuntime` (`envs/runtime.py`) only wraps this: it holds the 169
examples in a dict by `sample_id` and has `make_item(sample_id, level)`, which
returns `EvidenceItem(example, observation)`. Images are cropped **on demand**
and never cached.

---

## 4. Stage 2: the environment (the MDP)

| | |
|---|---|
| **File** | `src/birl_multimodal_agents/envs/sequential.py`, with action codes in `trajectories/schema.py` |
| **Entry points** | `reset(sample_id)` → `SequentialState`; `step(state, action)` → `StepResult` |

**State** $s_t$ = (example, observation at level $\ell_t$, legal actions). The
level equals the timestep: $\ell_t = t$.

**Actions** (`available_action_codes(level, K)`):

$$
\mathcal{A}(\ell)=\begin{cases}
\{\texttt{I}\}\cup\{\texttt{A},\dots,\texttt{K}\} & \ell\in\{0,1\}\\
\{\texttt{A},\dots,\texttt{K}\} & \ell=2
\end{cases}
\qquad\text{(K = B or D)}
$$

**Transitions** are deterministic:

| Action | Result |
|---|---|
| `I` | `next_state` at level $\ell+1$, not terminal |
| `A`–`D` | terminal; `answer_index` = position of the letter; `terminal_correctness` = (`answer_index == example.answer_index`) |

So every episode has length 1, 2 or 3, and the evidence sequence for a
question is **fixed**. This matters later: the observation at every level can
be computed for every question, including levels the policy never reached.

---

## 5. Stage 3: the model's two questions at every state

| | |
|---|---|
| **Files** | `models/qwen3_vl.py`, `models/prompting.py`, `models/scoring.py` |
| **Model** | `Qwen/Qwen3-VL-4B-Instruct`, pinned revision, bf16 (`configs/models/qwen3_vl_4b.yaml`) |

Both questions use the same mechanism, `_next_token_log_scores`. Feed the
image and a prompt, take the **logits of the next token only**, and keep the
logits of a few single-token labels. The model generates no text.

### 5a. Forced answer: `predict(example, observation)`

* Prompt: `format_multiple_choice_prompt`, with the question, `(A) ...`, `(B) ...`, and "Answer:".
* Kept tokens: `A`..`K`. Logits $z_1,\dots,z_K$.
* `prediction_from_choice_log_scores` → `ModelPrediction`.
* `answer_uncertainty_from_prediction` → `AnswerUncertainty`, the **features**:

$$
p_k=\frac{e^{z_k-\max_j z_j}}{\sum_{j} e^{z_j-\max_j z_j}}\quad\text{(stable softmax over the K labels only)}
$$

$$
\bar H(p)=\frac{-\sum_k p_k\log p_k}{\log K}\in[0,1],\qquad
\text{top}=\max_k p_k,\qquad
\text{margin}=p_{(1)}-p_{(2)}
$$

### 5b. Policy action: `predict_action(example, observation, available_actions)`

* Prompt: `format_sequential_action_prompt`. It gives the current level ("Level ℓ of 2"), the question, the choices, and the action codes: `I = INSPECT: reveal evidence Level ℓ+1`, `A = ANSWER: choose option (A)`, and so on. It ends with "Action:".
* Kept tokens: the legal action codes. Logits $q_a$.
* `action_values_from_log_scores` → one `ActionValue(action, score, probability)` per legal action:

$$
\pi_{\text{VLM}}(a\mid s)=\frac{e^{q_a}}{\sum_{a'\in\mathcal{A}(\ell)} e^{q_{a'}}}
$$

* **Greedy choice:** $a_t=\arg\max_a \pi_{\text{VLM}}(a\mid s)$.

### Notes:

1. **Two separate forward passes per state.** The answer distribution $p$
   comes from the forced-answer prompt. The *action* comes from the policy
   prompt. When the policy answers, the letter it picks is the action token,
   **not** $\arg\max p$. They usually agree but don't have to.
2. **Softmax is over the legal labels only.** It is not over the whole
   vocabulary, so probabilities are relative among `I/A/B/C/D`.
3. **No memory.** The policy prompt sees only the *current* level's image and
   its level number, not earlier images.
4. The same `QwenVLModel` object serves as both `answer_model` and
   `policy_model` in the runner.

---

## 6. Stage 4: one episode, `SequentialEpisodeRunner.run(sample_id)`

File: `src/birl_multimodal_agents/trajectories/runner.py`

```text
state = env.reset(sample_id)                        # level 0
steps = []
loop:
    p      = answer_model.predict(state)            # 5a  → AnswerUncertainty (features)
    π, a   = policy_model.predict_action(state)     # 5b  → ActionValues, greedy action
    result = env.step(state, a)                     # Stage 2
    steps.append(TrajectoryStep(level, legal actions, uncertainty, action values, a,
                                terminal_correctness))
    if result.terminated: return EpisodeTrajectory(sample_id, steps)
    state = result.next_state                       # level + 1
```

Forward passes per episode = 2 × (number of steps) = 2, 4 or 6.

---

## 7. Stage 5: many episodes to disk

| Piece | File | Job |
|---|---|---|
| `SequentialRolloutCollector.iter_rollouts(sample_ids, limit)` | `trajectories/collector.py` | Loops over examples in dataset order and yields `CollectedRollout(example, trajectory)` **lazily**, so the file grows as you go |
| `write_rollouts_jsonl(rollouts, path, append)` | `trajectories/serialization.py` | One JSON line per episode, via `rollout_to_record` / `step_to_record` |
| `run(args)` | `scripts/run_sequential_policy.py` | Wires it all up, supports `--resume` (only missing IDs) and `--limit N`, writes `summary.json` |

**Command:**

```bash
uv run python scripts/run_sequential_policy.py \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --output-dir outputs/trajectories          # add --limit 5 for a smoke test, --resume to continue
```

**Output path:** `outputs/trajectories/qwen3_vl/<evidence_version>/<manifest stem>/greedy/<all|limit_N>/`

**One line of `rollouts.jsonl` (schema `sequential-rollout-v1`):**

```text
sample_id, category, source_image, question, options, answer{index,label,text}
trajectory:
  inspection_count, terminal_evidence_level, selected_answer{...}, correct
  steps[t]:
    state{evidence_level, number_of_choices, inspections_taken (= t), available_actions}
    answer_uncertainty{probabilities p, top_probability, margin, normalized_entropy, ...}   ← 5a
    action_values[{action, score q_a, probability π(a|s)}]                                ← 5b
    selected_action, terminal, terminal_correctness
```

**Summary metrics** (`summarize_rollout_records`): accuracy and mean
inspections overall, by terminal level, by inspection count and by category.

---

## 8. The sister pipeline: the forced-evidence baseline

`scripts/run_evidence_baseline.py`, function `evaluate_baseline`. It uses
the **same runtime and 5a only**: for each level in `--levels`, for each
example, it calls `predict` at that level. There is no environment, no policy
and no stopping. `--backend` is `qwen3_vl`, `random` or `oracle`
(`models/baselines.py`).

Output: `outputs/baselines/<backend>/<version>/<manifest>/levels_0-1-2/seed_42_all/predictions.jsonl`
with one line per (question, level). It holds $p$, its entropy and margin, and correctness.

**Why it matters for IRL:** it gives $p_\ell$ for **every** question at **every**
level, including levels the greedy policy never reached. Since transitions
are deterministic, this is the counterfactual information needed to compute
information gain and the value of answering at any state.

| Run | Accuracy | Mean inspections |
|---|---|---|
| Forced Level 0 / 1 / 2 | 46.8% / 94.7% / 97.6% | 0 / 1 / 2 |
| Sequential greedy | 95.3% | 1.22 |

---

## 9. Next: inference (planned, not yet in code)

This writes the README's reward model out for this particular MDP. The
choices that are still open are marked **[decide]**.

### 9a. Feature table (join of section 7 and section 8)

For question $i$ and level $\ell\in\{0,1,2\}$, take $p_{i,\ell}$ from the
baseline and $\bar H_{i,\ell}=\bar H(p_{i,\ell})$.

| Feature | On action | Definition |
|---|---|---|
| information gain | `I` at level $\ell$ | $f_{\text{gain}} = \bar H_{i,\ell}-\bar H_{i,\ell+1}$ |
| inspection cost | `I` | $f_{\text{cost}} = -1$ |
| answer utility | answer $k$ at level $\ell$ | **[decide]** $f_{\text{util}} = \mathbb 1[k = y_i]$ (ground truth) **or** $p_{i,\ell}(k)$ (the agent's own belief) |

$$
R_\theta(s,a)=\theta_{\text{gain}} f_{\text{gain}}+\theta_{\text{cost}} f_{\text{cost}}+\theta_{\text{util}} f_{\text{util}}
$$

### 9b. Soft Q-values: exact, by backward induction over 3 levels

With rationality / inverse temperature $\beta$:

$$
Q_\theta(s_2,k)=R_\theta(s_2,k)
$$

$$
V_\theta(s_\ell)=\frac{1}{\beta}\log\sum_{a\in\mathcal A(\ell)} e^{\beta Q_\theta(s_\ell,a)}
$$

$$
Q_\theta(s_\ell,\texttt I)=R_\theta(s_\ell,\texttt I)+V_\theta(s_{\ell+1}),\qquad
Q_\theta(s_\ell,k)=R_\theta(s_\ell,k)\quad(\ell=1, \text{then } 0)
$$

$$
\pi_\theta(a\mid s)=\frac{e^{\beta Q_\theta(s,a)}}{\sum_{a'} e^{\beta Q_\theta(s,a')}}
$$

**Identifiability:** $\beta$ and $\theta$ only appear as the product $\beta\theta$.
Fix $\beta=1$ and estimate all three weights. $\theta_{\text{util}}$ then also sets
how decisive the agent is. Don't also fix $\theta_{\text{util}}=1$: with $\beta=1$
that forces a very noisy agent. For example, with 4 choices it would answer
correctly at Level 2 only $e/(e+3)\approx 48\%$ of the time.

**Built-in inspection bonus:** $V$ is a log-sum-exp, so it is larger than the
best single action. A soft agent therefore gets extra value from simply
having more options later, and inspects more even when $\theta_{\text{gain}}=0$.
This is expected MaxEnt behaviour; keep it in mind when you interpret $\theta_{\text{cost}}$.

### 9c. Likelihood: two options

$$
\text{hard (observed actions):}\quad \log p(D\mid\theta)=\sum_i\sum_t \log\pi_\theta(a_{i,t}\mid s_{i,t})
$$

$$
\text{soft (logged VLM probabilities):}\quad \log p(D\mid\theta)=\sum_i\sum_t\sum_a \pi_{\text{VLM}}(a\mid s_{i,t})\log\pi_\theta(a\mid s_{i,t})
$$

The soft version uses the `action_values[].probability` already saved.
It extracts more information from the greedy run without new sampling.

### 9d. MaxEnt IRL (point estimate)

Gradient ascent on the log-likelihood. Because the reward is linear and the
dynamics are deterministic, the gradient is a feature-expectation difference:

$$
\nabla_\theta \log p(D\mid\theta)=\sum_i\Big(\Phi(\tau_i)-\mathbb E_{\tau\sim\pi_\theta}[\Phi(\tau)\mid i]\Big),\qquad
\Phi(\tau)=\sum_t f(s_t,a_t)
$$

For 2–3 parameters, `scipy.optimize.minimize` on the negative
log-likelihood does the same job.

### 9e. BIRL (posterior)

$$
p(\theta\mid D)\propto p(D\mid\theta)\,p(\theta)
$$

With $\beta=1$ and 3 weights, evaluate on a 3-D grid (for example $30^3$ points; vectorise over questions). That is exact up
to grid resolution, with no MCMC. Report the posterior mean and 90% credible
intervals. When you bootstrap, resample **by question**.

### 9f. Validate first: synthetic recovery

We would use the real $p_{i,\ell}$ from 9a, choose a $\theta^\*$, sample actions from
$\pi_{\theta^\*}$, refit, and check $\hat\theta\approx\theta^\*$ and the
credible-interval coverage. Do this before you interpret any weight fitted to
the VLM.

### 9g. Calibration (independent; possible now from section 8's output)

Per level $\ell$, over questions $i$, with $\hat y_i=\arg\max_k p_{i,k}$:

$$
\text{Brier}=\frac1N\sum_i\sum_k\big(p_{i,k}-\mathbb 1[k=y_i]\big)^2,\qquad
\text{NLL}=-\frac1N\sum_i\log p_{i,y_i}
$$

$$
\text{ECE}=\sum_{b=1}^{B}\frac{|S_b|}{N}\Big|\,\text{acc}(S_b)-\text{conf}(S_b)\Big|,\quad \text{conf}=\max_k p_{i,k}
$$

Report $B$ and the binning scheme. With confidences this close to 1, use
equal-mass bins.

### Planned file layout

```text
src/birl_multimodal_agents/irl/
    features.py     # 9a: join baseline + rollouts → per-(question, level) table
    soft_q.py       # 9b: backward induction, π_θ
    likelihood.py   # 9c
    maxent.py       # 9d
    birl.py         # 9e
    synthetic.py    # 9f
scripts/fit_irl.py
scripts/compute_calibration.py   # 9g
```

---

## 10. Class cheat-sheet

| Name | Lives in | Role in one line |
|---|---|---|
| `VStarExample` | `data/schema.py` | One question: image path, boxes, options, answer |
| `ExclusionManifest` | `data/vstar.py` | The list of 22 dropped IDs, plus its count checks |
| `EvidenceConfig`, `LevelConfig` | `envs/config.py` | YAML → crop and resize settings per level |
| `EvidenceProvider` | `envs/evidence.py` | Example + level → cropped and resized image |
| `EvidenceObservation` | `data/schema.py` | The image shown to the model, plus crop metadata |
| `VStarEvidenceRuntime`, `EvidenceItem` | `envs/runtime.py` | Holds all examples; `make_item(id, level)` |
| `SequentialState`, `StepResult` | `envs/sequential.py` | MDP state and transition result |
| `SequentialEvidenceEnvironment` | `envs/sequential.py` | `reset` / `step`: the deterministic MDP |
| `QwenVLModel` | `models/qwen3_vl.py` | `predict` (5a) and `predict_action` (5b) |
| `ModelPrediction`, `ActionPrediction` | `models/base.py` | Raw outputs of 5a and 5b |
| `EvidenceModel`, `SequentialPolicyModel` | `models/base.py` | Protocols (interfaces) the runner depends on |
| `AnswerUncertainty`, `ActionValue` | `trajectories/schema.py` | Features from 5a; per-action score and probability from 5b |
| `TrajectoryStep`, `EpisodeTrajectory` | `trajectories/schema.py` | One state's record; one full episode |
| `SequentialEpisodeRunner` | `trajectories/runner.py` | The loop in section 6 |
| `SequentialRolloutCollector`, `CollectedRollout` | `trajectories/collector.py` | Loop over questions |
| `DeterministicRandomBaseline`, `OracleSmokeTestBaseline` | `models/baselines.py` | Stand-ins for `predict` in tests and baselines |

## 11. Suggested reading order

`data/schema.py` → `envs/evidence.py` (`_make_target_observation`) →
`envs/sequential.py` (`reset`, `step`) → `models/scoring.py` →
`models/qwen3_vl.py` (`_next_token_log_scores`, `predict`, `predict_action`) →
`trajectories/runner.py` → `scripts/run_sequential_policy.py` (`run`).
