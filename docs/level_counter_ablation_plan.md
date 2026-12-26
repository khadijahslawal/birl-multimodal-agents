# Level-counter ablation plan

This follow-up tests the one action-prompt element that was held constant in
the original prompt-sensitivity experiment: the explicit evidence-level
counter. The plan is recorded before collecting the new trajectory data.

## Treatment

`no_level_counter` is identical to the `default` control except that it omits
this line at every evidence level:

```text
Current evidence level: ℓ of 2.
```

The question, choices, legal action codes, action descriptions, images,
forced-answer prompt, decoding, and model revision remain unchanged. In
particular, the legal `I` action still says which evidence level it reveals;
that wording is required to define the action and is not changed in this
ablation.

## Hypothesis and comparisons

The counter may make Level 0 look explicitly incomplete and thereby trigger a
default inspection. The primary outcome is the Level 0 inspection rate for
`no_level_counter` versus the same-pod `default` control (0.98 in the completed
run). A clear decrease would support that explanation; an unchanged rate would
shift weight toward the Level 0 image resolution or another state-dependent
cause.

Secondary outcomes are Level 1 inspection, mean inspections, final accuracy,
the category-specific inspection rates, and the all-level and Levels 1–2 BIRL
fits already reported by `scripts/analyze_prompt_sensitivity.py`. Because the
treatment removes the counter at every level, the Level 1 comparison checks
whether any effect is specific to the initial state.

This is a single deterministic greedy run over the same 169 questions, so
differences of only a few questions will be treated as weak evidence. The
same-pod `default` rerun is the main control because the prior experiment found
small pod-to-pod numerical drift.

## Run

Smoke-test one example before starting the complete run:

```bash
uv run python scripts/run_sequential_policy.py \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --output-dir /workspace/outputs/trajectories \
  --action-prompt-variant no_level_counter \
  --limit 1
```

Then omit `--limit 1` for the complete run. The output is isolated under
`greedy/no_level_counter/all/`. Copy it beside the other prompt-sensitivity
runs and execute:

```bash
PYTHONPATH=src:. uv run python scripts/analyze_prompt_sensitivity.py \
  --include-level-counter-ablation
```
