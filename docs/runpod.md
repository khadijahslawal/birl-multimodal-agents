# RunPod Workflow

This guide is the operational reference for running the V*Bench forced-evidence
baseline and sequential policy on a RunPod GPU. It records the directory layout,
setup commands, experiment commands, output locations, and fixes for problems
encountered during the Qwen3-VL runs. See
[Sequential Greedy Policy Results](sequential_policy_results.md) for the first
complete 169-example trajectory analysis.

## Current experiment configuration

- Model: `Qwen/Qwen3-VL-4B-Instruct`
- Model revision: `ebb281ec70b05090aa6165b016eac8ec08e71b17`
- Evidence configuration: `configs/evidence/vstar_v1.yaml`
- Exclusion manifest: `configs/data/vstar_missing_reference_bbox.json`
- Filtered dataset size: 169 examples
- Forced evidence levels: 0, 1, and 2
- Full-run size: 507 predictions

The initial successful run used one RTX A4000 with 16 GB VRAM, `bfloat16`,
`device_map: auto`, and SDPA attention.

## Storage layout

Use the container disk for Git, Python environments, and software caches. Use the
mounted `/workspace` volume for the dataset and experiment outputs.

```text
/root/
├── birl-multimodal-agents/       Git repository and .venv
└── .cache/
    ├── uv/                        uv package cache
    └── huggingface/               downloaded model cache

/workspace/
├── data/raw/vstar_bench/          persistent V*Bench data
└── outputs/baselines/             persistent experiment results
```

The mounted `/workspace` filesystem used in the initial run did not support the
permission operations required by Git and `uv`. Do not clone the repository,
create the virtual environment, or place the `uv` cache there. Treat `/workspace`
as the location for ordinary dataset and result files only.

Download important results before terminating or replacing a pod. A mounted
volume is useful persistence, but it should not be the only copy of an
experiment result.

## Environment variables

Prefer adding these through the RunPod environment-variable or secret settings:

```text
HF_TOKEN=<your Hugging Face token>
UV_CACHE_DIR=/root/.cache/uv
HF_HOME=/root/.cache/huggingface
```

Some RunPod templates preconfigure caches under `/workspace`. The values above
must override those template defaults in the shell that runs `uv`. Creating a
directory under `/root` by itself does not change the cache location.

Never commit `HF_TOKEN`. The repository ignores `.env` files.

If the values were placed in `/root/birl-multimodal-agents/.env` instead, load
them in every new shell before using `uv` or Hugging Face:

```bash
cd /root/birl-multimodal-agents
chmod 600 .env
set -a
source .env
set +a
```

Verify the configuration without printing the token:

```bash
python -c "import os; print('HF_TOKEN:', bool(os.getenv('HF_TOKEN'))); print('UV cache:', os.getenv('UV_CACHE_DIR')); print('HF home:', os.getenv('HF_HOME'))"
```

## Initial pod setup

### 1. Verify the GPU and storage

```bash
nvidia-smi
df -h /root /workspace
```

### 2. Override, create, and verify cache directories

```bash
export UV_CACHE_DIR=/root/.cache/uv
export HF_HOME=/root/.cache/huggingface

mkdir -p "$UV_CACHE_DIR" "$HF_HOME"
```

Run these exports even if the variables were entered in the RunPod settings;
this explicitly overrides any value inherited from the selected template.
Confirm that `uv` is not using `/workspace`:

```bash
uv cache dir
```

The expected result is:

```text
/root/.cache/uv
```

Do not continue to `uv sync` if the command prints a path under `/workspace`.
The mounted filesystem may reject permission changes while wheels are being
extracted.

### 3. Clone the repository

Clone into `/root`, not `/workspace`:

```bash
cd /root
git clone https://github.com/khadijahslawal/birl-multimodal-agents.git
cd birl-multimodal-agents
```

### 4. Install the GPU dependencies

```bash
UV_CACHE_DIR=/root/.cache/uv \
HF_HOME=/root/.cache/huggingface \
uv sync --extra qwen
```

Verify PyTorch, TorchVision, CUDA, and the GPU:

```bash
uv run python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None); print('BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None)"
```

## Prepare V*Bench

The runner expects this exact structure:

```text
/workspace/data/raw/vstar_bench/
├── test_questions.jsonl
├── direct_attributes/
│   ├── sa_*.jpg
│   └── sa_*.json
└── relative_position/
    ├── *.jpg
    └── *.json
```

First check whether the manifest already exists:

```bash
find /workspace -name test_questions.jsonl -print
```

If the dataset is missing, download it to the container disk first:

```bash
cd /root/birl-multimodal-agents
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download(repo_id='craigwu/vstar_bench', repo_type='dataset', local_dir='/root/vstar_bench-download'))"
```

Copy the required data to the mounted volume:

```bash
mkdir -p /workspace/data/raw/vstar_bench

cp -R /root/vstar_bench-download/direct_attributes \
  /workspace/data/raw/vstar_bench/

cp -R /root/vstar_bench-download/relative_position \
  /workspace/data/raw/vstar_bench/

cp /root/vstar_bench-download/test_questions.jsonl \
  /workspace/data/raw/vstar_bench/
```

Validate the transfer:

```bash
ls -lh /workspace/data/raw/vstar_bench/test_questions.jsonl
find /workspace/data/raw/vstar_bench/direct_attributes -type f | wc -l
find /workspace/data/raw/vstar_bench/relative_position -type f | wc -l
```

Expected file counts are 230 for `direct_attributes` and 152 for
`relative_position`. These are image/annotation file counts, not question counts.
The exclusion manifest then filters the 191 source questions to 169 examples.

## Run the forced-evidence baseline

Always start from the repository:

```bash
cd /root/birl-multimodal-agents
```

### One-example smoke test

This verifies model loading, multimodal processing, answer-token scoring, and
result serialization at Level 0:

```bash
uv run python scripts/run_evidence_baseline.py \
  --backend qwen3_vl \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --output-dir /workspace/outputs/baselines \
  --levels 0 \
  --limit 1
```

Expected prediction count: 1.

### Small three-level pilot

```bash
uv run python scripts/run_evidence_baseline.py \
  --backend qwen3_vl \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --output-dir /workspace/outputs/baselines \
  --levels 0 1 2 \
  --limit 8
```

Expected prediction count: 24. The first eight examples are not a balanced
category sample, so this is an infrastructure test rather than a scientific
result.

### Complete forced-evidence run

```bash
uv run python scripts/run_evidence_baseline.py \
  --backend qwen3_vl \
  --model-config configs/models/qwen3_vl_4b.yaml \
  --dataset-root /workspace/data/raw/vstar_bench \
  --evidence-config configs/evidence/vstar_v1.yaml \
  --exclusion-manifest configs/data/vstar_missing_reference_bbox.json \
  --output-dir /workspace/outputs/baselines \
  --levels 0 1 2
```

Expected example count: 169. Expected prediction count: 507.

The complete run writes to:

```text
/workspace/outputs/baselines/
└── qwen3_vl/
    └── vstar-evidence-v1/
        └── vstar_missing_reference_bbox/
            └── levels_0-1-2/
                └── seed_42_all/
                    ├── predictions.jsonl
                    └── summary.json
```

The summary includes overall, per-level, per-category, and joint
level-by-category accuracy, along with the pinned model revision.

## Inspect results

Set a convenient shell variable:

```bash
RUN_DIR=/workspace/outputs/baselines/qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all
```

Pretty-print the summary:

```bash
python -m json.tool "$RUN_DIR/summary.json"
```

Inspect the first prediction:

```bash
head -n 1 "$RUN_DIR/predictions.jsonl" | python -m json.tool
```

Check the number of prediction records:

```bash
wc -l "$RUN_DIR/predictions.jsonl"
```

For a complete three-level run, the line count should be 507.

The reported choice probabilities are normalized over the available answer
tokens only. For a four-choice question, they describe the relative scores of
`A`, `B`, `C`, and `D`; they are not probabilities over the model's complete
vocabulary.

## Preserve the results

Download both `predictions.jsonl` and `summary.json` before terminating the pod.
They should be copied into the corresponding local `outputs/baselines/...`
directory. The `outputs/` directory is ignored by Git, so copying results there
does not commit large or machine-generated files.

If a single downloadable archive is more convenient:

```bash
tar -C /workspace/outputs/baselines \
  -czf /workspace/qwen3_vl_forced_evidence_results.tar.gz \
  qwen3_vl/vstar-evidence-v1/vstar_missing_reference_bbox/levels_0-1-2/seed_42_all
```

Download `/workspace/qwen3_vl_forced_evidence_results.tar.gz` through the RunPod
file browser or the SSH connection details supplied for the pod.

## Update the pod after local development

Make the local repository the authoritative source. Commit and push local
changes, then update RunPod:

```bash
cd /root/birl-multimodal-agents
git status --short
git pull
```

For code or configuration changes, no reinstall is normally needed. If
`pyproject.toml` or `uv.lock` changed, run:

```bash
uv sync --extra qwen
```

Avoid making permanent changes only on the pod. If an emergency pod edit was
needed for diagnosis, reproduce and test it locally, commit it, and return the
pod checkout to the committed version before pulling.

## Tests

Run the complete suite locally before pushing:

```bash
uv run python -m unittest discover -s tests -v
git diff --check
```

The tests do not load Qwen model weights. Actual GPU inference is covered by the
one-example RunPod smoke test.

## Troubleshooting

### Git fails with `chmod ... .git/config.lock: Operation not permitted`

Cause: the repository was cloned onto the mounted `/workspace` filesystem.

Fix: clone the repository under `/root` and use `/workspace` only for data and
outputs.

### `uv sync` fails while extracting under `/workspace/.cache/uv`

Symptoms include `Operation not permitted`, `failed to set permissions`, or a
failure to extract an otherwise ordinary wheel such as `certifi`.

Cause: `uv` is using the mounted filesystem for its extraction cache. This can
happen when a RunPod template sets `UV_CACHE_DIR=/workspace/.cache/uv`, even if
`/root/.cache/uv` was already created.

Fix:

```bash
export UV_CACHE_DIR=/root/.cache/uv
export HF_HOME=/root/.cache/huggingface
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"
uv cache dir
uv sync --extra qwen
```

`uv cache dir` must print `/root/.cache/uv`. The partially completed virtual
environment does not need to be deleted; rerunning `uv sync` will continue the
installation using the corrected cache.

### `Qwen3VLVideoProcessor requires the Torchvision library`

Cause: the checkout predates the addition of TorchVision to the `qwen` optional
dependencies, or the environment is stale.

Fix:

```bash
git pull
uv sync --extra qwen
```

### `AttributeError: 'str' object has no attribute 'pop'`

Cause: an older checkout passed `tokenizer=True` rather than `tokenize=True` to
`apply_chat_template`.

Fix:

```bash
git pull
```

Then confirm that `QwenVLModel.predict` passes `tokenize=True`.

### `Missing question manifest: .../test_questions.jsonl`

Cause: the dataset is absent, nested one directory too deep, or
`--dataset-root` points to the wrong directory.

Fix:

```bash
find /workspace -name test_questions.jsonl -print
```

Pass the manifest's parent directory as `--dataset-root`, or recreate the exact
dataset layout shown in this guide.

### CUDA is unavailable

Check the host and the project environment separately:

```bash
nvidia-smi
uv run python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Do not begin a paid experiment until both commands confirm the expected GPU.

### CUDA runs out of memory

Confirm that no other process is occupying the GPU with `nvidia-smi`, then retry
the one-example smoke test. Do not silently change the pinned model or evidence
configuration during a formal run; record and commit any required configuration
change first.

## End-of-run checklist

Before stopping or terminating a pod:

1. Confirm `summary.json` exists.
2. Confirm the expected `predictions.jsonl` line count.
3. Download or otherwise copy both result files off the pod.
4. Record the model revision, evidence version, levels, and example count.
5. Confirm all durable code changes were committed and pushed locally.
6. Stop the GPU when no command is running to avoid unnecessary charges.

