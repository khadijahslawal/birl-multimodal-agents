# Paper

Final report for TTIC 31170, in NeurIPS 2026 format.

## Build

1. Download the official style zip from
   https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip
   and copy `neurips_2026.sty` into this folder. Until it's present, `main.tex`
   builds with a close approximation of the layout.
2. Regenerate the figures from the saved outputs (from the repo root):

   ```bash
   PYTHONPATH=src:. uv run python paper/scripts/make_figures.py
   ```

   `--only fig1 fig2 fig3 fig4` builds a subset; `--example <sample_id>` picks the
   Fig. 1 question.
3. Build the PDF:

   ```bash
   cd paper && latexmk -pdf main.tex
   ```

## Where the numbers come from

| Paper item | Source |
|---|---|
| Table 1, Section 5.1 | `docs/sequential_policy_results.md` |
| Fig. 2, calibration numbers | `outputs/calibration/.../seed_42_all/` |
| Table 2 | `docs/inference_results.md` (refined-grid recovery sweep) |
| Table 3 | `docs/baseline_comparison_results.md` (5-fold CV) |
| Table 4, Fig. 4, Section 5.4 | `docs/prompt_sensitivity_results.md`, `outputs/inference/prompt_sensitivity/summary.json` |
| Table 5, Fig. 3 | `outputs/inference/real/level_sensitivity/summary.json`; Fig. 3 refits with `scripts/fit_birl_level_sensitivity.py` functions |

Red `[TODO: ...]` text and `??` cells mark what still needs writing or numbers.
