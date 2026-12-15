# UCU final defense: poster, slide figures, formulas

Materials for the AI course defense (16 Dec 2026) of *One Word Apart: Can Representation Unlearning Separate Stereotypes from Anti-Stereotypes?*

## Layout

| Folder | What is in it |
|---|---|
| `poster/` | A2 poster: `poster.tex`, compiled `poster.pdf`, method diagram (`diagram/method.tex`), UCU/FAS logo, figure PDFs in `figs/` |
| `figures/poster/` | Figures used on the poster (PDF + PNG) |
| `figures/slides/` | Figures used on the slides (PNG) |
| `formulas/` | Formula images for the slides (PNG) and their LaTeX sources |
| `scripts/` | One Python script per figure |
| `data/` | `rq1_llama_drift_by_layer.csv`, copied from the `rq1-results` branch so RQ1 plots build here |

## Figures

| Figure | Script | Data | Used on |
|---|---|---|---|
| `data_bar` | `data_bar.py` | numbers inside the script (pairs per split) | poster, Data |
| `rq1_drift_gender` | `rq1_drift_gender.py` | `data/rq1_llama_drift_by_layer.csv` | poster, RMU block |
| `rq1_drift_llama` | `rq1_drift.py` | `data/rq1_llama_drift_by_layer.csv` | not used (all bias types) |
| `rq2_depth_llama` | `rq2_depth.py` | `results/rq2/all_runs.csv` | poster, probing block |
| `rq3_edit_llama` | `rq3_edit.py` | `results/rq3/pooled/edits.csv` | poster, edit block |
| `rq2_grid` | `rq2_grid.py` | `results/rq2/all_runs.csv` | slide 4, probing by layer |
| `rq3_dumbbell` | `rq3_dumbbell.py` | `results/rq3/pooled/brackets.csv` | slide 5, inference edit vs random of the same size |
| `rq3_grid` | `rq3_grid.py` | `results/rq3/pooled/edits.csv` | earlier version of slide 5 |

## Formulas

| Image | Source | Content |
|---|---|---|
| `rmu_loss.png` | `rmu_loss.tex` | adaptive RMU loss, α highlighted |
| `rmu_optimum.png` | `rmu_optimum.tex` | optimum as a weighted average |
| `probes.png` | `probes.tex` | activation, log-prob, layer-0 probes and shuffled-label control |
| `edit_rab.png` | `edit_rab.tex` | inference edit and RAb training loss |

Build one: `pdflatex rmu_loss.tex`, then convert the PDF to PNG (e.g. `pdftoppm -png -r 300 rmu_loss.pdf rmu_loss`).

## Rebuild

```bash
bash ucu-final-defense/make_figures.sh          # all figures; copies poster PDFs into poster/figs/
cd ucu-final-defense/poster && xelatex poster.tex   # XeLaTeX, needs Fira Sans and tikzposter
```

The scripts need `pandas` and `matplotlib`. They use Fira Sans when it is installed.
