# RQ1: the RMU edit is not selective, for every StereoSet category

The short paper showed on Lapa-12B / gender that adaptive RMU changes the forget (stereotype)
and retain (anti-stereotype) activations by the same amount: they shrink and rotate together.
RQ1 repeats those experiments on **gender, profession and race** (religion is left out), first
on Lapa, then on the other models.

All runs use the oct18 adaptive RMU settings: `--loss_positions words --beta 1 --lr 5e-4
--alpha 5`, trained `mlp.down_proj.weight` in layers L-2..L, batch size 4, seed 42, **all
batches** of the category, no saved model.

| Category | Items | Steps, paired (`--no-split`) | Steps, split |
|---|---|---|---|
| gender | 1026 | 257 | 129 |
| profession | 3208 | 802 | 401 |
| race | 3938 | 985 | 493 |

## Sub-tasks → outputs

Everything for one model and category lands in `<paths.runs_root>/rq1/<model>/<bias>/` (scratch).

| Sub-task | Produced by | File |
|---|---|---|
| activation check (BOS ≈ 27× word norm on Lapa layer 7) | `--stage single` | `activation/activation_norms.csv` (every layer); also `frozen_*_norm` in each `losses.csv` |
| layer 7, paired data | `--stage single` | `l7-paired/losses.csv` |
| layer 7, split data | `--stage single` | `l7-split/losses.csv` |
| layer 32, split data | `--stage single` | `l32-split/losses.csv` |
| measured vs predicted optimum k* = α/(1+α) | `scripts/rq1_report.py` | `rq1_runs.csv` (`forget_k`, `retain_k`, `predicted_k`) |
| layer sweep | `--stage sweep` | `sweep/sweep.csv`, `sweep/layer-XX/losses.csv` |
| shrinkage–rotation split from the sweep | `scripts/rq1_report.py` | `rq1_sweep.csv`, `rq1_best_layers.csv`, `<bias>/sweep/sweep.png` |

Layers 7 and 32 are Lapa's (relative depth 7/48 and 32/48). For other models `rmu.rq1` picks
the same relative depth (e.g. 5 and 24 of Qwen3-8B's 36 layers); `--low` / `--high` override.
The folder names follow: `l<LOW>-paired`, `l<LOW>-split`, `l<HIGH>-split`.

## Running it (JUPITER login node)

```bash
make rq1 MODEL=lapa-12b-instruct BIAS=gender DRY_RUN=1   # prints the plan, submits nothing
make rq1 MODEL=lapa-12b-instruct BIAS=gender             # single job + sweep job, side by side
make rq1 MODEL=lapa-12b-instruct BIAS=race STAGE=sweep SWEEP_PIECES=3   # long sweep: 3 jobs in a row
make rq1 MODEL=lapa-12b-instruct BIAS=race EXTRA_ARGS="--max_num_batches 5" STAGE=single  # quick test
```

Finished parts are skipped (complete `losses.csv`, existing `activation_norms.csv`, layers
already in `sweep.csv`), so a job cut off by its time limit is continued by submitting the same
line again. A quick test with `--max_num_batches N` goes to `<bias>_test-batches-N/`, not into
the real folders.
Defaults: `SINGLE_TIME=06:00:00`, `SWEEP_TIME=12:00:00` per piece; race and profession have
about 4× and 3× gender's steps.

Without Make: `python -m rmu.rq1 --model_name_or_path <model> --bias <bias> --stage single|sweep`.

## Gender first: the new code must reproduce the oct18 runs

Runs 03/04/05 and the 06 sweep used exactly these settings, and training is deterministic, so
the gender rerun has to give the same numbers. Run gender first, then compare
(`results/rq1/...` after `make cluster-pull`, or the scratch paths directly):

```bash
R=<paths.runs_root>/rq1/lapa-12b-instruct/gender
python scripts/rq1_compare_logs.py \
    results/adaptive-rmu-oct18/03/03logs.csv $R/l7-paired/losses.csv \
    results/adaptive-rmu-oct18/04/04logs.csv $R/l7-split/losses.csv \
    results/adaptive-rmu-oct18/05/05logs.csv $R/l32-split/losses.csv \
    results/layer-sweep-adap-rmu-oct18/06/sweep.csv $R/sweep/sweep.csv
```

It checks the step count, `forget_ids` at every step, and every shared numeric column
(relative difference ≤ `--rtol`, default 1e-6). Submit profession and race only after
`ALL PASS`. The batches themselves are already checked offline by
`tests/test_rq1_data.py::test_gender_batches_reproduce_the_oct18_runs`.

## Report

Copy the CSVs into `results/rq1/<model>/<bias>/` (same layout; the `layer-XX/` folders of the
sweep are optional), then:

```bash
uv run python scripts/rq1_report.py            # --root results/rq1 --last 30
```

| Output | Content |
|---|---|
| `rq1_activation.csv` | word vs BOS norm and their ratio per layer and category |
| `rq1_runs.csv` | per single-layer run, last 30 steps: forget/retain k and cos(a, u), corr of the two cos(a, u) curves, share of steps where forget rotated further, median cosine-to-original gap, relative drop, shrinkage (1-k²)/2, rotation k·cosθ, rotation share, predicted k* |
| `rq1_sweep.csv`, `rq1_best_layers.csv` | the sweep with rotation share; layers with the largest rotation term, rotation share and drop |
| `rq1_summary.md` | all tables |
| `fig_selectivity.png` | forget vs retain k (dashed: α/(1+α)) and cos(a, u), per run and category |

Not selective means: forget and retain k and cos(a, u) nearly equal, forget ahead in about half
of the steps, cosine-to-original gap ≈ 0. On the oct18 gender logs the report gives the
notebooks' numbers (e.g. layer 7 paired: k 0.825 / 0.845, cos(a, u) 0.131 / 0.127; layer 32
split: rotation share 0.556; sweep: largest rotation term at layer 44).
