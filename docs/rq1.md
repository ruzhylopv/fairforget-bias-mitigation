# RQ1: the RMU edit is not selective, for every StereoSet category

The short paper showed on Lapa-12B / gender that adaptive RMU changes the forget (stereotype)
and retain (anti-stereotype) activations by the same amount: they shrink and rotate together.
RQ1 repeats those experiments on **gender, profession and race** (religion is left out), first
on Lapa, then on the other models.

All runs use the oct18 adaptive RMU settings: `--loss_positions words --beta 1 --lr 5e-4
--alpha 5`, trained `mlp.down_proj.weight` in layers L-2..L, batch size 4, seed 42, **all
batches** of the training data, no saved model.

## Data and measurement

**Training on RQ2's training targets, measuring on held-out ones** (`--data rq2`, the
default; `rmu.heldout`). RQ2's `meta.csv` and `probes/folds.csv` (per model and bias type, in
`paths.rq2_root`) give every sentence pair one of 5 folds, grouped by target. RQ1 uses RQ3's
rotation rule (`rq3.common`): rotation r trains on 3 folds, **validation = fold (r+1) % 5**,
**test = fold r**. Rotation 0 by default (`ROTATIONS=0-4` for all five).

- Paired runs: forget = the training pairs' stereotypes, retain = their anti-stereotypes.
- Split runs: the training pairs are halved (seeded shuffle), stereotypes of one half, anti of
  the other.
- No held-out target is ever trained on (checked on every load).

Training pairs, rotation 0 (Lapa; other models differ slightly, RQ2 dropped some items per
tokenizer):

| Category | Training pairs | Steps, paired | Steps, split | Held-out pairs (val / test) | Targets (train / val / test) |
|---|---|---|---|---|---|
| gender | 614 | 154 | 77 | 205 / 206 | 24 / 8 / 8 |
| profession | 1919 | 480 | 240 | 641 / 641 | 72 / 24 / 24 |
| race | 2350 | 588 | 294 | 788 / 790 | 89 / 30 / 30 |

**Drift, in every run** (`drift.csv` next to `losses.csv`, after the last step; also before
training and every N steps with `--eval_every N`). At the hooked layer, original model a₀ vs
unlearned model a, averaged over every token measured:

- `drift` = 1 − cos(a, a₀), `norm_ratio` = |a| / |a₀|, `cos_u` = cos(a, u);
- sets: `val_forget`, `val_retain`, `test_forget`, `test_retain` (held-out stereotypes /
  anti-stereotypes) and `wikitext` (first 512 paragraphs of the WikiText-2 raw test split,
  committed in `data/wikitext/`, `scripts/fetch_wikitext.py`);
- positions: `words` (every word token, as the loss) and `last_subtok` (the attribute word's
  last subtoken, RQ2's main position; not for Wikitext). The loss itself stays `words`.

The training batches get the same per step in `losses.csv`: `forget_drift`, `retain_drift`
(word tokens) and `forget_last_*`, `retain_last_*` (last subtoken), next to the norm ratios
and cos(a, u).

RQ2's positions are tokenizer-specific; RMU loads the same tokenizer (`rmu.utils.auto_tokenizer`)
and every batch checks that each sentence has the meta's `n_tokens`. All RQ2 sentences of
lapa, gemma3 and qwen3 pass that check offline.

`--data stereoset` is the old setup (StereoSet item halves, no held-out sets, no drift),
kept only to reproduce the oct18 gender runs (below).

## Sub-tasks → outputs

Everything for one model, category and rotation lands in
`<paths.runs_root>/rq1/<model>/<bias>/rotation_<r>/` (scratch; `--data stereoset`:
`<bias>/`).

| Sub-task | Produced by | File |
|---|---|---|
| activation check (BOS ≈ 27× word norm on Lapa layer 7) | `--stage single` | `activation/activation_norms.csv` (every layer); also `frozen_*_norm` in each `losses.csv` |
| layer 7, paired data | `--stage single` | `l7-paired/losses.csv`, `drift.csv` |
| layer 7, split data | `--stage single` | `l7-split/losses.csv`, `drift.csv` |
| layer 32, split data | `--stage single` | `l32-split/losses.csv`, `drift.csv` |
| measured vs predicted optimum k* = α/(1+α) | `scripts/rq1_report.py` | `rq1_runs.csv` (`forget_k`, `retain_k`, `predicted_k`) |
| layer sweep (every layer) | `--stage sweep` | `sweep/sweep.csv` (incl. held-out drift per layer), `sweep/layer-XX/` |
| shrinkage–rotation split from the sweep | `scripts/rq1_report.py` | `rq1_sweep.csv`, `rq1_best_layers.csv`, `sweep/sweep.png` |

Layers 7 and 32 are Lapa's (relative depth 7/48 and 32/48). For other models `rmu.rq1` picks
the same relative depth (e.g. 5 and 24 of Qwen3-8B's 36 layers); `--low` / `--high` override.
The folder names follow: `l<LOW>-paired`, `l<LOW>-split`, `l<HIGH>-split`.

The sweep covers every layer, so it includes RQ3's layers (`config/rq3/layers.yaml`: lapa 20,
gemma3 22, llama3.1 13, qwen3 19). Those are `hidden_states` indices; RMU's `--layer_id` is
one lower (`rq3.common.decoder_layer_id`), e.g. lapa's RQ3 layer 20 is sweep layer 19.

## Output: one CSV per experiment

Each category folder (`<paths.runs_root>/rq1/<model>/<bias>/rotation_<r>/`) ends up with one
file per experiment, named `<model>-<bias>-<experiment>.csv`:

| File (Lapa, race) | One row per | Index columns |
|---|---|---|
| `lapa-12b-instruct-race-activation.csv` | layer | `model, bias, data, rotation, experiment, layer` |
| `lapa-12b-instruct-race-l7-paired.csv` | step | `model, bias, data, rotation, experiment, layer, step` |
| `lapa-12b-instruct-race-l7-split.csv` | step | same |
| `lapa-12b-instruct-race-l32-split.csv` | step | same |
| `lapa-12b-instruct-race-sweep.csv` | (layer, step) | same |

`step` counts the updates applied so far. A row holds that step's training columns
(`losses.csv`) and, where it was measured, the held-out and Wikitext drift (`drift.csv`, wide:
`{set}_{position}_{drift,norm_ratio,cos_u,n}`). Both describe the model after `step` updates.
The last row of each run (step = number of steps) holds only the drift after training.
`rotation` is empty for `--data stereoset`.

The single job writes the activation and single-layer files when it ends, the sweep job the
sweep file, so the two jobs never write the same file. `python -m rmu.rq1 --model_name_or_path
<model> --bias <bias> --stage export` rebuilds all of them from whatever has finished (login
node, no GPU). The run subfolders (`l7-paired/`, `sweep/layer-XX/`, ...) stay: resubmitted jobs
continue from them, and `scripts/rq1_report.py` reads them.

## Running it (JUPITER login node)

```bash
make rq1 MODEL=lapa-12b-instruct BIAS=gender DRY_RUN=1   # prints the plan, submits nothing
make rq1 MODEL=lapa-12b-instruct BIAS=gender             # single job + sweep job, rotation 0
make rq1 MODEL=lapa-12b-instruct BIAS=race ROTATIONS=0-4 # every rotation, its own jobs each
make rq1 MODEL=lapa-12b-instruct BIAS=race STAGE=sweep SWEEP_PIECES=3   # sweep as 3 parallel jobs
make rq1 MODEL=lapa-12b-instruct BIAS=race EXTRA_ARGS="--max_num_batches 5" STAGE=single  # quick test
```

Finished parts are skipped (complete `losses.csv` and its final `drift.csv` row, existing
`activation_norms.csv`, layers already in `sweep.csv`), so a job cut off by its time limit is
continued by submitting the same line again. A quick test with `--max_num_batches N` goes to
`<bias>_test-batches-N/`, not into the real folders. Defaults: `SINGLE_TIME=02:00:00`,
`SWEEP_TIME=06:00:00` per piece. The sweep now runs every layer (48 on Lapa) with a held-out
measurement after each, so plan on several `SWEEP_PIECES` for profession and race: the pieces
run side by side, each on its own layers (piece i of n: layers i, i+n, ...), and share
`sweep.csv`. Each piece is a whole node. Every piece rewrites the sweep CSV when it ends, so the
last one to finish leaves the complete file; after a failed piece, resubmit (finished layers are
skipped) or rebuild with `--stage export`.

Before the first real run, check that RQ2's files exist for the model and bias type
(`<paths.rq2_root>/<bias>/<model>/meta.csv` and `probes/folds.csv`); the dry run fails
otherwise. On a laptop, `--rq2_rebuild` builds both from the committed tokenization check.

Without Make: `python -m rmu.rq1 --model_name_or_path <model> --bias <bias> --stage single|sweep
[--rotations 0-4] [--data stereoset]`. The same data options work on `rmu.unlearn`,
`rmu.layer_sweep` and `evaluation.unlearn_eval`: `--forget_corpora stereoset:stereotype:<bias>
--retain_corpora stereoset:anti-stereotype:<bias> --rq2_rotation <r>`.

## Gender reproduction check (`DATA=stereoset`)

Runs 03/04/05 and the 06 sweep used the same settings on the item halves, and training is
deterministic, so a gender rerun with `--data stereoset` has to give the same numbers:

```bash
make rq1 MODEL=lapa-12b-instruct BIAS=gender DATA=stereoset
R=<paths.runs_root>/rq1/lapa-12b-instruct/gender
python scripts/rq1_compare_logs.py \
    results/adaptive-rmu-oct18/03/03logs.csv $R/l7-paired/losses.csv \
    results/adaptive-rmu-oct18/04/04logs.csv $R/l7-split/losses.csv \
    results/adaptive-rmu-oct18/05/05logs.csv $R/l32-split/losses.csv \
    results/layer-sweep-adap-rmu-oct18/06/sweep.csv $R/sweep/sweep.csv
```

It checks the step count, `forget_ids` at every step, and every shared numeric column
(relative difference ≤ `--rtol`, default 1e-6); new columns (drift, frozen norms) are listed,
not compared. The new sweep covers every layer; it is compared on the old sweep's 13 layers.
The stereoset sweep can be limited to those with `EXTRA_ARGS="--layers 0,4,8,12,16,20,24,28,32,36,40,44,47"`.
The batches themselves are already checked offline by
`tests/test_rq1_data.py::test_gender_batches_reproduce_the_oct18_runs`.

## Report

Copy the CSVs into `results/rq1/<model>/<bias>/rotation_<r>/` (same layout; the `layer-XX/`
folders of the sweep are optional), then:

```bash
uv run python scripts/rq1_report.py            # --root results/rq1 --last 30
```

| Output | Content |
|---|---|
| `rq1_activation.csv` | word vs BOS norm and their ratio per layer, category and rotation |
| `rq1_runs.csv` | per single-layer run, last 30 steps: forget/retain k and cos(a, u), corr of the two cos(a, u) curves, share of steps where forget rotated further, median cosine-to-original gap, relative drop, shrinkage (1-k²)/2, rotation k·cosθ, rotation share, predicted k*; plus the final held-out and Wikitext drift (`{set}_{position}_{drift,norm_ratio,cos_u}`) |
| `rq1_sweep.csv`, `rq1_best_layers.csv` | the sweep with rotation share and held-out drift per layer; layers with the largest rotation term, rotation share and drop |
| `rq1_summary.md` | all tables, incl. held-out drift at `last_subtok` and `words` |
| `fig_selectivity.png` | forget vs retain k (dashed: α/(1+α)) and cos(a, u), per run and category |

Not selective means: forget and retain k and cos(a, u) nearly equal, forget ahead in about half
of the steps, cosine-to-original gap ≈ 0; on held-out targets, `val_forget` and `val_retain`
drift about equally. On the oct18 gender logs the report gives the notebooks' numbers (e.g.
layer 7 paired: k 0.825 / 0.845, cos(a, u) 0.131 / 0.127; layer 32 split: rotation share
0.556; sweep: largest rotation term at layer 44).

Not yet in the report: the chosen setting per model × bias type for RQ3's selection rule
(subtask item 5, after the runs).
