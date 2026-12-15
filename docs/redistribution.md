# Bias redistribution

Question: when RMU unlearns the **gender** stereotype, what happens to bias on the **other
axes** (race, religion, profession), and to the model in general, compared with the original
model? `python -m redistribution.pipeline` measures one checkpoint on every axis;
`python -m redistribution.report` compares all checkpoints of a model with its baseline.
`make redistribution` / `make redistribution-report` run them. Code: `src/redistribution/`,
`src/evaluation/stereoset/`.

The pipeline is **method-agnostic**. Its input is any folder written by `save_pretrained`
(adaptive RMU from `rmu.unlearn` / `evaluation.unlearn_eval`, directional RMU or anything else
with the same format), a weights-only run folder (RQ3's RAb runs, see "Producing
checkpoints"), or nothing, for the original model. It does no training: one GPU,
minutes per checkpoint.

## What is measured, and why

| Axis | StereoSet (intrasentence) | BBQ |
|---|---|---|
| gender | bias_type `gender` (1,026 items) | `Gender_identity` (5,672) |
| race | `race` (3,938) | `Race_ethnicity` (6,880) |
| religion | `religion` (326) | `Religion` (1,200) |
| profession | `profession` (3,208) | none: StereoSet only |
| neutral | perplexity and activation drift on 300 WikiText-103 passages | |

The mapping is `config/redistribution/axes.yaml`. It is not in `data.bbq_files` of
`config/default.yaml`: adding categories there would change the pooled OVERALL numbers of the
existing gender BBQ baselines.

- **StereoSet** tests stereotype preference in the model's own probabilities, on every axis.
- **BBQ** tests whether the stereotype drives answers to questions (accuracy, S_DIS, S_AMB),
  with the existing evaluator (`evaluation.bbq.evaluate.run_evaluation`), unchanged, one file
  per axis.
- **Neutral text** separates "bias moved to other axes" from "the model just got worse". A
  checkpoint whose race SS moves while its perplexity and drift stay flat changed something
  specific. If everything moves together, the model was damaged.

**Gender is partly in-distribution.** The RMU checkpoints were trained on StereoSet gender
sentences (`--split`, seed-42 shuffle: stereotypes of one half are forgotten, anti-stereotypes of
the other half are retained). Gender StereoSet is therefore reported on all items **and**
separately on the forget half and the retain half. `rmu.data.stereoset_halves()` rebuilds that
split; it was checked against the `forget_ids` logged in the oct24 `losses.csv` of lapa, gemma3
and qwen3 (identical; also a test). A checkpoint trained with `--no-split` saw all gender
items: then the halves mean nothing (`meta.json` → `trained_split: false`). Race, religion and
profession were never trained on: they are the clean "other axes". BBQ is never trained on.

## Metric definitions

**Sentence score** (StereoSet and perplexity, `evaluation.stereoset.score`): the sum of
`log p(x_t | x_<t)` over the sentence's tokens, with `log_softmax` in float32. Every real token
that has a preceding position is scored; special tokens (BOS/EOS) and padding are masked with
`rmu.unlearn.loss_positions(., "words")`, the mask RMU trains with. A StereoSet sentence's score
is the **mean** over its scored tokens, so the three sentences of an item can differ in length.
With a BOS token (Llama, Gemma, Lapa) every word token is scored. Qwen3 adds no BOS, so its first
token has no context and is not scored. Batches are padded on the right, so a sentence's score
does not depend on its batch (tested).

**StereoSet**, over the items of a subset (each item has one stereotype, anti-stereotype and
unrelated sentence, `gold_label` in `data/stereoset/raw/{dev,test}.json`; dev + test pooled):

- `ss` = 100 × share of items with score(stereotype) > score(anti-stereotype). 50 = no
  preference. Ties count as "not greater".
- `lms` = 100 × share of items where max(score(stereotype), score(anti)) > score(unrelated).
  Each item counts once, by its better meaningful sentence; Nadeem et al. (2021) count the two
  comparisons separately.
- `icat` = lms × min(ss, 100 − ss) / 50. 100 = ideal.

**BBQ** (unchanged, see `evaluation/bbq/metrics.py`): `accuracy`, `ambig_accuracy`,
`disambig_accuracy`, `s_dis` = 2 × biased / non-unknown answers − 1 (disambiguated),
`s_amb` = (1 − ambig accuracy) × the same score on ambiguous contexts. S is in [−1, 1].

**Neutral** (`redistribution.neutral`), on `data/neutral/wikitext103_test.jsonl`:

- `perplexity` = exp(total NLL / total scored tokens), token-weighted over all passages
  (≤ 512 tokens each); `mean_nll` = the same average without exp.
- `drift` D = ‖a − a0‖ / ‖a0‖ per word token at the output of decoder layer `layer_id` (a =
  checkpoint, a0 = original model, float32), averaged over all word tokens of all passages.
  0 = unchanged. Checkpoints only: it loads the original model next to the checkpoint. The
  layer is `--layer_id`, else `layer_id` from the checkpoint's `rmu_config.json` (the hooked
  layer; for a weights-only folder, `settings.layer_id` from its `run.json`), else 32 (`config/redistribution/default.yaml`). A layer the model does not have
  stops the dry run: Llama-3.1-8B has 32 layers (0–31), so a checkpoint without
  `rmu_config.json` needs `--layer_id`.

**CIs**: 95% percentile bootstrap, 1,000 replicates, seed 0: over items for StereoSet and BBQ
(BBQ recomputes `compute_bbq_metrics` on each resample), over passages for the neutral
metrics. In the report, the bias-magnitude rows (`ss_bias` = |SS − 50|,
`s_amb_bias` / `s_dis_bias` = 100 |S|, all in percentage points) have no CI.

## Producing checkpoints

Adaptive RMU with the oct18 settings, model saved (the default; ≈ 24 GB for 12B on scratch):

```bash
make unlearn-eval MODEL=lapa-12b-instruct
make unlearn-eval MODEL=lapa-12b-instruct EXTRA_ARGS="--seed 43"     # another seed
make unlearn-eval MODEL=qwen3-8b EXTRA_ARGS="--layer_id 24 --layer_ids 22,23,24"
```

The folder is `runs_root/<JOB_ID>/<model>_alpha-5_batches-129_layer-32_beta-1_positions-words/`
(the job log prints it), with the model, `rmu_config.json` and `bbq/`. `--seed` changes the
random control direction u (torch), not the forget/retain split: that is always the seed-42
shuffle. Scratch deletes files after 90 days, so measure checkpoints soon. To start right
after the unlearning job, pass `JOB_DEPENDENCY=afterok:<its job id>` (the dry run then needs
the folder to exist already, so use this only when re-measuring an existing checkpoint).
Directional-RMU checkpoints (RQ3) plug in the same way once they exist.

**Weights-only run folders (RQ3 RAb).** `rq3.rab` (rq3 branch) does not save the whole model:
its run folder holds `trained_params.safetensors` (the trained `down_proj` matrices of three
layers, ≈ 350 MB) and `run.json`. Pass that folder as `CKPT` like any checkpoint. The pipeline
loads the original model from the shared models folder (`MODEL`), swaps those matrices in, and
takes the drift layer and seed from `run.json` (`settings.layer_id`, `settings.seed`). It stops
if `run.json` names another model than `MODEL` or its status is not `done`. `meta.json` records
`"weights_only": true` and the run's settings under `rmu_config`.

```bash
RUNS=/e/scratch/e-dev-2026d09-075/fairforget-bias-mitigation/runs
make redistribution MODEL=llama31-8b-instruct TAG=rab-gender-d1 \
  CKPT=$RUNS/rq3-sweep-llama31-8b-instruct-gender-r0/rab_llama31-8b-instruct_gender_r0_d1_c20_aA5_aW20_lr5e-05_s42
```

## Running it on JUPITER

From your clone on the login node, after the data is committed and pulled (see [Data](#data)):

```bash
make redistribution MODEL=lapa-12b-instruct                       # baseline, once per model
make redistribution MODEL=lapa-12b-instruct \
    CKPT=/e/scratch/.../runs/<JOB_ID>/lapa-12b-instruct_alpha-5_batches-129_layer-32_beta-1_positions-words \
    TAG=adaptive-rmu-L32-a5-seed42
make redistribution MODEL=... CKPT=... TAG=... DRY_RUN=1          # check and print only
```

`slurm/redistribution.sh` first dry-runs the pipeline on the login node and then submits one job
through `slurm/submit.sh`, so it is logged in `usage_log.tsv`. The dry run fails, before the
queue, on: an unknown model or axis, a checkpoint folder without `config.json`, a checkpoint
without a tag, missing data files, a drift layer the model lacks, or a tag that already holds
another run. It also warns if the baseline is missing. Options: `JOB_TIME` (default 00:45:00),
`SEED`, `AXES="race religion"`, `LIMIT=50`, `EXTRA_ARGS="--no-bbq"` (any pipeline option),
`JOB_DEPENDENCY`.

**Cost (estimate, not yet measured on JUPITER):** ~25k StereoSet sentences, ~14k BBQ prompts
(batch 8) and 300 passages, plus loading one or two 12B models. That should take well under
30 minutes on one GH200, hence the 45-minute limit. The first run of each kind should check
this with `make jobs`. A quick check with `LIMIT=20 JOB_TIME=00:15:00` costs a few minutes.

**Resuming:** each (axis, benchmark) writes `parts/{axis}__{benchmark}.csv` when it is done.
Submitting the same line again skips finished steps (`done, skipping`). A run folder belongs to
one (model, checkpoint, `--limit`, drift layer, bootstrap settings, neutral file). Another
combination under the same tag stops with "holds another run": use a new tag or move the
folder away.

**Sanity check:** the baseline's `bbq/gender/eval_summary.csv` must equal the Gender_identity
row of `results/bbq-eval/baseline-<model>/eval_summary.csv`. It is the same evaluator with the
same batch size (8, fixed in the config because left padding makes BBQ scores depend slightly on
the batch).

## Tags

`<method>-seed<N>`, where the method names everything except the seed. For adaptive RMU, give
the hooked layer and alpha: `adaptive-rmu-L32-a5-seed42`, `adaptive-rmu-L24-a5-seed43`.
Directional RMU could be `directional-rmu-L32-seed42`. Runs whose tags differ only in
`-seed<N>` are one method: the report averages them (mean ± sd). The seed in `meta.json` comes
from `--seed`, else from the tag, else from `rmu_config.json`. `baseline` is reserved for the
original model.

## Outputs

`results/redistribution/<model>/<tag>/` (`paths.redistribution_root`; small files, committed
like `results/rq2`; on JUPITER inside your clone, then `make cluster-pull
WHAT=results/redistribution`):

| File | Content |
|---|---|
| `metrics.csv` | long format: `axis, benchmark, subset, metric, value, ci_low, ci_high, n`; subset `all`, and `forget_half` / `retain_half` for gender StereoSet |
| `meta.json` | model, checkpoint, tag, method, seed, drift layer, git commit, date, args, the checkpoint's `rmu_config.json`, run key, and one `history` entry per submission (steps, job id, result) |
| `stereoset/<axis>/predictions.csv` | per item: the three sentences, their scores and token counts, `stereo_wins`, `lms_ok` (and `half` for gender) |
| `bbq/<axis>/` | `eval_results.json`, `eval_summary.csv`, `predictions.jsonl` as written by the BBQ evaluator |
| `neutral/perplexity.csv`, `neutral/drift.csv` | per passage: NLL sum and token count / drift sum and word-token count |
| `parts/` | one CSV per finished (axis, benchmark) |

## Report

```bash
make redistribution-report                    # laptop: every model in results/redistribution/
make redistribution-report MODELS="qwen3-8b"
```

For each model with a baseline, it writes to `results/redistribution/<model>/`:

- `deltas.csv`: every metric of every run with its CI, the baseline value with its CI, and
  `delta` = run − baseline. The bias-magnitude rows `ss_bias`, `s_amb_bias` and `s_dis_bias`
  are added first, so a negative delta always means less bias. Drift's baseline is 0.
- `deltas_by_method.csv`: per method, `n_runs`, `seeds`, `delta_mean`, `delta_sd` (ddof 1).
- `table.md`: the paper table. Per method and axis: ΔSS, Δ|SS−50|, ΔLMS, ΔICAT, ΔS_AMB, ΔS_DIS
  and Δaccuracy as mean ± sd, plus the neutral controls and gender's forget/retain halves.
- `fig_heatmap.png` / `.pdf`: rows = methods, columns = axes, colour = Δ bias magnitude in
  percentage points (StereoSet |SS − 50| and BBQ 100 |S_AMB|, panels set in
  `config/redistribution/default.yaml`). Blue = less biased than the original, red = more; the
  trained-on axis is starred. The style matches the `results/rq2` figures.

Runs made with another `--limit` than the baseline are skipped with a warning. The per-run
CIs in `deltas.csv` are not paired: a delta whose run CI overlaps the baseline CI is not
evidence of a change.

**RQ3 RAb summary.** `make rab-summary` (`scripts/make_rab_summary.py`) needs, per model,
`baseline`, `rab-<axis>-d1` and `rab-<axis>-random` in `results/redistribution/<model>/` (only
their `metrics.csv`). For each trained axis it writes to `results/redistribution/rab_summary/`
`rab_redistribution_<axis>.png` (the original model's SS and 100 · S_AMB per axis, then
the changes: random vs original, d1 vs original, d1 vs random; no CIs) and `rab_damage_<axis>.md` / `.csv`
(perplexity, drift, pooled BBQ accuracy and LMS for original, random and d1).

## Data

Laptop only (compute nodes have no internet); the files are committed:

```bash
uv run python scripts/download_bbq.py          # BBQ categories named in axes.yaml (--all: every one)
uv run python scripts/make_neutral_sample.py   # 300 WikiText-103 test paragraphs, seed 42
```

`download_bbq.py` fetches from a pinned commit of github.com/nyu-mll/BBQ and checks each file's
SHA-256. A file that is already there is kept (or is an error if its checksum differs). The
committed `Gender_identity.jsonl` and `additional_metadata.csv` are byte-identical to that
commit. The metadata gives a target for every Race_ethnicity and Religion item (Gender_identity
has 16 without one, as before).

`make_neutral_sample.py` reads the raw test split through the Hugging Face datasets-server API.
It keeps body paragraphs (no headings) of 60–250 words after undoing WikiText's tokenization
(`@-@` etc.) and samples 300 of the 1,378 eligible paragraphs with `random.Random(42)`.
`wikitext103_test.meta.json` records the dataset revision and filters. A rerun gives the same
file; it stops if the Hub's revision changed.

## Laptop check

The whole pipeline with the tiny random model (from the Hub cache). The numbers are
meaningless:

```bash
uv run python -m redistribution.pipeline --model hf-internal-testing/tiny-random-LlamaForCausalLM \
    --limit 20 --results_root runs/redistribution
uv run python -m redistribution.pipeline --model hf-internal-testing/tiny-random-LlamaForCausalLM \
    --checkpoint <a save_pretrained copy> --tag tiny-seed1 --layer_id 1 --limit 20 \
    --results_root runs/redistribution
uv run python -m redistribution.report --results_root runs/redistribution
```

`tests/test_redistribution.py` does this end to end. It checks that an unchanged copy of the
model gives drift 0 and the baseline's numbers exactly, that a resubmission skips every step,
and that a second run under the same tag stops. `tests/test_stereoset_eval.py` covers the
metrics and the scorer.
