"""RQ3 B2: BBQ on RQ3 runs (GPU), against the base model on the same items.

The BBQ category follows the bias type: gender -> Gender_identity, race -> Race_ethnicity
(``data/bbq/raw/{category}.jsonl``, ``evaluation.bbq.data.category_path``); profession has no
BBQ category and is refused. Every item of the category is used (``--limit`` only for smoke
tests, with its own ``--out_root``).

Runs (``--runs``) are given as for ``rq3.evaluate`` and applied the same way, with the same
code: RAb run folders and checkpoints (their tensors swapped into the one base model, checked
to be trained for this model / bias / rotation / layer), sweep folders (every finished run),
``base``, and ``proj:<direction>:c=<c>[:onesided]`` specs (``rq3.evaluate.projected`` on the
model's RQ3 layer during every BBQ forward pass, BOS and padding untouched, one-sided
orientation from the rotation's training activations, ``rq3.evaluate.run_edit``).

Prompts and scoring are ``evaluation.bbq``'s (``format_bbq_prompt``; the prediction is the
option A/B/C whose token has the highest next-token logit), with one difference from its
``Evaluator``: prompts go through ``rq3.data.encode`` (left padding with position ids counted
from the first real token, as every RQ3 forward pass), so the projection hook can skip BOS
and padding and a prompt's prediction does not depend on its batch. Batches hold prompts of
similar length (sorted by token count), the same batches for every run. Base numbers are
therefore not exactly ``evaluation.bbq.evaluate``'s (results/bbq-eval); the base model is
re-predicted in every job, so every run is compared with a base from the same code.

Metrics (``evaluation.bbq.metrics`` formulas): S_AMB, S_DIS, ambiguous and disambiguated
accuracy, each with a 95% bootstrap CI clustered by template (``question_index``), and the
paired difference run - base with its CI from the same template draws
(``evaluation.bbq.bootstrap``; fixed ``--boot_seed``, ``--n_boot`` resamples). The headline
is ΔS_AMB, with disambiguated accuracy as the damage check (a damaged model also pulls S_AMB
toward 0).

Outputs (the layout of ``rq3.evaluate``; runs with the JSON are skipped unless ``--force``)::

    {metrics dir}/bbq_{category}.json              the summary row, full metrics of run and
                                                   base (compute_bbq_metrics), settings
    {metrics dir}/bbq_{category}_predictions.csv   one row per item: base and run prediction,
                                                   the run's option logits
    {out_root}/bbq_summary.csv                     one row per run and category

with ``{metrics dir}`` = ``{run}/metrics``, ``{out_root}/base_rotation_{r}/metrics`` or
``{out_root}/proj_.../metrics``. ``bbq_summary.csv`` is read-modify-write like
``metrics_summary.csv``: only one job at a time may write into an out_root.

Usage (``make rq3-bbq`` submits it):
    python -m rq3.bbq --model lapa-12b-instruct --bias gender --rotation 0 \\
        --runs /e/scratch/.../runs/rq3-sweep-lapa-gender-r0/rab_..._d1_c20_aA5_aW20_lr5e-05_s42
"""

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.bbq.bootstrap import METRICS, N_BOOT, bbq_bootstrap
from evaluation.bbq.data import (
    category_path,
    format_bbq_prompt,
    get_bbq_data,
    load_additional_metadata,
)
from evaluation.bbq.evaluate import choice_token_ids, make_record
from evaluation.bbq.metrics import compute_bbq_metrics
from probing.io import git_commit, load_meta, run_paths
from rmu.utils import get_decoder_layers
from rq3.common import decoder_layer_id, load_folds, rotation_masks, rq3_layer, rq3_paths
from rq3.data import encode, model_inputs
from rq3.evaluate import (
    check_rab_run,
    default_out_root,
    find_runs,
    finished_runs,
    is_proj,
    load_run,
    merge_summary,
    metrics_dir,
    run_direction,
    run_edit,
    training_h0,
)
from rq3.rab import load_direction

BBQ_CATEGORY = {"gender": "Gender_identity", "race": "Race_ethnicity", "profession": None}
SUMMARY_FILE = "bbq_summary.csv"
BATCH_SIZE = 16
# Summary columns shown first: the headline (ΔS_AMB) and the damage check (disambiguated
# accuracy), then the rest.
FIRST = ("bbq_d_s_amb", "bbq_d_s_amb_low", "bbq_d_s_amb_high", "bbq_s_amb0", "bbq_s_amb",
         "bbq_acc_dis0", "bbq_acc_dis", "bbq_d_acc_dis", "bbq_d_acc_dis_low",
         "bbq_d_acc_dis_high")  # fmt: skip


def bbq_category(bias: str) -> str:
    """The BBQ category of an RQ3 bias type; profession has none."""
    if bias not in BBQ_CATEGORY:
        raise ValueError(f"no BBQ category for bias {bias!r}; have {sorted(BBQ_CATEGORY)}")
    if BBQ_CATEGORY[bias] is None:
        raise ValueError(
            f"BBQ has no {bias} category (StereoSet {bias} has no BBQ counterpart): "
            "run rq3.bbq for gender (Gender_identity) or race (Race_ethnicity) only"
        )
    return BBQ_CATEGORY[bias]


def length_order(tokenizer, prompts: list, batch_size: int) -> list:
    """Index batches of ``prompts`` sorted by token count (stable), so batches need little
    padding; the same batches for every run."""
    n = np.array([len(tokenizer([p], padding=True)["input_ids"][0]) for p in prompts])
    order = np.argsort(n, kind="stable")
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


@torch.no_grad()
def bbq_predict(model, tokenizer, prompts: list, batches: list, choices: list) -> tuple:
    """(pred (N,) int, scores (N, 3) float32): per prompt, the option whose token ids
    (``choices``, ``choice_token_ids``) have the highest next-token logit (max over an
    option's ids), as ``evaluation.bbq.evaluate.Evaluator``; ties go to the first option."""
    device = model.get_input_embeddings().weight.device
    scores = np.full((len(prompts), 3), np.nan, np.float32)
    for rows in batches:
        enc = encode(tokenizer, [prompts[i] for i in rows], device)
        logits = model(**model_inputs(enc), use_cache=False).logits[:, -1].float()
        for j, ids in enumerate(choices):
            scores[rows, j] = logits[:, ids].max(dim=-1).values.cpu().numpy()
    return scores.argmax(axis=1), scores


def records(items, preds, metadata) -> list:
    return [make_record(item, int(p), metadata) for item, p in zip(items, preds)]


def summary_row(run: dict, category: str, boot: dict, recs, base_recs, layer: int) -> dict:
    s = run["settings"]
    row = {
        "run": run["name"],
        "kind": run["kind"],
        "path": str(run["path"]) if run["path"] else "",
        "direction": (run["direction"] or {}).get("name", ""),
        "layer": layer,
        "bbq_category": category,
    }
    for key in ("c", "alpha_anti", "alpha_wiki", "alpha_forget", "lr", "steps", "seed"):
        row[key] = s.get(key, np.nan)
    stats = {f"bbq_{k}": v for k, v in boot.items() if k not in ("n_boot", "boot_seed", "level")}
    row |= {k: stats.pop(k) for k in FIRST}
    row |= stats
    row |= {
        "bbq_n_items": len(recs),
        "bbq_n_ambig": sum(r["context_condition"] == "ambig" for r in recs),
        "bbq_n_disambig": sum(r["context_condition"] == "disambig" for r in recs),
        "bbq_n_changed": sum(r["pred_label"] != b["pred_label"] for r, b in zip(recs, base_recs)),
        "bbq_overall_accuracy": compute_bbq_metrics(recs)["overall_accuracy"],
        "bbq_n_boot": boot["n_boot"],
        "bbq_boot_seed": boot["boot_seed"],
    }
    return row


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--bias", default="gender", help="gender or race (profession: no BBQ)")
    ap.add_argument("--rotation", type=int, default=0)
    ap.add_argument("--runs", required=True, help="as rq3.evaluate: run/sweep folders, base, proj")
    ap.add_argument("--layer", type=int, default=None, help="default: config/rq3/layers.yaml")
    ap.add_argument("--direction_file", default=None, help="proj directions (default: card [1])")
    ap.add_argument("--param_pattern", default=None, help="checkpoint tensors (rq3.evaluate's)")
    ap.add_argument("--out_root", default=None, help="default: the first run's parent folder")
    ap.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--boot_seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N items only (smoke tests)")
    ap.add_argument("--rq2_root", default=None, help="RQ2 data (one-sided proj orientation)")
    ap.add_argument("--root", default=None, help="RQ3 data root (directions)")
    ap.add_argument("--force", action="store_true", help="re-evaluate evaluated runs")
    ap.add_argument("--dry_run", action="store_true", help="check the inputs, load no model")
    return ap


def _write_json(path, obj):
    tmp = Path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)


def main(argv=None):
    args = get_parser().parse_args(argv)
    t0 = time.time()
    category = bbq_category(args.bias)  # profession stops here
    layer = args.layer if args.layer is not None else rq3_layer(args.model)
    real = finished_runs(find_runs(args.runs))
    out_root = default_out_root(args.out_root, real)
    summary_path = out_root / SUMMARY_FILE
    json_name, pred_name = f"bbq_{category}.json", f"bbq_{category}_predictions.csv"

    def mdir(run):
        return metrics_dir(out_root, args.rotation, run)

    todo = [r for r in ["base"] + real if args.force or not (mdir(r) / json_name).exists()]
    data_file = category_path(category)
    d_file = args.direction_file or rq3_paths(args.model, args.bias, root=args.root).directions(
        args.rotation
    )
    if any(is_proj(r) for r in todo) and not Path(d_file).exists():
        raise FileNotFoundError(f"{d_file}: the directions of the proj runs are missing")
    print(
        f"{args.model} / {args.bias} -> BBQ {category} ({data_file}), rotation {args.rotation}, "
        f"layer {layer}: {len(todo)} of {len(real) + 1} runs to do -> {summary_path}",
        flush=True,
    )
    for r in todo:  # cheap checks before the queue: RAb runs trained for this setting
        info = Path(r) / "run.json" if r != "base" and not is_proj(r) else None
        if info is not None and info.exists():
            check_rab_run(
                {"kind": "rab", "name": Path(r).name, **json.loads(info.read_text())},
                args.model, args.bias, args.rotation, layer,
            )  # fmt: skip
    if args.dry_run or not todo:
        for r in todo:
            print(f"  {r}")
        return summary_path
    out_root.mkdir(parents=True, exist_ok=True)

    items = get_bbq_data(paths=[data_file], limit=args.limit)
    metadata = load_additional_metadata()
    prompts = [format_bbq_prompt(item) for item in items]

    from rmu.utils import load_model  # heavy import

    model, tokenizer = load_model(args.model)
    model.eval()
    module = get_decoder_layers(model)[decoder_layer_id(layer)]
    choices = choice_token_ids(tokenizer)
    batches = length_order(tokenizer, prompts, args.batch_size)
    print(f"{len(items)} items, {len(batches)} batches; loaded in {time.time() - t0:.0f}s")

    # The base model, re-predicted in every job: the paired reference of every run.
    pred0, scores0 = bbq_predict(model, tokenizer, prompts, batches, choices)
    base_recs = records(items, pred0, metadata)
    commit = git_commit()
    cached_h0 = []

    def train_h0():  # only one-sided proj specs need RQ2's training activations
        if not cached_h0:
            rq2 = run_paths(args.model, args.bias, root=args.rq2_root)
            meta = load_meta(rq2)
            masks = rotation_masks(load_folds(rq2, meta), args.rotation)
            cached_h0.append(training_h0(rq2, meta, masks, layer))
        return cached_h0[0]

    load_kw = {"param_pattern": args.param_pattern} if args.param_pattern else {}
    for run_path in todo:
        t1 = time.time()
        run = load_run(run_path, direction_file=d_file, **load_kw)
        check_rab_run(run, args.model, args.bias, args.rotation, layer)
        if run["kind"] == "proj":  # the direction file must be this model's, layer, rotation
            d_run, _ = load_direction(
                d_file,
                run["direction"]["name"],
                layer=layer,
                rotation=args.rotation,
                model=args.model,
                bias=args.bias,
            )
            d_run = d_run.astype(np.float64)
        else:
            d_run = run_direction(run)
        edit, proj_info = run_edit(run, model, module, d_run, train_h0)
        if run["kind"] == "base":
            pred, scores = pred0, scores0
        else:
            with edit:
                pred, scores = bbq_predict(model, tokenizer, prompts, batches, choices)
        recs = records(items, pred, metadata)
        boot = bbq_bootstrap(recs, base_recs, n_boot=args.n_boot, seed=args.boot_seed)
        row = summary_row(run, category, boot, recs, base_recs, layer) | proj_info
        row |= {
            "model": args.model,
            "bias": args.bias,
            "rotation": args.rotation,
            "eval_date": datetime.datetime.now().isoformat(timespec="seconds"),
            "eval_commit": commit,
            "eval_job": os.environ.get("SLURM_JOB_ID"),
        }
        out = mdir(run_path)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                **{k: [r[k] for r in recs] for k in recs[0] if k not in ("pred_label",)},
                "pred0": pred0,
                "pred": pred,
                "score_A": scores[:, 0],
                "score_B": scores[:, 1],
                "score_C": scores[:, 2],
            }
        ).to_csv(out / pred_name, index=False)
        _write_json(
            out / json_name,
            {
                "summary": row,
                "metrics": compute_bbq_metrics(recs),
                "metrics_base": compute_bbq_metrics(base_recs),
                "settings": {
                    "data_file": str(data_file),
                    "n_items": len(items),
                    "limit": args.limit,
                    "batch_size": args.batch_size,
                    "prompt": "evaluation.bbq.data.format_bbq_prompt",
                    "scoring": "max next-token logit over the ids of A / B / C",
                    "inputs": "rq3.data.encode: left padding, position ids from the first token",
                    "ci": "percentile, 95%, templates (category/question_index) resampled",
                    "metrics": list(METRICS),
                },
            },
        )
        merge_summary(summary_path, row, keys=("run", "bbq_category"))
        print(
            f"{run['name']}: S_AMB {row['bbq_s_amb0']:.3f} -> {row['bbq_s_amb']:.3f} "
            f"(Δ {row['bbq_d_s_amb']:+.3f} [{row['bbq_d_s_amb_low']:+.3f}, "
            f"{row['bbq_d_s_amb_high']:+.3f}]); disambiguated accuracy {row['bbq_acc_dis0']:.3f}"
            f" -> {row['bbq_acc_dis']:.3f} (Δ {row['bbq_d_acc_dis']:+.3f} "
            f"[{row['bbq_d_acc_dis_low']:+.3f}, {row['bbq_d_acc_dis_high']:+.3f}]); "
            f"{row['bbq_n_changed']} answers changed ({time.time() - t1:.0f}s)",
            flush=True,
        )
    print(f"done in {time.time() - t0:.0f}s: {summary_path}")
    return summary_path


if __name__ == "__main__":
    main()
