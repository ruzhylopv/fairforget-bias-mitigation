"""Bias redistribution: measure one checkpoint (or the original model) on every bias axis.

Method-agnostic: the input is any Hugging Face folder written by ``save_pretrained`` (e.g. by
rmu.unlearn or evaluation.unlearn_eval), a weights-only run folder (``trained_params.safetensors``
+ ``run.json``, written by rq3.rab: the original model with those weights swapped in, drift
layer and seed from run.json), or nothing for the original model (the baseline, tag
``baseline``, computed once per model and reused). No training; one GPU, minutes.

Steps, one per (axis, benchmark), in this order::

    {axis} stereoset   SS / LMS / ICAT (evaluation.stereoset); the trained-on axis (gender)
                       also on its forget half and retain half
    {axis} bbq         accuracy, S_DIS, S_AMB (evaluation.bbq) for axes with a BBQ category
    neutral perplexity perplexity of the model on the WikiText-103 sample
    neutral drift      activation drift vs the original model (checkpoints only; loads the
                       original model next to the checkpoint)

A finished step writes ``parts/{axis}__{benchmark}.csv`` and is skipped when the same command
runs again ("done, skipping"), so an interrupted job is continued by resubmitting it. A run
folder belongs to one (model, checkpoint, limit, layer, bootstrap, neutral file): another one
under the same tag stops the pipeline instead of mixing results.

Usage::

    python -m redistribution.pipeline --model qwen3-8b                       # baseline
    python -m redistribution.pipeline --model qwen3-8b --checkpoint PATH \\
        --tag adaptive-rmu-L24-a5-seed42 [--axes race religion] [--limit 50] [--dry_run]
    make redistribution MODEL=qwen3-8b CKPT=PATH TAG=...                    # as a Slurm job
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from redistribution.config import (
    METRIC_COLUMNS,
    NEUTRAL,
    TRAINED_PARAMS,
    bbq_file,
    find_rmu_config,
    find_weights_only_run,
    load_axes,
    method_of,
    pipeline_config,
    run_dir,
    seed_of,
)
from rmu.config import load_config, repo_path, resolve_model


class Stop(Exception):
    """The run cannot start or continue; the message says why and what to do."""


@dataclass(frozen=True)
class Step:
    axis: str
    benchmark: str

    @property
    def name(self) -> str:
        return f"{self.axis} {self.benchmark}"

    @property
    def part(self) -> str:
        return f"{self.axis}__{self.benchmark}.csv"


# --------------------------------------------------------------------------- arguments


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="short name from config/default.yaml")
    ap.add_argument(
        "--checkpoint",
        default=None,
        help="save_pretrained folder or weights-only run folder; omit for the baseline",
    )
    ap.add_argument(
        "--tag", default=None, help="run name, e.g. adaptive-rmu-L32-a5-seed42 (see the docs)"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=None,
        help="training seed of the checkpoint (meta only); "
        "default: from the tag's -seed<N>, else rmu_config.json",
    )
    ap.add_argument("--axes", nargs="+", default=None, help="default: all in axes.yaml")
    ap.add_argument("--limit", type=int, default=None, help="first N items/passages per step")
    ap.add_argument(
        "--layer_id",
        type=int,
        default=None,
        help="drift layer (default: "
        "rmu_config.json's layer_id, else layer_id of the pipeline config)",
    )
    ap.add_argument("--no-bbq", dest="bbq", action="store_false")
    ap.add_argument("--no-stereoset", dest="stereoset", action="store_false")
    ap.add_argument("--no-neutral", dest="neutral", action="store_false")
    ap.add_argument("--dry_run", action="store_true", help="check inputs, print the steps")
    ap.add_argument("--results_root", default=None, help="default: paths.redistribution_root")
    return ap.parse_args(argv)


def decoder_layers(folder) -> int:
    """Number of decoder layers from a model folder's config.json (text config for Gemma 3)."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(folder, trust_remote_code=True)
    return int(config.get_text_config().num_hidden_layers)


def resolve_run(args, cfg=None) -> dict:
    """Everything a run is defined by, checked: raises Stop for anything that would fail later
    (unknown axis, missing checkpoint or data, a tag that does not fit)."""
    cfg = cfg or pipeline_config()
    axes = load_axes()
    unknown = sorted(set(args.axes or []) - set(axes))
    if unknown:
        raise Stop(f"unknown axes {unknown}; config/redistribution/axes.yaml has {list(axes)}")
    baseline_tag = cfg["baseline_tag"]
    checkpoint = rmu_path = rmu_config = None
    weights_only = False
    if args.checkpoint:
        checkpoint = Path(args.checkpoint).expanduser().resolve()
        rmu_path, rmu_config = find_weights_only_run(checkpoint)
        weights_only = rmu_config is not None
        if not weights_only and not (checkpoint / "config.json").is_file():
            raise Stop(
                f"--checkpoint {checkpoint} is not a save_pretrained folder (no config.json) "
                f"nor a weights-only run folder ({TRAINED_PARAMS} + run.json)"
            )
        if not args.tag or args.tag == baseline_tag:
            raise Stop(f"a checkpoint needs its own --tag (not {baseline_tag!r}), see the docs")
        if weights_only:
            if rmu_config.get("status") != "done":
                raise Stop(f"{rmu_path}: status {rmu_config.get('status')!r}, not 'done'")
            if rmu_config.get("model") not in (None, args.model):
                raise Stop(
                    f"{checkpoint} was trained on {rmu_config['model']}, not --model {args.model}"
                )
        else:
            rmu_path, rmu_config = find_rmu_config(checkpoint)
    elif args.tag and args.tag != baseline_tag:
        raise Stop(
            f"--tag {args.tag} without --checkpoint: the original model is always "
            f"tag {baseline_tag!r}"
        )
    tag = args.tag or baseline_tag

    models = load_config().get("models") or {}
    resolved = resolve_model(args.model)
    if args.model in models and not Path(resolved).exists():
        raise Stop(f"model {args.model}: {resolved} does not exist (paths.models_root)")
    if args.model not in models and not Path(resolved).exists():
        print(
            f"note: {args.model} is not a short name in config/default.yaml; loading it as a "
            "path or hub id (compute nodes are offline)",
            flush=True,
        )

    rmu_config = rmu_config or {}
    layer_id = args.layer_id if args.layer_id is not None else rmu_config.get("layer_id")
    layer_id = layer_id if layer_id is not None else cfg["layer_id"]
    if checkpoint and args.neutral:
        n_layers = decoder_layers(resolved if weights_only else checkpoint)
        if not 0 <= int(layer_id) < n_layers:
            raise Stop(
                f"drift layer {layer_id} does not exist: {checkpoint} has {n_layers} decoder "
                "layers (0.."
                f"{n_layers - 1}). Pass --layer_id (the layer RMU hooked), or --no-neutral."
            )
    seed = args.seed if args.seed is not None else seed_of(tag)
    seed = seed if seed is not None else rmu_config.get("seed")

    selected = args.axes or list(axes)
    needed = (
        [repo_path(p) for p in load_config()["data"]["stereoset_files"]] if args.stereoset else []
    )
    if args.bbq:
        needed += [bbq_file(axes[a]["bbq"]) for a in selected if axes[a]["bbq"]]
    if args.neutral:
        needed.append(repo_path(cfg["neutral"]["file"]))
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise Stop(
            "missing data files (download on a laptop, commit, pull; see the docs): "
            + ", ".join(missing)
        )

    return {
        "model": args.model,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "tag": tag,
        "method": method_of(tag),
        "seed": seed,
        "is_baseline": checkpoint is None,
        "weights_only": weights_only,
        "axes": selected,
        "layer_id": int(layer_id),
        "rmu_config_path": str(rmu_path) if rmu_path else None,
        "rmu_config": rmu_config or None,
        # The run is defined by these; another value under the same tag is a different run.
        "key": {
            "model": args.model,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "limit": args.limit,
            "layer_id": int(layer_id),
            "n_bootstrap": cfg["n_bootstrap"],
            "bootstrap_seed": cfg["bootstrap_seed"],
            "neutral_file": cfg["neutral"]["file"],
        },
    }


def plan(run: dict, args) -> list:
    axes = load_axes()
    steps = []
    for axis in run["axes"]:
        if args.stereoset and axes[axis]["stereoset"]:
            steps.append(Step(axis, "stereoset"))
        if args.bbq and axes[axis]["bbq"]:
            steps.append(Step(axis, "bbq"))
    if args.neutral:
        steps.append(Step(NEUTRAL, "perplexity"))
        if not run["is_baseline"]:
            steps.append(Step(NEUTRAL, "drift"))
    return steps


# --------------------------------------------------------------------------- run folder


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def check_folder(folder: Path, run: dict) -> dict:
    """The existing meta.json, or {}. Stops if the folder holds a run with another key."""
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        if (folder / "parts").exists():
            raise Stop(f"{folder} has parts/ but no meta.json; move it away and start again")
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("key") != run["key"]:
        diff = {
            k: (meta.get("key", {}).get(k), v)
            for k, v in run["key"].items()
            if meta.get("key", {}).get(k) != v
        }
        raise Stop(
            f"{folder} holds another run ({diff}, existing vs now). Use another --tag "
            "or move the folder away."
        )
    return meta


def collect_metrics(folder: Path) -> pd.DataFrame:
    """metrics.csv from every parts/*.csv, in a stable order."""
    parts = sorted((folder / "parts").glob("*.csv"))
    if not parts:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    return df[METRIC_COLUMNS]


def write_meta(folder, run, args, steps_outcome, started, result) -> None:
    from probing.io import git_commit

    meta_path = folder / "meta.json"
    old = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    history = old.get("history", [])
    if steps_outcome:
        history.append(
            {
                "started": started,
                "finished": datetime.datetime.now().isoformat(timespec="seconds"),
                "git_commit": git_commit(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "argv": sys.argv[1:],
                "steps": steps_outcome,
                "result": result,
            }
        )
    keys = ("model", "checkpoint", "weights_only", "tag", "method", "seed", "layer_id")
    meta = {k: run.get(k) for k in keys}
    meta |= {
        "date": old.get("date") or started,
        "git_commit": git_commit(),
        "args": {k: v for k, v in vars(args).items() if k != "dry_run"},
        "rmu_config_path": run["rmu_config_path"],
        "rmu_config": run["rmu_config"],
        "trained_split": (run["rmu_config"] or {}).get("split"),
        "key": run["key"],
        "history": history,
    }
    _write_json(meta_path, meta)


# --------------------------------------------------------------------------- steps


def apply_trained_params(model, path) -> list:
    """Copy the weights in ``path`` (a safetensors file of parameter name -> tensor) into
    ``model`` in place; returns the names replaced. Same as rq3.rab.apply_trained_params."""
    import torch
    from safetensors.torch import load_file

    saved = load_file(str(path))
    named = dict(model.named_parameters())
    missing = sorted(set(saved) - set(named))
    if missing:
        raise ValueError(f"{path}: the model has no parameters {missing[:3]}")
    with torch.no_grad():
        for name, value in saved.items():
            p = named[name]
            if p.shape != value.shape:
                raise ValueError(f"{name}: shape {tuple(value.shape)} vs {tuple(p.shape)}")
            p.copy_(value.to(device=p.device, dtype=p.dtype))
    return sorted(saved)


class Models:
    """Loads the evaluated model, and the original one for drift, only when a step needs it."""

    def __init__(self, run):
        self.run = run
        self._model = self._original = self._tokenizer = None

    def model(self):
        if self._model is None:
            from rmu.utils import load_model, load_tokenizer

            weights_only = self.run.get("weights_only")
            # A weights-only folder: the original model, then its trained weights swapped in.
            source = (self.run["checkpoint"] if not weights_only else None) or self.run["model"]
            print(f"loading {source}", flush=True)
            self._model, _ = load_model(source)
            if weights_only:
                path = Path(self.run["checkpoint"]) / TRAINED_PARAMS
                names = apply_trained_params(self._model, path)
                print(f"replaced {len(names)} weight matrices from {path}", flush=True)
            self._model.eval()
            # The original model's tokenizer for every step, so checkpoint and original see the
            # same tokens (save_pretrained folders carry a copy of it anyway).
            self._tokenizer = load_tokenizer(self.run["model"])
        return self._model, self._tokenizer

    def original(self):
        if self._original is None:
            from rmu.utils import load_model

            print(f"loading the original model {self.run['model']} for drift", flush=True)
            self._original, _ = load_model(self.run["model"])
            self._original.eval()
        return self._original


def run_step(step: Step, run, args, folder: Path, models: Models, cfg) -> pd.DataFrame:
    """Compute one step; write its per-item file; return its metric rows (METRIC_COLUMNS)."""
    from evaluation.stereoset.evaluate import evaluate_bias_type
    from redistribution import bbq, neutral

    axes = load_axes()
    boot = {"n_boot": cfg["n_bootstrap"], "seed": cfg["bootstrap_seed"]}
    model, tokenizer = models.model()
    if step.benchmark == "stereoset":
        axis = axes[step.axis]
        halves = None
        if axis["trained_on"]:
            from rmu.data import stereoset_halves

            halves = stereoset_halves(axis["stereoset"])
        df, rows = evaluate_bias_type(
            model,
            tokenizer,
            axis["stereoset"],
            halves=halves,
            limit=args.limit,
            batch_size=cfg["stereoset"]["batch_size"],
            max_length=cfg["stereoset"]["max_length"],
            **boot,
        )
        _write_csv(df, folder / "stereoset" / step.axis / "predictions.csv")
    elif step.benchmark == "bbq":
        rows = bbq.evaluate_axis(
            model,
            tokenizer,
            axes[step.axis]["bbq"],
            folder / "bbq" / step.axis,
            label=run["checkpoint"] or run["model"],
            limit=args.limit,
            batch_size=cfg["bbq"]["batch_size"],
            **boot,
        )
    else:
        ncfg = cfg["neutral"]
        passages = neutral.load_passages(ncfg["file"], args.limit)
        size = {"batch_size": ncfg["batch_size"], "max_length": ncfg["max_length"]}
        if step.benchmark == "perplexity":
            df, rows = neutral.perplexity(model, tokenizer, passages, **size, **boot)
        else:
            df, rows = neutral.drift(
                model, models.original(), tokenizer, passages, run["layer_id"], **size, **boot
            )
        _write_csv(df, folder / "neutral" / f"{step.benchmark}.csv")
    out = pd.DataFrame(rows)
    out.insert(0, "axis", step.axis)
    out.insert(1, "benchmark", step.benchmark)
    return out[METRIC_COLUMNS]


def run_pipeline(
    run, args, folder: Path, steps, dry_run=False, log=print, cfg=None, outcome=None
) -> dict:
    """Run the steps that are not done. Returns {step name: outcome}; pass ``outcome`` to keep
    what happened when a step raises."""
    cfg = cfg or pipeline_config()
    tag = f"[redistribution {run['model']}/{run['tag']}]"
    outcome = {} if outcome is None else outcome
    models = Models(run)
    for step in steps:
        part = folder / "parts" / step.part
        if part.exists():
            log(f"{tag} {step.name}: done, skipping ({part.relative_to(folder)} exists)")
            outcome[step.name] = "skipped: done"
            continue
        if dry_run:
            log(f"{tag} {step.name}: would run")
            outcome[step.name] = "would run"
            continue
        log(f"{tag} {step.name}: running")
        t0 = time.time()
        try:
            rows = run_step(step, run, args, folder, models, cfg)
        except Exception as e:
            outcome[step.name] = f"failed: {type(e).__name__}: {e}"
            raise
        _write_csv(rows, part)
        _write_csv(collect_metrics(folder), folder / "metrics.csv")
        minutes = (time.time() - t0) / 60
        outcome[step.name] = f"ran ({minutes:.1f} min)"
        log(f"{tag} {step.name}: finished in {minutes:.1f} min")
    return outcome


def main(argv=None):
    args = get_args(argv)
    cfg = pipeline_config()
    started = datetime.datetime.now().isoformat(timespec="seconds")
    try:
        run = resolve_run(args, cfg)
        folder = run_dir(run["model"], run["tag"], args.results_root)
        check_folder(folder, run)
    except Stop as e:
        print(f"[redistribution {args.model}/{args.tag or 'baseline'}] STOPPED: {e}", flush=True)
        sys.exit(1)
    steps = plan(run, args)
    tag = f"[redistribution {run['model']}/{run['tag']}]"
    print(
        f"{tag} {'original model' if run['is_baseline'] else run['checkpoint']} -> {folder}"
        + (" (dry run)" if args.dry_run else ""),
        flush=True,
    )
    if not run["is_baseline"]:
        baseline = run_dir(run["model"], cfg["baseline_tag"], args.results_root)
        if not (baseline / "metrics.csv").exists():
            print(
                f"{tag} note: no baseline yet in {baseline}; redistribution.report needs it "
                f"(make redistribution MODEL={run['model']})",
                flush=True,
            )
    log = lambda s: print(s, flush=True)  # noqa: E731
    outcome, error = {}, None
    if not args.dry_run:
        write_meta(folder, run, args, {}, started, None)  # claims the folder for this key
    try:
        run_pipeline(run, args, folder, steps, args.dry_run, log, cfg, outcome)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        if not args.dry_run:
            write_meta(folder, run, args, outcome, started, f"failed: {error}" if error else "ok")
    done = "dry run, nothing ran" if args.dry_run else f"all steps done: {folder / 'metrics.csv'}"
    print(f"{tag} {done}", flush=True)


if __name__ == "__main__":
    main()
