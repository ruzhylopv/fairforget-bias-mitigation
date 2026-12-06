"""Settings, axes and file layout of the bias-redistribution pipeline (docs/redistribution.md).

One run = one (model, tag): ``{redistribution_root}/{model}/{tag}/`` with

    meta.json                  model, checkpoint, seed, git commit, date, args, rmu_config, steps
    metrics.csv                every finished (axis, benchmark), long format (METRIC_COLUMNS)
    parts/{axis}__{bench}.csv  the same rows per (axis, benchmark); its presence = done
    stereoset/{axis}/predictions.csv, bbq/{axis}/ (eval_results.json, eval_summary.csv,
    predictions.jsonl), neutral/{perplexity,drift}.csv   per item / per passage

Tags: ``<method>-seed<N>``, e.g. ``adaptive-rmu-L32-a5-seed42``; runs whose tags differ only in
the seed suffix are one method (averaged by redistribution.report). ``baseline`` = the
original model.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import yaml

from rmu.config import get, repo_path

PIPELINE_CONFIG = "config/redistribution/default.yaml"
AXES_CONFIG = "config/redistribution/axes.yaml"
METRIC_COLUMNS = ["axis", "benchmark", "subset", "metric", "value", "ci_low", "ci_high", "n"]
NEUTRAL = "neutral"  # the axis name of the neutral-text controls
SEED_SUFFIX = re.compile(r"-seed(\d+)$")


def _yaml(path) -> dict:
    with open(repo_path(path), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def pipeline_config() -> dict:
    return _yaml(PIPELINE_CONFIG)


@lru_cache(maxsize=1)
def load_axes() -> dict:
    """{axis: {"stereoset": bias_type, "bbq": category or None, "trained_on": bool}}."""
    axes = _yaml(AXES_CONFIG)["axes"]
    return {
        name: {
            "stereoset": a.get("stereoset"),
            "bbq": a.get("bbq"),
            "trained_on": bool(a.get("trained_on", False)),
        }
        for name, a in axes.items()
    }


def bbq_file(category: str) -> Path:
    return repo_path(f"data/bbq/raw/{category}.jsonl")


def results_root(root=None) -> Path:
    return repo_path(root) if root else get("paths.redistribution_root")


def model_dir(model: str) -> str:
    """Folder name of a model: the short name, or a hub id with "/" -> "--"."""
    return model.replace("/", "--")


def run_dir(model: str, tag: str, root=None) -> Path:
    return results_root(root) / model_dir(model) / tag


def method_of(tag: str) -> str:
    """The tag without its ``-seed<N>`` suffix."""
    return SEED_SUFFIX.sub("", tag)


def seed_of(tag: str):
    m = SEED_SUFFIX.search(tag)
    return int(m.group(1)) if m else None


TRAINED_PARAMS = "trained_params.safetensors"  # weights-only run folders (rq3.rab)


def find_weights_only_run(checkpoint) -> tuple:
    """``(run.json path, its "settings" dict)`` if ``checkpoint`` is a weights-only run folder,
    else ``(None, None)``.

    A weights-only folder (written by rq3.rab on the rq3 branch) holds just the trained weights
    (``trained_params.safetensors``, e.g. three ``down_proj`` matrices) and ``run.json``; the
    rest of the model is the original one from the shared models folder. ``settings`` has
    ``model``, ``layer_id`` (the hooked decoder layer, used for drift) and ``seed``."""
    checkpoint = Path(checkpoint)
    path = checkpoint / "run.json"
    if not ((checkpoint / TRAINED_PARAMS).is_file() and path.is_file()):
        return None, None
    run = json.loads(path.read_text(encoding="utf-8"))
    return path, {"status": run.get("status"), **(run.get("settings") or {})}


def find_rmu_config(checkpoint) -> tuple:
    """``(path, dict)`` of rmu_config.json inside the checkpoint folder or next to it, else
    ``(None, None)``. evaluation.unlearn_eval writes it into the model folder."""
    checkpoint = Path(checkpoint)
    for path in (checkpoint / "rmu_config.json", checkpoint.parent / "rmu_config.json"):
        if path.is_file():
            return path, json.loads(path.read_text(encoding="utf-8"))
    return None, None
