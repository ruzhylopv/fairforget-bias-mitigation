"""Shared RQ3 settings: rotations (the split by target), the layer per model, the file layout.

Rotations (the one rule every RQ3 step uses). RQ2's ``folds.csv`` gives every sentence one of 5
folds, grouped by target (pairs never split). Rotation ``r`` (0-indexed, 0..4):

* held-out (test) = fold ``r``: reported once, with the chosen setting;
* validation = fold ``(r + 1) % 5``: hyperparameter selection only;
* training = the other 3 folds: directions d and the RMU forget/retain sets.

Tuning uses rotation 0; the final runs use all five, so every target is held out once.

Layers: ``config/rq3/layers.yaml``, one ``hidden_states`` index per model (RQ2's convention;
RMU's ``--layer_id`` is that index minus 1, see ``decoder_layer_id``).

File layout::

    {rq3_root}/{bias}/{model}/directions/rotation_{r}.npz         d1, d2, d0 and provenance
    {rq3_root}/{bias}/{model}/directions/checks_rotation_{r}.csv  checks, one row per direction
    results/rq3/{bias}/{model}/directions_checks.csv              all rotations' checks, committed
    results/rq3/{bias}/{model}/run.json                           date, commit, ... of each step
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from probing.io import RunPaths
from rmu.config import get, repo_path

N_ROTATIONS = 5
RQ3_BIAS_TYPES = ("gender", "profession", "race")  # religion stays out, as in RQ2
RESULTS_ROOT = "results/rq3"  # in the repo
LAYERS_CONFIG = "config/rq3/layers.yaml"  # in the repo


# --------------------------------------------------------------------------- rotations


def rotation_folds(r: int, n: int = N_ROTATIONS) -> dict:
    """{"train": [3 folds], "val": fold, "test": fold} of rotation ``r`` (see module doc)."""
    if not (isinstance(r, int | np.integer) and 0 <= r < n):
        raise ValueError(f"rotation must be an integer in 0..{n - 1}, got {r!r}")
    test, val = int(r), (int(r) + 1) % n
    return {"train": [f for f in range(n) if f not in (test, val)], "val": val, "test": test}


def rotation_masks(folds, r: int) -> dict:
    """Per-row boolean masks {"train", "val", "test"} of rotation ``r`` over ``folds``."""
    folds = np.asarray(folds)
    n = len(np.unique(folds))
    if set(np.unique(folds)) != set(range(n)):
        raise ValueError(f"folds must be 0..n-1, got {sorted(np.unique(folds).tolist())}")
    spec = rotation_folds(r, n)
    return {
        "train": np.isin(folds, spec["train"]),
        "val": folds == spec["val"],
        "test": folds == spec["test"],
    }


def load_folds(rq2: RunPaths, meta: pd.DataFrame) -> np.ndarray:
    """Fold per row from RQ2's ``{probes}/folds.csv``, checked against ``meta``."""
    path = rq2.probes / "folds.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: RQ3 reuses RQ2's folds (probing.probe)")
    df = pd.read_csv(path, keep_default_na=False, dtype={"target": str})
    if len(df) != len(meta) or not np.array_equal(df["row"].to_numpy(), np.arange(len(meta))):
        raise ValueError(f"{path}: rows do not match meta ({len(df)} vs {len(meta)})")
    if not (df["target"].to_numpy() == meta["target"].to_numpy()).all():
        raise ValueError(f"{path}: targets do not match meta")
    folds = df["fold"].to_numpy()
    if not (folds[0::2] == folds[1::2]).all():
        raise ValueError(f"{path}: a pair is split across folds")
    if set(np.unique(folds)) != set(range(N_ROTATIONS)):
        raise ValueError(f"{path}: expected folds 0..{N_ROTATIONS - 1}")
    per_target = pd.Series(folds).groupby(df["target"].to_numpy()).nunique()
    if (per_target != 1).any():
        raise ValueError(f"{path}: a target is in more than one fold")
    return folds


# --------------------------------------------------------------------------- layers


def plateau_layer(acc_pair: pd.Series, tol: float = 0.03) -> dict:
    """The layer rule on pairwise accuracy by layer (index = layer): the contiguous layers
    around the peak within ``tol`` of it, and their midpoint rounded down."""
    acc = acc_pair.sort_index()
    peak = int(acc.idxmax())
    near = acc >= acc.max() - tol
    lo = hi = peak
    while lo - 1 in near.index and near[lo - 1]:
        lo -= 1
    while hi + 1 in near.index and near[hi + 1]:
        hi += 1
    return {"peak": peak, "plateau": (lo, hi), "layer": (lo + hi) // 2}


def layers_config() -> dict:
    with open(repo_path(LAYERS_CONFIG), encoding="utf-8") as f:
        return yaml.safe_load(f)


def rq3_layer(model: str, cfg: dict | None = None) -> int:
    """The model's RQ3 layer, a ``hidden_states`` index (as RQ2's layer files)."""
    models = (cfg or layers_config())["models"]
    if model not in models:
        raise ValueError(f"no RQ3 layer for {model!r} in {LAYERS_CONFIG}; have {sorted(models)}")
    return int(models[model]["layer"])


def decoder_layer_id(hidden_states_index: int) -> int:
    """RMU's ``--layer_id`` for a ``hidden_states`` index: ``hidden_states[k]`` is the output of
    decoder layer ``k - 1`` (``get_decoder_layers(model)[k - 1]``)."""
    if hidden_states_index < 1:
        raise ValueError("hidden_states[0] is the embedding output, not a decoder layer")
    return int(hidden_states_index) - 1


# --------------------------------------------------------------------------- paths


def rq3_root() -> Path:
    """``paths.rq3_root`` from the config (team folder on JUPITER)."""
    return get("paths.rq3_root")


@dataclass(frozen=True)
class RQ3Paths:
    """Where RQ3 keeps the files of one model x bias run; see the module doc. Has ``model``,
    ``bias`` and ``run_json`` like ``probing.io.RunPaths``, so ``probing.io.record_run`` works."""

    model: str
    bias: str
    data: Path  # big files: {rq3_root}/{bias}/{model}
    results: Path  # small, committed: results/rq3/{bias}/{model}

    @property
    def directions_dir(self) -> Path:
        return self.data / "directions"

    def directions(self, r: int) -> Path:
        return self.directions_dir / f"rotation_{int(r)}.npz"

    def checks(self, r: int) -> Path:
        return self.directions_dir / f"checks_rotation_{int(r)}.csv"

    @property
    def checks_summary(self) -> Path:
        return self.results / "directions_checks.csv"

    @property
    def run_json(self) -> Path:
        return self.results / "run.json"


def rq3_paths(model: str, bias: str, root=None, results_root=None) -> RQ3Paths:
    """Paths of the RQ3 run ``model`` x ``bias``. ``root`` replaces ``rq3_root()`` (fake data);
    results then go to ``{root}/results`` unless ``results_root`` is given (as in RQ2)."""
    if not model or any(c in model for c in "/\\") or model.startswith("."):
        raise ValueError(f"model must be a short name (no path), got {model!r}")
    if bias not in RQ3_BIAS_TYPES:
        raise ValueError(f"RQ3 bias types are {RQ3_BIAS_TYPES}, got {bias!r}")
    if results_root is None:
        results_root = repo_path(RESULTS_ROOT) if root is None else Path(root) / "results"
    data_root = rq3_root() if root is None else Path(root)
    return RQ3Paths(model, bias, Path(data_root) / bias / model, Path(results_root) / bias / model)
