"""One CSV per RQ1 experiment of a category: ``<model>-<bias>-<experiment>.csv``.

The runs keep their working files in subfolders (``l7-paired/losses.csv``, ``drift.csv``,
``sweep/layer-XX/...``; needed to resume a job). This flattens them into one file per
experiment, written into the category's folder (``<out_root>/<model>/<bias>/rotation_<r>/``,
or ``<bias>/`` for ``--data stereoset``)::

    <model>-<bias>-activation.csv   one row per layer: word vs BOS (special) activation norm
    <model>-<bias>-l7-paired.csv    one row per step of the run
    <model>-<bias>-l7-split.csv
    <model>-<bias>-l32-split.csv
    <model>-<bias>-sweep.csv        one row per (layer, step) of every sweep layer

Every row starts with its index columns: ``model, bias, data, rotation, experiment``, then
``layer`` and ``step`` (activation: ``layer`` only). ``step`` counts the updates applied so far:
the training columns (losses.csv) of step s are measured on the model after s updates, and so
is the held-out drift of step s (drift.csv, wide: ``{set}_{position}_{drift|norm_ratio|cos_u|n}``).
The last row, step = number of steps, holds only the drift after training. ``rotation`` is
empty for ``--data stereoset``.
"""

import os
from pathlib import Path

import pandas as pd

INDEX = ["model", "bias", "data", "rotation", "experiment", "layer", "step"]
DRIFT_STATS = ("drift", "norm_ratio", "cos_u", "n")


def csv_name(model, bias, experiment):
    """``<model>-<bias>-<experiment>.csv``; ``model`` is the short name (no folders)."""
    return f"{Path(model).name}-{bias}-{experiment}.csv"


def drift_wide(drift_csv):
    """drift.csv (one row per step x set x position) -> one row per step."""
    drift = pd.read_csv(drift_csv)
    wide = drift.pivot_table(
        index="step", columns=["set", "position"], values=list(DRIFT_STATS), aggfunc="first"
    )
    # Stable column order: set, then position, then statistic (DRIFT_STATS order).
    keys = sorted(wide.columns, key=lambda c: (c[1], c[2], DRIFT_STATS.index(c[0])))
    wide = wide[keys]
    wide.columns = [f"{name}_{position}_{stat}" for stat, name, position in keys]
    return wide.reset_index()


def run_table(run_dir, layer):
    """losses.csv and drift.csv of one run joined on ``step`` (see module doc)."""
    run_dir = Path(run_dir)
    table = pd.read_csv(run_dir / "losses.csv").drop(columns=["epoch"], errors="ignore")
    if (run_dir / "drift.csv").exists():
        table = table.merge(drift_wide(run_dir / "drift.csv"), on="step", how="outer")
    table = table.sort_values("step").reset_index(drop=True)
    table.insert(0, "layer", layer)
    return table


def with_index(table, keys, experiment):
    """Index columns first, in INDEX order (only those the table has)."""
    table = table.copy()
    for column, value in reversed(list({**keys, "experiment": experiment}.items())):
        table.insert(0, column, value)
    lead = [c for c in INDEX if c in table.columns]
    return table[lead + [c for c in table.columns if c not in lead]]


def export(folder, model, bias, data, rotation, runs, parts=("single", "sweep")):
    """Write the CSVs of one category folder; returns the paths written.

    ``runs``: ``[(experiment name, hooked layer)]`` of the single-layer runs. ``parts``: which
    files to write: ``single`` (activation + the single-layer runs) and/or ``sweep``, so the two
    jobs of a category, running at the same time, never write the same file. Parts that do not
    exist yet (a run still to come, an unfinished sweep) are skipped; calling it again after
    more has finished rewrites the files.
    """
    folder = Path(folder)
    keys = {
        "model": Path(model).name,
        "bias": bias,
        "data": data,
        "rotation": "" if rotation is None else rotation,
    }
    written = []

    def write(table, experiment):
        path = folder / csv_name(model, bias, experiment)
        # Per process: parallel sweep jobs export the same file when each of them ends.
        tmp = path.with_suffix(f".csv.{os.getpid()}.tmp")
        with_index(table, keys, experiment).to_csv(tmp, index=False)
        tmp.replace(path)  # atomic: a reader never sees a half-written file
        written.append(path)

    activation = folder / "activation" / "activation_norms.csv"
    if "single" in parts and activation.exists():
        write(pd.read_csv(activation), "activation")
    for experiment, layer in runs if "single" in parts else []:
        if (folder / experiment / "losses.csv").exists():
            write(run_table(folder / experiment, layer), experiment)
    layer_dirs = sorted((folder / "sweep").glob("layer-*/losses.csv"))
    if "sweep" in parts and layer_dirs:
        tables = [
            run_table(p.parent, int(p.parent.name.removeprefix("layer-"))) for p in layer_dirs
        ]
        sweep = pd.concat(tables, ignore_index=True).sort_values(["layer", "step"])
        write(sweep.reset_index(drop=True), "sweep")
    return written
