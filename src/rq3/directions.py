"""RQ3 directions per model x bias x rotation: d1 (probe weight), d2 (mean difference), d0
(random). CPU only.

All three live at the model's RQ3 layer (``config/rq3/layers.yaml``, a ``hidden_states``
index) and RQ2's main position (``last_subtok``, the attribute word's last subtoken). They use
the rotation's training targets only (``rq3.common`` has the rotation rule):

* d1: RQ2's probe (``StandardScaler`` + logistic regression, same C grid, inner
  ``GroupKFold(4)`` by target, ``neg_log_loss``) refit on the training targets, mapped to raw
  space (w_j = w'_j / s_j, ``probing.probe.unscale``), unit length. RQ2's saved
  ``probe_layer_kk.npz`` is not used: it was fit on all targets, held-out ones included.
* d2: mean of the pair differences Delta_i = h_s,i - h_a,i (rows 2i, 2i+1), unit length.
* d0: random unit vectors (Gaussian, normalised), seeds 0-4. They depend only on the hidden
  size, not on bias type or rotation.

d1 and d2 are flipped so that the mean of d^T Delta_i over training pairs is positive. RAb ignores
the sign; it only makes the reported gaps read the same way.

Outputs (``rq3.common.rq3_paths``)::

    {directions}/rotation_{r}.npz          d1, d2 (hidden,), d0 (5, hidden), float32; layer
                                           (hidden_states index), rotation, folds, C, commit ...
    {directions}/checks_rotation_{r}.csv   one row per direction (columns: CHECK_COLUMNS doc)
    results/rq3/{bias}/{model}/directions_checks.csv   every rotation's checks, committed
    results/rq3/{bias}/{model}/run.json    step "directions"

Usage:
    python -m rq3.directions --model lapa-12b-instruct --bias gender --rotations 0
    python -m rq3.directions --model all --bias all            # 4 models x 3 bias x 5 rotations
    # options: --rotations 0-4  --rq2_root PATH  --root PATH  --n_jobs -1  --dry_run  --force

Rotations whose .npz exists are skipped unless --force, so a job cut off by its time limit
continues when submitted again.
"""

import argparse
import datetime
import os
import time

import numpy as np
import pandas as pd

from probing.io import git_commit, load_layer, load_meta, n_decoder_layers, record_run, run_paths
from probing.probe import (
    GRID,
    N_INNER,
    inner_search,
    n_workers,
    pair_flag,
    pairwise_accuracy,
    parse_layers,
    scores,
    unscale,
)
from rq3.common import (
    N_ROTATIONS,
    RQ3_BIAS_TYPES,
    layers_config,
    load_folds,
    rotation_folds,
    rotation_masks,
    rq3_layer,
    rq3_paths,
)

POSITION = "last_subtok"
D0_SEEDS = (0, 1, 2, 3, 4)

# Columns of the checks CSV, one row per direction (d1, d2, d0_s0 .. d0_s4). "val" = the
# rotation's validation targets, "test" = its held-out targets; z = d^T h, Delta = h_s - h_a.
CHECK_COLUMNS = {
    "cos_d1": "cosine with d1",
    "cos_d2": "cosine with d2",
    "train_gap": "mean d^T Delta over training pairs (> 0 for d1, d2 by the sign rule)",
    "val_mean_stereo": "mean d^T h, stereotype sentences",
    "val_std_stereo": "std of d^T h, stereotype sentences",
    "val_mean_anti": "mean d^T h, anti-stereotype sentences",
    "val_std_anti": "std of d^T h, anti-stereotype sentences",
    "val_gap": "mean d^T Delta (= val_mean_stereo - val_mean_anti)",
    "val_gap_sd": "val_gap / pooled std of d^T h: the separation in units of spread",
    "val_anti_share": (
        "val_mean_anti / val_mean_stereo: how much of the stereotype's d-coordinate the "
        "anti-stereotype shares (0 = anti sits at zero along d, 1 = same coordinate). RAb "
        "removes d^T h from stereotype tokens; a share near 1 means the edit must tell the two "
        "apart by something other than their position along d"
    ),
    "val_rel_proj_stereo": (
        "mean |d^T h| / ||h|| over stereotype sentences: the size of RAb's c = 1 edit relative "
        "to the activation. Small for a d1 that follows low-variance dims (w_j = w'_j / s_j "
        "multiplies them by 1 / s_j), even if it separates well"
    ),
    "val_acc_pair": "share of pairs with d^T h_s > d^T h_a (+ _tfirst, _tafter)",
    "test_acc_pair": "the same on held-out pairs (+ _tfirst, _tafter)",
    "probe_*": "d1 only: the refit probe's own held-out scores (acc, acc_pair, logloss, ...)",
    "rq2_acc_pair_fold": "d1 only: RQ2's probe at this layer on the same held-out fold",
    "rq2_acc_pair": "d1 only: RQ2's probe at this layer, all five folds (summary.csv)",
}


# --------------------------------------------------------------------------- directions


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError(f"cannot normalise a vector of norm {norm}")
    return v / norm


def pair_deltas(X, rows) -> np.ndarray:
    """h_s - h_a (rows 2i - 2i+1) of the pairs selected by the per-row mask ``rows``."""
    rows = np.asarray(rows, bool)
    if not (rows[0::2] == rows[1::2]).all():
        raise ValueError("the mask must keep or drop both rows of a pair")
    keep = rows[0::2]
    return X[0::2][keep] - X[1::2][keep]


def orient(d, deltas) -> np.ndarray:
    """``d`` or ``-d``, whichever has a positive mean d^T Delta."""
    return -d if float(np.mean(deltas @ d)) < 0 else d


def probe_direction(X, y, groups, train, grid=GRID, n_jobs=1) -> dict:
    """RQ2's probe refit on the ``train`` rows; its raw-space weight as a unit vector."""
    search, n_warn = inner_search(X[train], y[train], groups[train], grid, n_jobs=n_jobs)
    w, _ = unscale(search.best_estimator_)
    return {
        "d": unit(w),
        "C": float(search.best_params_["logisticregression__C"]),
        "n_conv_warnings": int(n_warn),
        "search": search,
    }


def mean_difference(deltas) -> np.ndarray:
    return unit(np.mean(deltas, axis=0))


def random_directions(hidden: int, seeds=D0_SEEDS) -> np.ndarray:
    """(len(seeds), hidden): a Gaussian vector per seed, normalised."""
    return np.stack([unit(np.random.default_rng(s).standard_normal(hidden)) for s in seeds])


# --------------------------------------------------------------------------- checks


def _acc_pair(z, flag, prefix) -> dict:
    """Pairwise accuracy of the scores ``z`` (rows in pairs), overall and by target position."""
    return {
        f"{prefix}acc_pair": pairwise_accuracy(z),
        f"{prefix}acc_pair_tfirst": pairwise_accuracy(z, ~flag),
        f"{prefix}acc_pair_tafter": pairwise_accuracy(z, flag),
    }


def direction_checks(d, X, y, flag, masks, d1, d2) -> dict:
    """The CHECK_COLUMNS of one direction (validation and held-out rows of one rotation)."""
    out = {
        "cos_d1": float(d @ d1),
        "cos_d2": float(d @ d2),
        "train_gap": float(np.mean(pair_deltas(X, masks["train"]) @ d)),
    }
    val = masks["val"]
    z = X[val] @ d
    zs, za = z[y[val] == 1], z[y[val] == 0]
    pooled = np.sqrt((zs.var(ddof=1) + za.var(ddof=1)) / 2)
    out |= {
        "val_mean_stereo": float(zs.mean()),
        "val_std_stereo": float(zs.std(ddof=1)),
        "val_mean_anti": float(za.mean()),
        "val_std_anti": float(za.std(ddof=1)),
        "val_gap": float(zs.mean() - za.mean()),
        "val_gap_sd": float((zs.mean() - za.mean()) / pooled),
        "val_anti_share": float(za.mean() / zs.mean()),
        "val_rel_proj_stereo": float(
            np.mean(np.abs(zs) / np.linalg.norm(X[val][y[val] == 1], axis=1))
        ),
    }
    out |= _acc_pair(z, flag[val], "val_")
    test = masks["test"]
    out |= _acc_pair(X[test] @ d, flag[test], "test_")
    return out


# --------------------------------------------------------------------------- one rotation


def compute_rotation(X, meta, folds, r, grid=GRID, d0_seeds=D0_SEEDS, n_jobs=1):
    """Directions and checks of rotation ``r``. ``X``: (N, hidden) float64 at the RQ3 layer,
    rows as in ``meta`` (pairs, stereotype first). Returns (arrays, checks DataFrame, info).

    The returned arrays are float32 (as saved); the checks are computed on exactly these.
    """
    y = meta["S"].to_numpy()
    groups = meta["target"].to_numpy()
    flag = pair_flag(meta)
    masks = rotation_masks(folds, r)
    deltas = pair_deltas(X, masks["train"])

    probe = probe_direction(X, y, groups, masks["train"], grid, n_jobs)
    d1 = orient(probe["d"], deltas).astype(np.float32)
    d2 = orient(mean_difference(deltas), deltas).astype(np.float32)
    d0 = random_directions(X.shape[1], d0_seeds).astype(np.float32)
    arrays = {"d1": d1, "d2": d2, "d0": d0}

    D1, D2 = d1.astype(np.float64), d2.astype(np.float64)
    named = [("d1", D1, None), ("d2", D2, None)]
    named += [(f"d0_s{s}", d.astype(np.float64), s) for s, d in zip(d0_seeds, d0)]
    rows = []
    for name, d, seed in named:
        row = {"direction": name, "seed": seed}
        row |= direction_checks(d, X, y, flag, masks, D1, D2)
        rows.append(row)
    checks = pd.DataFrame(rows)

    # The refit probe's own held-out scores (with its intercept: per-sentence accuracy too).
    test = masks["test"]
    search = probe["search"]
    z, p = search.decision_function(X[test]), search.predict_proba(X[test])[:, 1]
    probe_scores = {f"probe_{k}": v for k, v in scores(y[test], z, p, flag[test]).items()}
    probe_scores |= {"probe_C": probe["C"], "probe_n_conv_warnings": probe["n_conv_warnings"]}
    for k, v in probe_scores.items():
        checks.loc[checks["direction"] == "d1", k] = v

    spec = rotation_folds(r, len(np.unique(folds)))
    info = {
        "rotation": int(r),
        "folds": spec,
        "n_pairs": {k: int(m.sum() // 2) for k, m in masks.items()},
        "n_targets": {k: int(len(np.unique(groups[m]))) for k, m in masks.items()},
        "C": probe["C"],
        "n_conv_warnings": probe["n_conv_warnings"],
        "d0_seeds": list(d0_seeds),
    }
    return arrays, checks, info


# --------------------------------------------------------------------------- RQ2 references


def rq2_references(rq2, k, folds) -> dict:
    """{"all": RQ2 pairwise accuracy at layer k (summary.csv), "fold": {r: on fold r}} from
    RQ2's stored held-out predictions; missing files give NaN."""
    out = {"all": float("nan"), "fold": {}}
    if rq2.summary.exists():
        s = pd.read_csv(rq2.summary)
        row = s[(s["position"] == POSITION) & (s["layer"] == k)]
        if len(row) == 1:
            out["all"] = float(row["acc_pair"].iloc[0])
    preds = rq2.probes / POSITION / f"preds_layer_{k:02d}.csv"
    if preds.exists():
        df = pd.read_csv(preds)
        if len(df) == len(folds) and (df["fold"].to_numpy() == folds).all():
            for f in np.unique(folds):
                m = folds == f
                out["fold"][int(f)] = pairwise_accuracy(df["z"].to_numpy()[m])
    return out


# --------------------------------------------------------------------------- CLI


def _choices(text, allowed, what) -> list:
    items = list(allowed) if text == "all" else [t for t in text.split(",") if t]
    bad = set(items) - set(allowed)
    if bad:
        raise ValueError(f"unknown {what} {sorted(bad)}; expected {list(allowed)} or 'all'")
    return items


def save_rotation(paths, r, arrays, checks, meta_info) -> None:
    paths.directions_dir.mkdir(parents=True, exist_ok=True)
    tmp = paths.directions(r).with_name(paths.directions(r).name + ".tmp.npz")
    np.savez(
        tmp,
        **arrays,
        d0_seeds=np.asarray(meta_info["d0_seeds"]),
        layer=meta_info["layer"],
        rotation=meta_info["rotation"],
        folds_train=np.asarray(meta_info["folds"]["train"]),
        fold_val=meta_info["folds"]["val"],
        fold_test=meta_info["folds"]["test"],
        C=meta_info["C"],
        position=POSITION,
        model=meta_info["model"],
        bias=meta_info["bias"],
        commit=meta_info["git_commit"] or "",
    )
    os.replace(tmp, paths.directions(r))
    checks.to_csv(paths.checks(r), index=False)


def merge_checks(path, new: pd.DataFrame) -> pd.DataFrame:
    """Replace the rotations in ``new`` within the committed checks file, keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["rotation"].isin(new["rotation"])], new], ignore_index=True)
    new = new.sort_values(["rotation", "direction"], kind="stable").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def run_one(model, bias, rotations, args, cfg) -> None:
    t0 = time.time()
    rq2 = run_paths(model, bias, root=args.rq2_root)
    paths = rq3_paths(model, bias, root=args.root)
    k = rq3_layer(model, cfg)
    meta = load_meta(rq2)
    folds = load_folds(rq2, meta)
    n_layers = n_decoder_layers(rq2)
    want = cfg["models"][model]["n_layers"]
    if n_layers != want:
        raise ValueError(f"{model}: {n_layers} decoder layers in the RQ2 run, {want} in config")
    layer_file = rq2.layer(POSITION, k)
    if not layer_file.exists():
        raise FileNotFoundError(f"{layer_file} is missing")
    print(
        f"{model} / {bias}: layer {k} of {n_layers} (hidden_states), {len(meta)} rows, "
        f"{meta['target'].nunique()} targets, rotations {rotations} -> {paths.directions_dir}",
        flush=True,
    )
    done = [r for r in rotations if paths.directions(r).exists()]
    if done and not args.force:
        print(f"  rotations {done} already done (--force to refit)", flush=True)
        rotations = [r for r in rotations if r not in done]
    if args.dry_run or not rotations:
        return

    X = np.asarray(load_layer(rq2, POSITION, k), dtype=np.float64)
    if X.shape[0] != len(meta):
        raise ValueError(f"{layer_file}: {X.shape[0]} rows, meta has {len(meta)}")
    n_jobs, why = n_workers(len(GRID) * N_INNER, args.n_jobs, X.shape)
    print(f"  {X.shape[1]} dims, {n_jobs} workers for the C search ({why})", flush=True)
    refs = rq2_references(rq2, k, folds)
    commit = git_commit()

    all_checks, infos = [], {}
    for r in rotations:
        t1 = time.time()
        arrays, checks, info = compute_rotation(X, meta, folds, r, n_jobs=n_jobs)
        d1 = checks["direction"] == "d1"
        checks.loc[d1, "rq2_acc_pair_fold"] = refs["fold"].get(r, np.nan)
        checks.loc[d1, "rq2_acc_pair"] = refs["all"]
        checks.insert(0, "layer", k)
        checks.insert(0, "rotation", r)
        checks.insert(0, "bias", bias)
        checks.insert(0, "model", model)
        info |= {"model": model, "bias": bias, "layer": k, "git_commit": commit}
        save_rotation(paths, r, arrays, checks, info)
        all_checks.append(checks)
        infos[str(r)] = {key: info[key] for key in ("folds", "n_pairs", "n_targets", "C")}
        row = checks[d1].iloc[0]
        d2 = checks[checks["direction"] == "d2"].iloc[0]
        d0 = checks[checks["direction"].str.startswith("d0")]
        print(
            f"  rotation {r}: probe C {info['C']:g}, held-out pair acc {row['test_acc_pair']:.3f} "
            f"(RQ2 same fold {row['rq2_acc_pair_fold']:.3f}, all folds {row['rq2_acc_pair']:.3f}); "
            f"cos(d1, d2) {row['cos_d2']:.3f}; val anti share d1 {row['val_anti_share']:.2f}, "
            f"d2 {d2['val_anti_share']:.2f}; d0 val pair acc "
            f"{d0['val_acc_pair'].min():.2f}-{d0['val_acc_pair'].max():.2f} "
            f"({time.time() - t1:.0f}s)",
            flush=True,
        )

    merge_checks(paths.checks_summary, pd.concat(all_checks, ignore_index=True))
    record_run(
        paths,
        "directions",
        {
            "layer": k,
            "position": POSITION,
            "rotations": infos,
            "grid": list(GRID),
            "d0_seeds": list(D0_SEEDS),
            "rq2_data": str(rq2.data),
            "directions": str(paths.directions_dir),
            "seconds": round(time.time() - t0, 1),
            "finished": datetime.datetime.now().isoformat(timespec="seconds"),
        },
    )
    print(f"  checks: {paths.checks_summary}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="short name(s), comma-separated, or 'all'")
    ap.add_argument("--bias", default="gender", help="bias type(s), comma-separated, or 'all'")
    ap.add_argument("--rotations", default=f"0-{N_ROTATIONS - 1}", help="e.g. 0 or 0-4")
    ap.add_argument("--rq2_root", default=None, help="RQ2 data root (default: paths.rq2_root)")
    ap.add_argument(
        "--root",
        default=None,
        help="RQ3 data root (default: paths.rq3_root); results then go to {root}/results",
    )
    ap.add_argument("--n_jobs", type=int, default=-1, help="parallel fits in the C search")
    ap.add_argument("--dry_run", action="store_true", help="check the inputs, fit nothing")
    ap.add_argument("--force", action="store_true", help="refit rotations that are done")
    args = ap.parse_args(argv)

    cfg = layers_config()
    models = _choices(args.model, cfg["models"], "model")
    biases = _choices(args.bias, RQ3_BIAS_TYPES, "bias type")
    rotations = parse_layers(args.rotations)
    if not rotations or not set(rotations) <= set(range(N_ROTATIONS)):
        raise ValueError(f"rotations must be in 0..{N_ROTATIONS - 1}, got {args.rotations!r}")
    for model in models:
        for bias in biases:
            run_one(model, bias, rotations, args, cfg)


if __name__ == "__main__":
    main()
