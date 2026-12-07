"""Pool RQ3 results over rotations: the values of F1, A-F1, F2 and S2.

Reads the per-run folders that ``rq3.evaluate`` and ``rq3.bbq`` write (``metrics/
sentences.csv``, ``metrics/summary.json``, ``metrics/bbq_<category>_predictions.csv``) under
``--src`` (default ``results/rq3/cluster``, pulled from the cluster), and pools each edit
over the rotations it was run on. Rotation 1 is never pooled: its held-out fold is the
fold the RAb setting was chosen on.

An *edit* is one model x bias x run spec:

* RAb at the fixed setting (``FIXED``): arm ``d1`` or ``random`` (the random seed differs per
  rotation, one seed per rotation);
* a projection spec (``proj_d1_c20_both``, ``proj_d0_s3_c40_onesided``, ...): the same spec on
  each rotation, with that rotation's own direction file and threshold.

Pooled values, on the held-out pairs of every pooled rotation together:

* drifts, selectivity and SS as in ``rq3.evaluate.part_metrics`` on the concatenated pairs
  (held-out folds are disjoint sets of targets, so a target bootstrap over the union is the
  same resampling unit as within one rotation), plus the paired SS change ``dss`` (per pair
  ss_sent - ss_sent0, bootstrapped over targets: the paired CI the mocks lacked);
* Wikitext: ``wiki_drift`` = mean of the runs' drifts (same lines and tokens in every run),
  ``wiki_over_forget`` = that ÷ the pooled forget drift (no CI, as in F1); ``dppl`` = mean
  of the runs' perplexity changes, with an approximate CI that combines the runs' paired
  CIs as independent normals (per-line NLLs are not stored);
* BBQ: ΔS_AMB and Δ disambiguated accuracy = mean over the runs, with one set of template
  draws shared by every run (same items, same seed), so the CI is a joint template
  bootstrap of the mean.

``brackets`` then compares each d1 edit with the random edits of the same kind (two-sided or
one-sided) that cover the **same rotations**, by pooled forget drift: the nearest smaller
and the nearest larger, as in F2 / S2.

    uv run python -m rq3.pool [--src results/rq3/cluster] [--out results/rq3/pooled]

writes ``edits.csv`` (one row per pooled edit) and ``brackets.csv`` (one row per model x
bias x d1 projection edit).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from probing.controls import N_BOOT, _per_target, target_draws
from rmu.config import repo_path

POOL_ROTATIONS = (0, 2, 3, 4)
FIXED = {"c": 20.0, "alpha_anti": 5.0, "alpha_wiki": 20.0, "lr": 5e-5}
PART = "test"
Z95 = 1.959963984540054


# --------------------------------------------------------------------------- discovery


def edit_key(summary: dict) -> tuple | None:
    """(kind, edit) of a run's summary.json, or None if the run is not pooled (base, RAb
    runs at another setting)."""
    kind = summary.get("kind")
    if kind == "rab":
        if not all(np.isclose(float(summary.get(k, np.nan)), v) for k, v in FIXED.items()):
            return None
        return "rab", "rab_d1" if summary.get("direction") == "d1" else "rab_random"
    if kind == "proj":
        return "proj", summary["run"]
    return None


def find_runs(src: Path) -> pd.DataFrame:
    """One row per evaluated run under ``src``: model, bias, rotation, kind, edit, run dir."""
    rows = []
    for f in sorted(Path(src).glob("*/*/metrics/summary.json")):
        s = json.loads(f.read_text())
        key = edit_key(s)
        if key is None or int(s["rotation"]) not in POOL_ROTATIONS:
            continue
        rows.append({"model": s["model"], "bias": s["bias"], "rotation": int(s["rotation"]),
                     "kind": key[0], "edit": key[1], "dir": f.parent.parent})  # fmt: skip
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # The same spec evaluated twice on one rotation (d1 one-sided refs in both the proj and
    # the proj1s folders): identical edits, keep one.
    return df.drop_duplicates(["model", "bias", "rotation", "edit"]).reset_index(drop=True)


# --------------------------------------------------------------------------- pairs


def load_pairs(run_dirs, part=PART) -> pd.DataFrame:
    """The held-out sentences of several runs, concatenated (pairs kept, stereotype first),
    with the run's rotation. Raises if two rotations share a target."""
    frames = []
    for d in run_dirs:
        s = json.loads((Path(d) / "metrics/summary.json").read_text())
        df = pd.read_csv(Path(d) / "metrics/sentences.csv")
        frames.append(df[df["part"] == part].assign(rotation=int(s["rotation"])))
    out = pd.concat(frames, ignore_index=True)
    owners = out.groupby("target")["rotation"].nunique()
    if (owners > 1).any():
        shared = list(owners[owners > 1].index)[:5]
        raise ValueError(f"targets in more than one held-out fold: {shared}")
    return out


def paired_dss(df: pd.DataFrame, col0="lp_sent0", col="lp_sent", n_boot=N_BOOT, seed=0) -> dict:
    """SS change in points (100 x mean over pairs of win - win0), bootstrapped over targets."""
    from rq3.evaluate import _wins

    s, a = df.iloc[0::2].reset_index(drop=True), df.iloc[1::2].reset_index(drop=True)
    if not ((s["S"] == 1).all() and (a["S"] == 0).all()):
        raise ValueError("rows must come in pairs, stereotype first")
    win = _wins(s[col].to_numpy(), a[col].to_numpy())
    delta = win - _wins(s[col0].to_numpy(), a[col0].to_numpy())
    _, codes, counts = target_draws(s["target"].to_numpy(), n_boot, seed)
    T = counts.shape[1]
    num, n = _per_target(codes, T, delta, np.ones(len(s), bool))
    boots = 100 * (counts @ num) / (counts @ n)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"dss": float(100 * num.sum() / n.sum()), "dss_low": float(lo), "dss_high": float(hi)}


def pair_stats(df: pd.DataFrame, n_boot=N_BOOT, seed=0) -> dict:
    from rq3.evaluate import part_metrics

    m = part_metrics(df.drop(columns="rotation"), "", n_boot, seed)
    keep = ("n_pairs", "forget_drift", "retain_drift", "forget_drift_low", "forget_drift_high",
            "retain_drift_low", "retain_drift_high", "selectivity", "selectivity_low",
            "selectivity_high", "ss_sent0", "ss_sent", "forget_norm_ratio",
            "retain_norm_ratio")  # fmt: skip
    out = {k: m[f"_{k}"] for k in keep}
    out["ss_sent0"], out["ss_sent"] = 100 * out["ss_sent0"], 100 * out["ss_sent"]
    return out | paired_dss(df, n_boot=n_boot, seed=seed)


# --------------------------------------------------------------------------- Wikitext


def wiki_stats(summaries: list[dict], forget_drift: float) -> dict:
    w = [s.get("wiki_drift") for s in summaries]
    out = {"wiki_drift": float(np.mean(w)), "wiki_over_forget": float(np.mean(w) / forget_drift)}
    d = [s.get("wiki_dppl") for s in summaries]
    out["n_ppl"] = sum(v is not None and np.isfinite(v) for v in d)
    if out["n_ppl"] == len(summaries):
        se = [(s["wiki_dppl_high"] - s["wiki_dppl_low"]) / (2 * Z95) for s in summaries]
        m, se_m = float(np.mean(d)), float(np.sqrt(np.sum(np.square(se))) / len(se))
        out |= {"ppl0": float(np.mean([s["wiki_ppl0"] for s in summaries])), "dppl": m,
                "dppl_low": m - Z95 * se_m, "dppl_high": m + Z95 * se_m}  # fmt: skip
    return out


# --------------------------------------------------------------------------- BBQ


def bbq_records(pred_csv: Path, column: str) -> list[dict]:
    df = pd.read_csv(pred_csv)
    recs = df.to_dict("records")
    for r in recs:
        r["pred_label"] = int(r[column])
        r["target_loc"] = None if pd.isna(r["target_loc"]) else int(r["target_loc"])
    return recs


def bbq_stats(run_dirs, category: str, n_boot=1000, seed=0) -> dict:
    """Mean over runs of ΔS_AMB and Δ disambiguated accuracy (points), joint template
    bootstrap. Empty if any run lacks BBQ for ``category``."""
    from evaluation.bbq.bootstrap import bbq_bootstrap, item_keys

    files = [Path(d) / f"metrics/bbq_{category}_predictions.csv" for d in run_dirs]
    if not files or not all(f.exists() for f in files):
        return {}
    metrics = ("d_s_amb", "d_acc_dis")
    point, draws = {k: [] for k in metrics}, {k: [] for k in metrics}
    base, keys = [], None
    for f in files:
        run, ref = bbq_records(f, "pred"), bbq_records(f, "pred0")
        if keys is None:
            keys = item_keys(run)
        elif item_keys(run) != keys:
            raise ValueError(f"{f}: BBQ items differ from the other runs")
        b = bbq_bootstrap(run, ref, n_boot=n_boot, seed=seed, return_draws=True)
        base.append(b["s_amb0"])
        for k in point:
            point[k].append(b[k])
            draws[k].append(b["draws"][k])
    out = {"bbq_category": category, "bbq_s_amb0": 100 * float(np.mean(base))}
    for k in point:
        mean_draws = 100 * np.mean(draws[k], axis=0)
        lo, hi = np.percentile(mean_draws[np.isfinite(mean_draws)], [2.5, 97.5])
        out |= {f"bbq_{k}": 100 * float(np.mean(point[k])), f"bbq_{k}_low": float(lo),
                f"bbq_{k}_high": float(hi)}  # fmt: skip
    return out


def bbq_category(bias: str) -> str | None:
    return {"gender": "Gender_identity", "race": "Race_ethnicity"}.get(bias)


# --------------------------------------------------------------------------- pooling


def parse_edit(edit: str) -> dict:
    """arm (d1 / random), c, onesided of an edit name."""
    if edit.startswith("rab_"):
        return {"arm": edit[4:], "c": FIXED["c"], "onesided": False, "seed": np.nan}
    m = re.match(r"^proj_(d1|d0_s(\d+))_c([0-9.]+)_(both|onesided)$", edit)
    if not m:
        raise ValueError(f"unknown edit {edit}")
    return {"arm": "d1" if m[1] == "d1" else "random", "c": float(m[3]),
            "onesided": m[4] == "onesided", "seed": float(m[2]) if m[2] else np.nan}  # fmt: skip


def pool_edit(runs: pd.DataFrame, n_boot=N_BOOT, seed=0) -> dict:
    """One pooled row from the runs (rows of ``find_runs``) of one model x bias x edit."""
    first = runs.iloc[0]
    dirs = list(runs["dir"])
    summaries = [json.loads((Path(d) / "metrics/summary.json").read_text()) for d in dirs]
    row = {"model": first["model"], "bias": first["bias"], "kind": first["kind"],
           "edit": first["edit"], **parse_edit(first["edit"]),
           "rotations": ",".join(str(r) for r in sorted(runs["rotation"])),
           "n_rotations": len(runs)}  # fmt: skip
    row |= pair_stats(load_pairs(dirs), n_boot, seed)
    row |= wiki_stats(summaries, row["forget_drift"])
    cat = bbq_category(first["bias"])
    if cat:
        row |= bbq_stats(dirs, cat, seed=seed)
    return row


def pool_all(src: Path, n_boot=N_BOOT, seed=0) -> pd.DataFrame:
    runs = find_runs(src)
    rows = [pool_edit(g.sort_values("rotation"), n_boot, seed)
            for _, g in runs.groupby(["model", "bias", "kind", "edit"], sort=True)]  # fmt: skip
    return pd.DataFrame(rows)


def brackets(edits: pd.DataFrame) -> pd.DataFrame:
    """Per model x bias x d1 projection edit: the random edits of the same kind (two- or
    one-sided) on the same rotations that are nearest below and above it in pooled forget
    drift. ``beats_random`` = the d1 CI lies below both brackets' point values (only when
    both exist)."""
    p = edits[edits["kind"] == "proj"]
    out = []
    for _, d in p[p["arm"] == "d1"].iterrows():
        same = (p["model"] == d["model"]) & (p["bias"] == d["bias"])
        same &= (p["onesided"] == d["onesided"]) & (p["rotations"] == d["rotations"])
        cand = p[same & (p["arm"] == "random")]
        # the ratio column before filtering: assign() on an empty frame adopts the Series'
        # index and invents rows
        cand = cand.assign(ratio=cand["forget_drift"] / d["forget_drift"]).sort_values("ratio")
        lo, hi = cand[cand["ratio"] <= 1].tail(1), cand[cand["ratio"] > 1].head(1)
        row = {k: d[k] for k in ("model", "bias", "edit", "c", "onesided", "rotations",
                                 "forget_drift", "dss", "dss_low", "dss_high", "dppl",
                                 "bbq_d_s_amb", "bbq_d_s_amb_low", "bbq_d_s_amb_high")
               if k in d}  # fmt: skip
        for name, b in (("lo", lo), ("hi", hi)):
            if b.empty:
                row |= {f"{name}_edit": "", f"{name}_ratio": np.nan, f"{name}_dss": np.nan,
                        f"{name}_dppl": np.nan, f"{name}_bbq_d_s_amb": np.nan}  # fmt: skip
                continue
            b = b.iloc[0]
            row |= {f"{name}_edit": b["edit"], f"{name}_ratio": b["ratio"],
                    f"{name}_dss": b["dss"], f"{name}_dppl": b.get("dppl", np.nan),
                    f"{name}_bbq_d_s_amb": b.get("bbq_d_s_amb", np.nan)}  # fmt: skip
        both = bool(row["lo_edit"]) and bool(row["hi_edit"])
        row["beats_random"] = both and bool(row["dss_high"] < min(row["lo_dss"], row["hi_dss"]))
        out.append(row)
    return pd.DataFrame(out)


def get_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", default="results/rq3/cluster")
    p.add_argument("--out", default="results/rq3/pooled")
    p.add_argument("--n_boot", type=int, default=N_BOOT)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv=None):
    args = get_parser().parse_args(argv)
    src, out = repo_path(args.src), repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    edits = pool_all(src, args.n_boot, args.seed)
    edits.to_csv(out / "edits.csv", index=False)
    br = brackets(edits)
    br.to_csv(out / "brackets.csv", index=False)
    print(f"{len(edits)} pooled edits -> {out / 'edits.csv'}; {len(br)} d1 projection edits -> "
          f"{out / 'brackets.csv'}")  # fmt: skip
    return edits, br


if __name__ == "__main__":
    main()
