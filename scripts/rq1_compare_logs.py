"""Check that a rerun reproduces an earlier run: two losses.csv (or two sweep.csv) files.

The RQ1 gender rerun must reproduce the oct18 runs, which used the same settings (training is
deterministic, see results/adaptive-rmu-oct18/03/03.ipynb). For each OLD NEW pair this checks

* the same number of rows (steps, or layers for a sweep.csv);
* ``forget_ids`` identical at every step (same batches, in the same order);
* every numeric column the two files share: max absolute and relative difference, PASS if
  the relative difference is at most --rtol (0 = bit-identical as written to the CSV).

Columns only one file has (e.g. the newer frozen_word_norm / frozen_special_norm) are listed,
not compared. Exits 1 if any pair fails.

    R=results/rq1/lapa-12b-instruct/gender
    uv run python scripts/rq1_compare_logs.py \\
        results/adaptive-rmu-oct18/03/03logs.csv $R/l7-paired/losses.csv \\
        results/layer-sweep-adap-rmu-oct18/06/sweep.csv $R/sweep/sweep.csv
"""

import argparse
import sys

import numpy as np
import pandas as pd

DEFAULT_RTOL = 1e-6


def key_column(df):
    """Rows are matched by step (losses.csv) or by layer (sweep.csv)."""
    return "step" if "step" in df.columns else "layer"


def compare(old, new, rtol=DEFAULT_RTOL):
    """Returns ``(ok, rows, notes)``: one row per compared column, plus notes on what differs
    structurally (row count, ids, columns only in one file)."""
    notes = []
    ok = True
    key = key_column(old)
    if key not in new.columns:
        return False, [], [f"NEW has no {key!r} column"]
    if key == "layer":
        # A sweep may cover more layers than the old one (every layer vs every 4th): compare the
        # layers OLD has, which NEW must all have.
        extra = sorted(set(new["layer"]) - set(old["layer"]))
        missing = sorted(set(old["layer"]) - set(new["layer"]))
        if extra:
            notes.append(f"layers only in NEW (not compared): {len(extra)}")
        if missing:
            ok = False
            notes.append(f"layers missing in NEW: {missing}")
        new = new[new["layer"].isin(old["layer"])]
    if len(old) != len(new):
        ok = False
        notes.append(f"row count differs: OLD {len(old)}, NEW {len(new)}")
    old = old.sort_values(key).reset_index(drop=True)
    new = new.sort_values(key).reset_index(drop=True)
    n = min(len(old), len(new))
    old, new = old.iloc[:n], new.iloc[:n]
    if not (old[key].values == new[key].values).all():
        return False, [], notes + [f"{key} values differ"]

    if "forget_ids" in old.columns and "forget_ids" in new.columns:
        same = old["forget_ids"].astype(str).values == new["forget_ids"].astype(str).values
        if not same.all():
            ok = False
            first = int(old[key].values[~same][0])
            notes.append(f"forget_ids differ at {(~same).sum()} rows (first at {key} {first})")

    only_old = sorted(set(old.columns) - set(new.columns))
    only_new = sorted(set(new.columns) - set(old.columns))
    if only_old:
        notes.append(f"only in OLD (not compared): {', '.join(only_old)}")
    if only_new:
        notes.append(f"only in NEW (not compared): {', '.join(only_new)}")

    rows = []
    for column in old.columns:
        if column in (key, "forget_ids") or column not in new.columns:
            continue
        a = pd.to_numeric(old[column], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(new[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(a).all() and np.isnan(b).all():
            continue
        nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
        both = ~np.isnan(a) & ~np.isnan(b)
        diff = np.abs(a[both] - b[both])
        scale = np.maximum(np.abs(a[both]), np.abs(b[both]))
        rel = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
        passed = nan_mismatch == 0 and (rel.max(initial=0.0) <= rtol)
        ok &= bool(passed)
        rows.append(
            {
                "column": column,
                "max_abs_diff": diff.max(initial=0.0),
                "max_rel_diff": rel.max(initial=0.0),
                "identical": bool(nan_mismatch == 0 and (diff == 0).all()),
                "nan_mismatch": nan_mismatch,
                "result": "PASS" if passed else "FAIL",
            }
        )
    return ok, rows, notes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="OLD NEW [OLD NEW ...]")
    parser.add_argument(
        "--rtol",
        type=float,
        default=DEFAULT_RTOL,
        help=f"Largest allowed relative difference per value (default {DEFAULT_RTOL}).",
    )
    args = parser.parse_args(argv)
    if len(args.files) % 2:
        parser.error("give the files as OLD NEW pairs")

    all_ok = True
    for old_path, new_path in zip(args.files[::2], args.files[1::2]):
        ok, rows, notes = compare(pd.read_csv(old_path), pd.read_csv(new_path), args.rtol)
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {old_path}  vs  {new_path}")
        for note in notes:
            print(f"      {note}")
        if rows:
            table = pd.DataFrame(rows).set_index("column")
            print(table.to_string(float_format=lambda v: f"{v:.3g}"))
        print()
    print("ALL PASS" if all_ok else "SOME FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
