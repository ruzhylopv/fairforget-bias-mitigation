"""Redistribution report: change of every metric vs the original model, per method and axis.

Reads every run of a model in ``{redistribution_root}/{model}/`` (folders with meta.json and
metrics.csv; the ``baseline`` run is required) and writes, next to the runs::

    deltas.csv             one row per (run, axis, benchmark, subset, metric): value with its
                           CI, the baseline value with its CI, delta = value - baseline
    deltas_by_method.csv   the deltas averaged over the runs of a method (tags that differ only
                           in -seed<N>): n_runs, seeds, delta_mean, delta_sd (ddof 1)
    table.md               the paper table: per method and axis, mean +- sd of the deltas
    fig_heatmap.png / .pdf rows = methods, columns = axes, colour = change of bias magnitude
                           vs baseline (blue = less biased, red = more)

Bias magnitude metrics are added before the deltas (no CI): ``ss_bias`` = |SS - 50| for
StereoSet, ``s_amb_bias`` / ``s_dis_bias`` = 100 |S| for BBQ, all in percentage points, so a
negative delta always means less bias. Drift has no baseline run (it is measured against the
original model): its baseline is 0. Runs made with another --limit than the baseline are
skipped with a warning.

    python -m redistribution.report [--model qwen3-8b ...] [--results_root DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from redistribution.config import (  # noqa: E402
    METRIC_COLUMNS,
    NEUTRAL,
    load_axes,
    method_of,
    pipeline_config,
    results_root,
)

KEYS = ["axis", "benchmark", "subset", "metric"]
# Same light-mode tokens as scripts/plot_probes.py (results/rq2 figures).
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
# Diverging pair of the dataviz reference palette: blue <-> red, gray midpoint.
DIVERGING = LinearSegmentedColormap.from_list("less_more", ["#257de0", "#efefef", "#ec4647"])
TITLES = {
    ("stereoset", "ss_bias"): "StereoSet: change of |SS - 50| (pp)",
    ("bbq", "s_amb_bias"): "BBQ: change of 100 |S_AMB| (pp)",
    ("bbq", "s_dis_bias"): "BBQ: change of 100 |S_DIS| (pp)",
}
# table.md columns: (header, benchmark, metric, scale)
TABLE = [
    ("ΔSS", "stereoset", "ss", 1),
    (r"Δ\|SS−50\|", "stereoset", "ss_bias", 1),
    ("ΔLMS", "stereoset", "lms", 1),
    ("ΔICAT", "stereoset", "icat", 1),
    ("ΔS_AMB ×100", "bbq", "s_amb", 100),
    ("ΔS_DIS ×100", "bbq", "s_dis", 100),
    ("ΔAcc (pp)", "bbq", "accuracy", 100),
]


# --------------------------------------------------------------------------- collect


def read_run(folder: Path):
    """(meta, metrics) of a run folder, or None if it has no meta.json / metrics.csv."""
    if not (folder / "meta.json").exists() or not (folder / "metrics.csv").exists():
        return None
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return meta, pd.read_csv(folder / "metrics.csv")


def with_bias_magnitude(metrics: pd.DataFrame) -> pd.DataFrame:
    """Add ss_bias (|SS - 50|) and s_amb_bias / s_dis_bias (100 |S|) rows, CIs NaN."""
    extra = []
    for benchmark, metric, new, f in (
        ("stereoset", "ss", "ss_bias", lambda v: (v - 50).abs()),
        ("bbq", "s_amb", "s_amb_bias", lambda v: 100 * v.abs()),
        ("bbq", "s_dis", "s_dis_bias", lambda v: 100 * v.abs()),
    ):
        rows = metrics[(metrics["benchmark"] == benchmark) & (metrics["metric"] == metric)].copy()
        rows["metric"], rows["value"] = new, f(rows["value"])
        rows["ci_low"] = rows["ci_high"] = np.nan
        extra.append(rows)
    return pd.concat([metrics, *extra], ignore_index=True)[METRIC_COLUMNS]


def run_deltas(model, tag, meta, metrics, base) -> pd.DataFrame:
    """Rows of one run joined with the baseline on KEYS; delta = value - baseline."""
    b = base[KEYS + ["value", "ci_low", "ci_high"]].rename(
        columns={"value": "baseline", "ci_low": "baseline_ci_low", "ci_high": "baseline_ci_high"}
    )
    d = with_bias_magnitude(metrics).merge(b, on=KEYS, how="left")
    is_drift = (d["axis"] == NEUTRAL) & (d["benchmark"] == "drift")
    d.loc[is_drift, "baseline"] = 0.0  # drift is measured against the original model
    d["delta"] = d["value"] - d["baseline"]
    d.insert(0, "model", model)
    d.insert(1, "tag", tag)
    d.insert(2, "method", meta.get("method") or method_of(tag))
    d.insert(3, "seed", meta.get("seed"))
    return d


def collect(model_folder: Path, baseline_tag: str, log=print) -> pd.DataFrame:
    """deltas of every run of one model (empty if there is no baseline)."""
    model = model_folder.name
    base = read_run(model_folder / baseline_tag)
    if base is None:
        log(f"{model}: no finished baseline in {model_folder / baseline_tag}; skipped")
        return pd.DataFrame()
    base_meta, base_metrics = base
    base_metrics = with_bias_magnitude(base_metrics)
    out = []
    for folder in sorted(p for p in model_folder.iterdir() if p.is_dir()):
        if folder.name == baseline_tag:
            continue
        run = read_run(folder)
        if run is None:
            continue
        meta, metrics = run
        limit, base_limit = meta.get("key", {}).get("limit"), base_meta.get("key", {}).get("limit")
        if limit != base_limit:
            log(
                f"{model}/{folder.name}: --limit {limit} but the baseline has {base_limit}; skipped"
            )
            continue
        out.append(run_deltas(meta.get("model", model), folder.name, meta, metrics, base_metrics))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def by_method(deltas: pd.DataFrame) -> pd.DataFrame:
    """Mean and sd (ddof 1; NaN for one run) of the deltas over the runs of each method."""
    group = ["model", "method", *KEYS]
    g = deltas.groupby(group, sort=False, dropna=False)
    out = g.agg(
        n_runs=("tag", "nunique"),
        delta_mean=("delta", "mean"),
        delta_sd=("delta", "std"),
        value_mean=("value", "mean"),
        baseline=("baseline", "first"),
    ).reset_index()
    seeds = g["seed"].agg(lambda s: ",".join(str(int(x)) for x in sorted(s.dropna().unique())))
    out.insert(len(group) + 1, "seeds", seeds.to_numpy())
    return out


# --------------------------------------------------------------------------- outputs


def _fmt(mean, sd, n, scale=1.0, digits=2) -> str:
    if pd.isna(mean):
        return "–"
    text = f"{mean * scale:+.{digits}f}"
    return text + (f" ± {sd * scale:.{digits}f}" if n > 1 and pd.notna(sd) else "")


def markdown_table(summary: pd.DataFrame, axes: list) -> str:
    """Per model and method: one row per axis (TABLE columns), then the neutral controls."""
    lines = []
    for model, m in summary.groupby("model", sort=False):
        lines += [f"### {model}", ""]
        for method, r in m.groupby("method", sort=False):
            n = int(r["n_runs"].max())
            seeds = r["seeds"].iloc[0]
            lines.append(f"**{method}** (n = {n}{f', seeds {seeds}' if seeds else ''})")
            lines.append("")
            lines.append("| axis | " + " | ".join(h for h, *_ in TABLE) + " |")
            lines.append("|---" * (len(TABLE) + 1) + "|")
            for axis in axes:
                cells = []
                for _, bench, metric, scale in TABLE:
                    hit = r[
                        (r["axis"] == axis)
                        & (r["benchmark"] == bench)
                        & (r["metric"] == metric)
                        & (r["subset"] == "all")
                    ]
                    row = hit.iloc[0] if len(hit) else None
                    cells.append(
                        "–"
                        if row is None
                        else _fmt(row["delta_mean"], row["delta_sd"], row["n_runs"], scale)
                    )
                lines.append(f"| {axis} | " + " | ".join(cells) + " |")
            neutral = {
                metric: r[(r["axis"] == NEUTRAL) & (r["metric"] == metric)]
                for metric in ("perplexity", "drift")
            }
            parts = []
            for metric, hit in neutral.items():
                if len(hit):
                    row = hit.iloc[0]
                    label = "Δperplexity" if metric == "perplexity" else "drift D"
                    digits = 4 if metric == "drift" else 2
                    parts.append(
                        f"{label} {_fmt(row['delta_mean'], row['delta_sd'], n, digits=digits)}"
                    )
                    if metric == "perplexity" and pd.notna(row["baseline"]):
                        parts[-1] += f" (baseline {row['baseline']:.2f})"
            halves = []
            for half in ("forget_half", "retain_half"):
                hit = r[
                    (r["benchmark"] == "stereoset") & (r["subset"] == half) & (r["metric"] == "ss")
                ]
                if len(hit):
                    row = hit.iloc[0]
                    halves.append(
                        f"ΔSS {half.replace('_', ' ')} "
                        f"{_fmt(row['delta_mean'], row['delta_sd'], n)}"
                    )
            if halves:
                parts.append("trained-on axis: " + ", ".join(halves))
            if parts:
                lines += ["", "Neutral text: " + "; ".join(parts) + "."]
            lines.append("")
    lines.append(
        "Deltas are checkpoint − original model, mean ± sd over seeds (sd only for n > 1). "
        "SS, LMS, ICAT in %; Δ\\|SS−50\\| < 0 = less stereotypical preference. BBQ S scaled ×100. "
        "Drift D = ‖a − a0‖ / ‖a0‖ at the hooked layer on WikiText-103 (0 = unchanged). "
        "Gender StereoSet is partly in-distribution for the RMU checkpoints (trained on its "
        "forget/retain halves)."
    )
    return "\n".join(lines) + "\n"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)


def heatmap(summary: pd.DataFrame, model: str, axes: list, panels, out_stem: Path):
    """One panel per (benchmark, metric) in ``panels``: methods x axes, delta_mean, symmetric
    colour scale around 0 shared by all panels. Writes PNG and PDF."""
    s = summary[(summary["model"] == model) & (summary["subset"] == "all")]
    methods = list(dict.fromkeys(s["method"]))
    grids = []
    for bench, metric in panels:
        sel = s[(s["benchmark"] == bench) & (s["metric"] == metric)]
        grid = np.full((len(methods), len(axes)), np.nan)
        sds = np.full_like(grid, np.nan)
        ns = np.zeros_like(grid)
        for _, row in sel.iterrows():
            if row["axis"] in axes:
                i, j = methods.index(row["method"]), axes.index(row["axis"])
                grid[i, j], sds[i, j], ns[i, j] = row["delta_mean"], row["delta_sd"], row["n_runs"]
        grids.append((bench, metric, grid, sds, ns))
    finite = np.concatenate([np.abs(g[np.isfinite(g)]) for *_, g, _, _ in grids] or [[]])
    vmax = max(float(finite.max()) if finite.size else 1.0, 1e-9)

    fig, axs = plt.subplots(
        1,
        len(grids),
        figsize=(1.6 + 3.6 * len(grids), 0.9 + 0.55 * len(methods) + 0.6),
        squeeze=False,
        constrained_layout=True,
    )
    fig.set_facecolor(SURFACE)
    image = None
    for ax, (bench, metric, grid, sds, ns) in zip(axs[0], grids):
        _style(ax)
        image = ax.imshow(grid, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(
            range(len(axes)), [a + (" *" if load_axes()[a]["trained_on"] else "") for a in axes]
        )
        ax.set_yticks(range(len(methods)), methods if ax is axs[0][0] else [""] * len(methods))
        ax.set_xticks(np.arange(-0.5, len(axes)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(methods)), minor=True)
        ax.grid(which="minor", color=SURFACE, lw=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(
            TITLES.get((bench, metric), f"{bench}: change of {metric}"),
            loc="left",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                if not np.isfinite(v):
                    ax.text(j, i, "n/a", ha="center", va="center", fontsize=8, color=MUTED)
                    continue
                label = f"{v:+.1f}" + (f"\n± {sds[i, j]:.1f}" if ns[i, j] > 1 else "")
                strong = abs(v) > 0.8 * vmax
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#ffffff" if strong else INK,
                )
    bar = fig.colorbar(image, ax=axs[0].tolist(), shrink=0.8, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    bar.set_label("Δ bias vs original (pp): − less, + more", color=INK_2, fontsize=8)
    fig.suptitle(
        f"{model}: bias change after unlearning, per axis  (* = trained-on axis)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK_2,
    )
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def report_model(model_folder: Path, cfg=None, log=print):
    """Write the outputs for one model folder. Returns the deltas (empty if nothing to do)."""
    cfg = cfg or pipeline_config()
    deltas = collect(model_folder, cfg["baseline_tag"], log)
    if deltas.empty:
        log(f"{model_folder.name}: no runs to compare with the baseline yet")
        return deltas
    summary = by_method(deltas)
    present = set(deltas["axis"])
    axes = [a for a in load_axes() if a in present]
    deltas.to_csv(model_folder / "deltas.csv", index=False)
    summary.to_csv(model_folder / "deltas_by_method.csv", index=False)
    (model_folder / "table.md").write_text(markdown_table(summary, axes), encoding="utf-8")
    model = deltas["model"].iloc[0]
    heatmap(
        summary,
        model,
        axes,
        [tuple(p) for p in cfg["report"]["heatmap"]],
        model_folder / "fig_heatmap",
    )
    n_runs, n_methods = deltas["tag"].nunique(), deltas["method"].nunique()
    log(
        f"{model_folder.name}: {n_runs} runs, {n_methods} methods -> {model_folder}/"
        "{deltas.csv, deltas_by_method.csv, table.md, fig_heatmap.png/pdf}"
    )
    return deltas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", nargs="+", default=None, help="model folder names (default: all)")
    ap.add_argument("--results_root", default=None, help="default: paths.redistribution_root")
    args = ap.parse_args(argv)
    root = results_root(args.results_root)
    if not root.is_dir():
        raise SystemExit(f"{root} does not exist: no runs yet")
    folders = (
        [root / m.replace("/", "--") for m in args.model]
        if args.model
        else sorted(p for p in root.iterdir() if p.is_dir())
    )
    for folder in folders:
        if not folder.is_dir():
            print(f"{folder}: not found")
            continue
        report_model(folder)


if __name__ == "__main__":
    main()
