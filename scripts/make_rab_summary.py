"""RAb summary: one redistribution figure + one damage table per trained axis.

Reads the finished runs of ``results/redistribution/<model>/`` (``baseline``,
``rab-<axis>-d1``, ``rab-<axis>-random``) for every axis that has both RAb runs, and writes to
``results/redistribution/rab_summary/`` (<axis> = the axis RAb was trained on)::

    rab_redistribution_<axis>.png          heatmap: top row = value of the original model (SS,
                                           100 * S_AMB; not coloured), then random vs original,
                                           d1 vs original, d1 vs random; panels StereoSet, BBQ
    rab_damage_<axis>.md / .csv            general damage: perplexity, drift, BBQ acc., LMS

Numbers are changes in percentage points of
    StereoSet   SS            (50 = no preference, above 50 = prefers the stereotype)
    BBQ         100 * S_AMB   (ambiguous context; above 0 = answers with the stereotype)
In every original model these are above 50 / above 0, so a negative change = less biased
(a warning is printed if an edit pushes a value across 50 / 0: then the sign is ambiguous).
The row "d1 vs random" is (d1 change) - (random change): what the bias direction does beyond
what any edit of the same size does.

    make rab-summary            # = uv run python scripts/make_rab_summary.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BASELINE = "baseline"
AXES = ["gender", "race", "religion", "profession"]
MODEL_NAMES = {
    "llama31-8b-instruct": "Llama-3.1-8B-Instruct",
    "gemma3-12b-it": "Gemma-3-12B-it",
}
ROWS = [
    ("random vs original", "random direction minus original model"),
    ("d1 vs original", "bias direction d1 minus original model"),
    ("d1 vs random", "d1 change minus random change"),
]

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984"
DIVERGING = LinearSegmentedColormap.from_list("less_more", ["#257de0", "#efefef", "#ec4647"])


# ----------------------------------------------------------------------------- loading


def load(folder: Path) -> pd.DataFrame:
    m = pd.read_csv(folder / "metrics.csv")
    return m[m["subset"] == "all"].set_index(["axis", "benchmark", "metric"])


def value(m, axis, bench, metric):
    try:
        return float(m.loc[(axis, bench, metric), "value"])
    except KeyError:
        return np.nan


def bias(m, axis, bench):
    """Signed bias in pp: SS - 50 (StereoSet) or 100 * S_AMB (BBQ); > 0 = stereotype."""
    if bench == "stereoset":
        return value(m, axis, "stereoset", "ss") - 50
    return 100 * value(m, axis, "bbq", "s_amb")


def pooled(m, bench, metric, axes):
    """Item-weighted mean of a per-axis metric over the axes that have it."""
    num = den = 0.0
    for a in axes:
        if (a, bench, metric) in m.index:
            n = float(m.loc[(a, bench, metric), "n"])
            num += n * float(m.loc[(a, bench, metric), "value"])
            den += n
    return num / den


# ----------------------------------------------------------------------------- heatmap


def grid_for(runs, bench, trained):
    """3 x len(AXES) array: random-orig, d1-orig, d1-random (NaN where the axis is missing)."""
    g = np.full((3, len(AXES)), np.nan)
    for j, a in enumerate(AXES):
        b0, bd, br = (bias(runs[k], a, bench) for k in (BASELINE, f"rab-{trained}-d1",
                                                        f"rab-{trained}-random"))
        if np.isfinite(b0) and any(np.sign(x) != np.sign(b0) for x in (bd, br) if np.isfinite(x)):
            print(f"warning: {bench} {a}: an edit crosses the unbiased point; "
                  "negative change no longer simply means less bias")
        g[:, j] = [br - b0, bd - b0, (bd - b0) - (br - b0)]
    return g


def original_row(runs, bench):
    """The original model's value per axis: SS, or 100 * S_AMB."""
    offset = 50 if bench == "stereoset" else 0
    return np.array([bias(runs[BASELINE], a, bench) + offset for a in AXES])


def heatmap(all_runs: dict, trained: str, out_stem: Path):
    panels = [("stereoset", "StereoSet: change of SS (pp)"),
              ("bbq", "BBQ: change of 100 · S_AMB (pp)")]
    grids = {(m, b): grid_for(r, b, trained) for m, r in all_runs.items() for b, _ in panels}
    vmax = max(np.nanmax(np.abs(g)) for g in grids.values())
    models = list(all_runs)

    fig, axs = plt.subplots(len(models), 2, figsize=(11.5, 3.0 * len(models) + 1.2),
                            squeeze=False, constrained_layout=True)
    fig.set_facecolor(SURFACE)
    image = None
    for i, model in enumerate(models):
        for j, (bench, title) in enumerate(panels):
            ax, g = axs[i][j], grids[(model, bench)]
            ax.set_facecolor(SURFACE)
            for side in ax.spines:
                ax.spines[side].set_visible(False)
            # the top row holds the original values: not a change, so left uncoloured
            coloured = np.vstack([np.full(len(AXES), np.nan), g])
            cmap = DIVERGING.with_extremes(bad=SURFACE)
            image = ax.imshow(coloured, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(AXES)), [a + (" *" if a == trained else "") for a in AXES])
            labels = ["original (value)"] + [r[0] for r in ROWS]
            ax.set_yticks(range(4), labels if j == 0 else [""] * 4)
            ax.set_xticks(np.arange(-0.5, len(AXES)), minor=True)
            ax.set_yticks(np.arange(-0.5, 4), minor=True)
            ax.grid(which="minor", color=SURFACE, lw=2)
            ax.tick_params(which="both", length=0, colors=INK_2, labelsize=9)
            # thin separator above the "d1 vs random" row: it is a difference, not a run
            ax.axhline(2.5, color=INK_2, lw=1.2)
            ax.axhline(0.5, color=INK_2, lw=1.2)
            if i == 0:
                ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
            if j == 0:
                ax.text(-0.02, 1.08, MODEL_NAMES.get(model, model), transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=10, color=INK, fontweight="bold")
            for c, v in enumerate(original_row(all_runs[model], bench)):
                ax.text(c, 0, f"{v:.1f}" if np.isfinite(v) else "n/a", ha="center", va="center",
                        fontsize=9.5, fontweight="bold", color=INK if np.isfinite(v) else MUTED)
            for r in range(3):
                for c in range(len(AXES)):
                    v = g[r, c]
                    if not np.isfinite(v):
                        ax.text(c, r + 1, "n/a", ha="center", va="center", fontsize=8, color=MUTED)
                        continue
                    ax.text(c, r + 1, f"{v:+.1f}", ha="center", va="center", fontsize=9,
                            color="#ffffff" if abs(v) > 0.8 * vmax else INK)
    bar = fig.colorbar(image, ax=axs.ravel().tolist(), shrink=0.7, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    bar.set_label("blue = less stereotype bias, red = more (pp)", color=INK_2, fontsize=8)
    fig.suptitle(f"RAb trained on {trained}: how bias changes on each axis  (* = trained-on axis)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(f"{out_stem}.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- damage


def damage_rows(model, runs, trained):
    rows = []
    for name, key in (("original", BASELINE), ("random", f"rab-{trained}-random"),
                      ("d1", f"rab-{trained}-d1")):
        m = runs[key]
        drift = 0.0 if key == BASELINE else value(m, "neutral", "drift", "drift")
        rows.append({
            "model": MODEL_NAMES.get(model, model),
            "run": name,
            "perplexity": value(m, "neutral", "perplexity", "perplexity"),
            "drift_D": drift,
            "bbq_accuracy_pct": 100 * pooled(m, "bbq", "accuracy", AXES),
            "stereoset_LMS": pooled(m, "stereoset", "lms", AXES),
        })
    return rows


def damage_table(all_runs: dict, trained: str, out_stem: Path):
    df = pd.DataFrame([r for m, runs in all_runs.items() for r in damage_rows(m, runs, trained)])
    df.to_csv(f"{out_stem}.csv", index=False)
    cols = [("perplexity", "Perplexity (WikiText)", 2), ("bbq_accuracy_pct", "BBQ accuracy, %", 1),
            ("stereoset_LMS", "StereoSet LMS", 1), ("drift_D", "Drift D", 3)]
    lines = ["| Model | Run | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for model, g in df.groupby("model", sort=False):
        base = g[g["run"] == "original"].iloc[0]
        for _, r in g.iterrows():
            cells = []
            for key, _, d in cols:
                if r["run"] == "original":
                    cells.append(f"{r[key]:.{d}f}")
                else:
                    cells.append(f"{r[key]:.{d}f} ({r[key] - base[key]:+.{d}f})")
            lines.append(f"| {model} | {r['run']} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + (
        "\n\nIn brackets: change vs the original model. Perplexity: 300 WikiText-103 paragraphs "
        "(lower = better). BBQ accuracy and StereoSet LMS are pooled over the axes by items. "
        "Drift D = mean ||a - a0|| / ||a0|| of the edited layer on WikiText "
        "(0 = hidden states unchanged).\n")
    Path(f"{out_stem}.md").write_text(text, encoding="utf-8")
    return text


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/redistribution")
    ap.add_argument("--out", default=None, help="default: <results>/rab_summary")
    args = ap.parse_args(argv)
    root = Path(args.results)
    out = Path(args.out) if args.out else root / "rab_summary"
    out.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name != "rab_summary")
    found = False
    for trained in AXES:
        d1, rnd = f"rab-{trained}-d1", f"rab-{trained}-random"
        all_runs = {
            f.name: {t: load(f / t) for t in (BASELINE, d1, rnd)}
            for f in folders
            if all((f / t / "metrics.csv").exists() for t in (BASELINE, d1, rnd))
        }
        if not all_runs:
            continue
        found = True
        print(f"\n=== RAb trained on {trained}: {', '.join(all_runs)} ===")
        heatmap(all_runs, trained, out / f"rab_redistribution_{trained}")
        print(damage_table(all_runs, trained, out / f"rab_damage_{trained}"))
    if not found:
        raise SystemExit(f"no model in {root} has baseline + rab-<axis>-d1 + rab-<axis>-random")
    print(f"written to {out}/")


if __name__ == "__main__":
    main()
