"""Figures and a summary table for the RQ3 projection arm ("remove d at inference").

Reads the per-run metrics that ``rq3.evaluate`` wrote for the ``proj:`` runs, as pulled from
the cluster into ``results/rq3/cluster/rq3-proj-<model>-<bias>-r0/`` (git-ignored), and writes
into ``results/rq3/projection/``:

    summary.csv                      one row per model x bias x edit (held-out and validation)
    figures/fig1_one_sided_edit.png  what the one-sided edit does to d1^T h (lapa, gender)
    figures/fig2_dose_response.png   SS change vs edit size, d1 vs random directions
    figures/fig3_wikitext.png        Wikitext drift vs stereotype drift, d1 vs random

Usage:
    uv run python scripts/rq3_projection_report.py [--src results/rq3/cluster]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MODELS = {
    "lapa-12b-instruct": "Lapa 12B",
    "gemma3-12b-it": "Gemma 3 12B",
    "llama31-8b-instruct": "Llama 3.1 8B",
    "qwen3-8b": "Qwen3 8B",
}
BIASES = ("gender", "race", "profession")
# Validated categorical slots 1-3 (dataviz reference palette, light mode, all pairs).
COLORS = {"d1": "#257de0", "random": "#f47230", "d1 one-sided": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 9.5,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def proj_dir(src: Path, model: str, bias: str) -> Path:
    # The lapa gender job was named before the other eleven.
    name = "rq3-proj-lapa-gender-r0" if (model, bias) == ("lapa-12b-instruct", "gender") else None
    return src / (name or f"rq3-proj-{model}-{bias}-r0")


def load(src: Path) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        for bias in BIASES:
            path = proj_dir(src, model, bias) / "metrics_summary.csv"
            if not path.exists():
                print(f"missing: {path}")
                continue
            d = pd.read_csv(path)
            d = d[d["kind"] == "proj"].copy()
            d["model"], d["bias"] = model, bias
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    one = d["proj_onesided"].fillna(False).astype(bool)
    d["arm"] = np.where(d["direction"] == "d1", np.where(one, "d1 one-sided", "d1"), "random")
    for part in ("test", "val"):
        d[f"{part}_dss"] = 100 * (d[f"{part}_ss_sent"] - d[f"{part}_ss_sent0"])
        d[f"{part}_dss_low"] = 100 * (d[f"{part}_ss_sent_low"] - d[f"{part}_ss_sent0"])
        d[f"{part}_dss_high"] = 100 * (d[f"{part}_ss_sent_high"] - d[f"{part}_ss_sent0"])
    return d


def write_summary(d: pd.DataFrame, out: Path):
    cols = {
        "model": "model",
        "bias": "bias",
        "arm": "arm",
        "direction": "direction",
        "c": "c",
        "test_n_pairs": "test_pairs",
        "test_ss_sent0": "test_ss_before",
        "test_ss_sent": "test_ss_after",
        "test_dss": "test_dss_pp",
        "test_dss_low": "test_dss_ci_low_pp",
        "test_dss_high": "test_dss_ci_high_pp",
        "val_dss": "val_dss_pp",
        "test_forget_drift": "test_stereo_drift",
        "test_retain_drift": "test_anti_drift",
        "test_selectivity": "test_selectivity",
        "wiki_drift": "wiki_drift",
        "test_wiki_over_forget": "test_wiki_over_stereo",
        "test_h3": "test_h3",
    }
    s = d[list(cols)].rename(columns=cols).sort_values(["model", "bias", "arm", "c", "direction"])
    s.to_csv(out, index=False, float_format="%.6g")


def fig_one_sided(src: Path, d: pd.DataFrame, out: Path):
    """Histograms of d1^T h before and after the one-sided edit, lapa gender, held-out."""
    base = proj_dir(src, "lapa-12b-instruct", "gender")
    row = d[(d.model == "lapa-12b-instruct") & (d.bias == "gender") & (d.arm == "d1 one-sided")]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.1), sharey=True)
    for ax, c in zip(axes, (1, 20)):
        r = row[row.c == c].iloc[0]
        per = pd.read_csv(base / r["run"] / "metrics" / "sentences.csv")
        per = per[per.part == "test"]
        sign, m = r["proj_sign"], r["proj_threshold"]
        z0, z = sign * per["z0_d1"], sign * per["z_d1"]
        bins = np.linspace(min(z0.min(), z.min()), max(z0.max(), z.max()), 45)
        stereo, anti = per.S == 1, per.S == 0
        ax.hist(z0[anti], bins, color=COLORS["random"], alpha=0.35, label="anti-stereotype")
        ax.hist(z0[stereo], bins, color=COLORS["d1"], alpha=0.35, label="stereotype, before")
        ax.hist(z[stereo], bins, histtype="step", lw=2, color=COLORS["d1"],
                label="stereotype, after")  # fmt: skip
        ax.axvline(m, color=TEXT, lw=1, ls="--")
        ax.text(m, ax.get_ylim()[1] * 0.97, "threshold m ", color=TEXT, va="top", ha="right",
                fontsize=8)  # fmt: skip
        ax.set_title(f"one-sided edit, c = {c:g}")
        ax.set_xlabel("coordinate along d1 at the attribute word  (d1ᵀh)")
    axes[0].set_ylabel("sentences (held-out)")
    axes[1].legend(*axes[0].get_legend_handles_labels(), loc="upper left", fontsize=8)
    fig.suptitle(
        "Lapa, gender, held-out: only sentences above the threshold are edited",
        x=0.01, y=1.04, ha="left", fontsize=9.5, color=TEXT,
    )  # fmt: skip
    fig.savefig(out)
    plt.close(fig)


def fig_dose_response(d: pd.DataFrame, out: Path):
    """SS change vs edit size (stereotype drift), one panel per model x bias."""
    fig, axes = plt.subplots(len(BIASES), len(MODELS), figsize=(11, 7.2), sharey=True)
    for i, bias in enumerate(BIASES):
        for j, (model, label) in enumerate(MODELS.items()):
            ax = axes[i, j]
            g = d[(d.model == model) & (d.bias == bias)]
            for arm, marker in (("random", "o"), ("d1", "D"), ("d1 one-sided", "^")):
                a = g[g.arm == arm]
                ax.scatter(a["test_forget_drift"], a["test_dss"], s=34, marker=marker,
                           color=COLORS[arm], edgecolor="white", linewidth=1, zorder=3,
                           label=arm)  # fmt: skip
                if arm == "d1":
                    for _, r in a.iterrows():
                        ax.vlines(r["test_forget_drift"], r["test_dss_low"], r["test_dss_high"],
                                  color=COLORS[arm], lw=1, alpha=0.6, zorder=2)  # fmt: skip
                        ax.annotate(f"c={r['c']:g}", (r["test_forget_drift"], r["test_dss"]),
                                    xytext=(4, 3), textcoords="offset points", fontsize=7,
                                    color=TEXT2)  # fmt: skip
            ax.axhline(0, color=TEXT2, lw=0.8)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(f"{bias}\nSS change (points)")
            if i == len(BIASES) - 1:
                ax.set_xlabel("edit size: stereotype drift 1 − cos")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle(
        "Held-out StereoSet score change against edit size (lower = less stereotyped); "
        "bars: 95% CI for d1",
        y=1.06, fontsize=9.5, color=TEXT,
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_wikitext(d: pd.DataFrame, out: Path):
    """Wikitext drift vs stereotype drift, every run, all models and biases."""
    fig, ax = plt.subplots(figsize=(5, 4))
    lo = d[["test_forget_drift", "wiki_drift"]].min().min() / 2
    hi = d[["test_forget_drift", "wiki_drift"]].max().max() * 2
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=0.8, ls="--")
    ax.text(3e-7, 2e-5, "dashed: Wikitext moves\nas much as stereotypes", fontsize=7.5,
            color=TEXT2, ha="left", va="bottom", rotation=0)  # fmt: skip
    for arm, marker in (("random", "o"), ("d1", "D"), ("d1 one-sided", "^")):
        a = d[d.arm == arm]
        ax.scatter(a["test_forget_drift"], a["wiki_drift"], s=26, marker=marker,
                   color=COLORS[arm], edgecolor="white", linewidth=0.8, label=arm,
                   zorder=3)  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("stereotype drift at the attribute word")
    ax.set_ylabel("Wikitext drift (every word token)")
    ax.set_title("d1 edits land on stereotypes, not on ordinary text\n(all 4 models × 3 biases)")
    ax.legend(loc="upper left")
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", default="results/rq3/cluster")
    ap.add_argument("--out", default="results/rq3/projection")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    d = load(src)
    write_summary(d, out / "summary.csv")
    fig_one_sided(src, d, out / "figures" / "fig1_one_sided_edit.png")
    fig_dose_response(d, out / "figures" / "fig2_dose_response.png")
    fig_wikitext(d, out / "figures" / "fig3_wikitext.png")
    print(f"{len(d)} runs -> {out}")


if __name__ == "__main__":
    main()
