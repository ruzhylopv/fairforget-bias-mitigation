"""RQ1 report: is the RMU edit selective? The analysis of notebooks 03-06, for every run folder.

Reads ``<root>/<model>/<bias>/`` (default root ``results/rq1``):

    l<L>-paired/losses.csv   single-layer run, --no-split (stereotype i and its own anti-stereotype)
    l<L>-split/losses.csv    single-layer run, --split (disjoint halves of the items)
    sweep/sweep.csv          python -m rmu.layer_sweep
    activation/activation_norms.csv (or activation_norms.csv)   python -m rmu.activation_check

Each run folder may hold the rmu_config.json run_rmu writes; alpha, the hooked layer and the
split are read from it, else from the folder name (and --alpha). Writes into ``<root>``:

    rq1_activation.csv   BOS (special) vs word norm per layer and category
    rq1_runs.csv         one row per single-layer run, averaged over the last --last steps:
                         forget/retain k = |a|/|a0| and cos(a, u), corr of the two cos(a, u) curves,
                         median forget - retain cosine-to-original gap, relative drop 1 - L/L0,
                         shrinkage (1-k^2)/2 and rotation k*cos(theta) with the rotation share,
                         and the predicted optimum k* = alpha / (1 + alpha) next to the measured k
    rq1_sweep.csv        sweep.csv of every category, plus rotation share and approximation error
    rq1_best_layers.csv  per category: largest rotation term, rotation share and forget drop
    rq1_summary.md       all of the above as tables
    fig_selectivity.png  forget vs retain k and cos(a, u) per run and category
    <bias>/sweep/sweep.png   plot_layer_sweep of each category

    uv run python scripts/rq1_report.py [--root results/rq1] [--last 30] [--alpha 5]
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rmu.config import repo_path  # noqa: E402
from rmu.heldout import final_drift  # noqa: E402
from rmu.layer_sweep import LAST_STEPS, decompose  # noqa: E402
from rmu.plots import FORGET, GRID, INK, MUTED, RETAIN, SURFACE, plot_layer_sweep  # noqa: E402

RUN_NAME = re.compile(r"^l(?P<layer>\d+)-(?P<data>paired|split)$")
DEFAULT_ALPHA = 5.0
# Shown in this order; religion is not part of RQ1.
BIAS_ORDER = ["gender", "profession", "race"]


# --------------------------------------------------------------------------- single runs


def run_info(folder, default_alpha=DEFAULT_ALPHA):
    """``layer``, ``data`` (paired/split) and ``alpha`` of a run folder."""
    match = RUN_NAME.match(folder.name)
    info = {
        "layer": int(match["layer"]) if match else None,
        "data": match["data"] if match else None,
        "alpha": default_alpha,
    }
    config_path = folder / "rmu_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        alpha = config.get("alpha", default_alpha)
        info["alpha"] = float(alpha[0] if isinstance(alpha, list) else alpha)
        info["layer"] = int(config.get("layer_id", info["layer"]))
        if "split" in config:
            info["data"] = "split" if config["split"] else "paired"
    return info


def summarize_run(losses, alpha, last=LAST_STEPS):
    """The selectivity numbers of one losses.csv, over its last ``last`` steps (corr over the
    whole run, as in the notebooks)."""
    late = losses.iloc[-last:]
    rows = late.to_dict("records")
    forget, retain = decompose(rows, "forget"), decompose(rows, "retain")
    shrink, rotation = forget["forget_shrinkage"], forget["forget_rotation"]
    predicted = alpha / (1 + alpha)
    out = {
        "steps": len(losses),
        "alpha": alpha,
        "forget_k": forget["forget_k"],
        "retain_k": retain["retain_k"],
        "predicted_k": predicted,
        "forget_k_minus_predicted": forget["forget_k"] - predicted,
        "retain_k_minus_predicted": retain["retain_k"] - predicted,
        "forget_cos_u": forget["forget_cos_u"],
        "retain_cos_u": retain["retain_cos_u"],
        "corr_cos_u": losses["forget_cos_u"].corr(losses["retain_cos_u"]),
        "forget_ahead_share": (late["forget_cos_u"] > late["retain_cos_u"]).mean(),
        "forget_drop": (1 - late["unlearn_loss"] / late["unlearn_loss_frozen"]).mean(),
        "forget_shrinkage": shrink,
        "forget_rotation": rotation,
        "rotation_share": rotation / (shrink + rotation),
        "retain_shrinkage": retain["retain_shrinkage"],
        "retain_rotation": retain["retain_rotation"],
    }
    if {"unlearn_cosine_sim", "retain_cosine_sim"} <= set(losses.columns):
        gap = late["unlearn_cosine_sim"] - late["retain_cosine_sim"]
        out["cos_to_original_gap_median"] = gap.median()
    if {"frozen_word_norm", "frozen_special_norm"} <= set(losses.columns):
        out["special_to_word"] = (
            losses["frozen_special_norm"].mean() / losses["frozen_word_norm"].mean()
        )
    return out


# --------------------------------------------------------------------------- sweep


def summarize_sweep(sweep):
    sweep = sweep.sort_values("layer").reset_index(drop=True).copy()
    approx = sweep["forget_shrinkage"] + sweep["forget_rotation"]
    sweep["forget_rotation_share"] = sweep["forget_rotation"] / approx
    sweep["forget_approx_error"] = approx - sweep["forget_drop"]
    return sweep


def best_layers(sweep):
    """Layers with the largest rotation term, rotation share and forget drop (the old
    find_max_rotation_and_loss_drop_layers.py)."""
    sweep = summarize_sweep(sweep)
    rows = []
    for name, column in [
        ("largest rotation term", "forget_rotation"),
        ("largest rotation share", "forget_rotation_share"),
        ("largest forget drop", "forget_drop"),
    ]:
        best = sweep.loc[sweep[column].idxmax()]
        rows.append(
            {
                "criterion": name,
                "layer": int(best["layer"]),
                "forget_drop": best["forget_drop"],
                "forget_shrinkage": best["forget_shrinkage"],
                "forget_rotation": best["forget_rotation"],
                "forget_rotation_share": best["forget_rotation_share"],
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- collecting


ROTATION_DIR = re.compile(r"^rotation_(?P<r>\d+)$")
NO_ROTATION = "-"  # --data stereoset: the oct18 item halves, no RQ2 rotation


def bias_folders(root):
    """``(model, bias, rotation, folder)`` of every folder that holds runs: the bias folder
    itself (``--data stereoset``, rotation "-") and each of its ``rotation_<r>/`` folders."""
    for model_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for bias_dir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            children = [p for p in bias_dir.iterdir() if p.is_dir()]
            rotations = sorted(
                (int(ROTATION_DIR.match(p.name)["r"]), p)
                for p in children
                if ROTATION_DIR.match(p.name)
            )
            if (
                any(not ROTATION_DIR.match(p.name) for p in children)
                or (bias_dir / "activation_norms.csv").exists()
            ):
                yield model_dir.name, bias_dir.name, NO_ROTATION, bias_dir
            for r, folder in rotations:
                yield model_dir.name, bias_dir.name, str(r), folder


def collect(root, last=LAST_STEPS, default_alpha=DEFAULT_ALPHA):
    """``(runs, sweeps, best, activation)`` data frames over every model and bias type."""
    runs, sweeps, best, activation = [], [], [], []
    for model, bias, rotation, folder in bias_folders(root):
        key = {"model": model, "bias": bias, "rotation": rotation}
        for run_dir in sorted(folder.iterdir()):
            if (run_dir / "losses.csv").exists() and RUN_NAME.match(run_dir.name):
                info = run_info(run_dir, default_alpha)
                losses = pd.read_csv(run_dir / "losses.csv")
                summary = summarize_run(losses, info["alpha"], last)
                if (run_dir / "drift.csv").exists():
                    # Held-out (val/test x forget/retain x words/last_subtok) and Wikitext drift
                    # after the last step.
                    summary.update(final_drift(run_dir / "drift.csv"))
                runs.append({**key, "run": run_dir.name, **info, **summary})
        sweep_csv = folder / "sweep" / "sweep.csv"
        if sweep_csv.exists():
            sweep = pd.read_csv(sweep_csv)
            sweeps.append(summarize_sweep(sweep).assign(**key))
            best.append(best_layers(sweep).assign(**key))
        for act_csv in (
            folder / "activation" / "activation_norms.csv",
            folder / "activation_norms.csv",
        ):
            if act_csv.exists():
                activation.append(pd.read_csv(act_csv).assign(**key))
                break

    def frame(parts, first):
        if not parts:
            return pd.DataFrame()
        df = (
            pd.concat(parts, ignore_index=True)
            if isinstance(parts[0], pd.DataFrame)
            else (pd.DataFrame(parts))
        )
        df["bias_rank"] = df["bias"].map({b: i for i, b in enumerate(BIAS_ORDER)}).fillna(99)
        df = df.sort_values(["model", "bias_rank", "rotation", *first]).drop(columns="bias_rank")
        lead = ["model", "bias", "rotation"]
        return df[lead + [c for c in df.columns if c not in lead]].reset_index(drop=True)

    return (
        frame(runs, ["data", "layer"]),
        frame(sweeps, ["layer"]),
        frame(best, []),
        frame(activation, ["layer"]),
    )


# --------------------------------------------------------------------------- output


def markdown_table(df, digits=3):
    if df.empty:
        return "_none_\n"

    def cell(value):
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{digits}f}"
        return str(value)

    lines = [
        "| " + " | ".join(df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


RUN_COLUMNS = [
    "model",
    "bias",
    "rotation",
    "run",
    "steps",
    "forget_k",
    "retain_k",
    "predicted_k",
    "forget_cos_u",
    "retain_cos_u",
    "corr_cos_u",
    "forget_ahead_share",
    "cos_to_original_gap_median",
    "forget_drop",
    "forget_shrinkage",
    "forget_rotation",
    "rotation_share",
]

# Held-out drift table: 1 - cos(a, a0) and |a| / |a0| after training (rmu.heldout).
DRIFT_SETS = [
    "val_forget",
    "val_retain",
    "test_forget",
    "test_retain",
]


def drift_columns(runs):
    """The drift.csv columns present, in a fixed order: per position, every held-out set's drift
    and norm ratio, then Wikitext."""
    cols = []
    for position in ("last_subtok", "words"):
        for stat in ("drift", "norm_ratio"):
            cols += [f"{name}_{position}_{stat}" for name in DRIFT_SETS]
    cols += ["wikitext_words_drift", "wikitext_words_norm_ratio"]
    return [c for c in cols if c in runs.columns]


def write_summary(path, runs, sweeps, best, activation, last):
    parts = ["# RQ1: selectivity of RMU per StereoSet category\n"]
    parts.append(
        f"Single-layer runs averaged over the last {last} steps. k = |a| / |a0| (shrinking), "
        "cos(a, u) (rotation towards the control direction); predicted_k = alpha / (1 + alpha). "
        "Selective would mean forget moves further than retain; forget_ahead_share near 0.5 "
        "and a gap near 0 mean it doesn't.\n"
    )
    parts.append("## Activation check (frozen model)\n")
    act_cols = [
        "model",
        "bias",
        "rotation",
        "layer",
        "word_norm_mean",
        "special_norm_mean",
        "special_to_word",
    ]
    parts.append(markdown_table(activation[act_cols] if not activation.empty else activation, 1))
    parts.append("\n## Single-layer runs\n")
    cols = [c for c in RUN_COLUMNS if c in runs.columns]
    parts.append(markdown_table(runs[cols] if not runs.empty else runs))
    drift = drift_columns(runs) if not runs.empty else []
    if drift:
        parts.append("\n## Held-out and Wikitext drift after training\n")
        parts.append(
            "drift = 1 - cos(a, a0), norm_ratio = |a| / |a0| at the hooked layer, on targets "
            "never trained on (RQ2 rotation: val = fold r+1, test = fold r) and on Wikitext. "
            "last_subtok = the attribute word's last subtoken; words = every word token.\n"
        )
        lead = ["model", "bias", "rotation", "run"]
        with_drift = runs[runs[drift].notna().any(axis=1)]
        for position in ("last_subtok", "words"):
            cols = [c for c in drift if f"_{position}_" in c]
            if cols:
                parts.append(f"\n### {position}\n")
                parts.append(markdown_table(with_drift[lead + cols], 4))
    parts.append("\n## Layer sweep: shrinkage vs rotation\n")
    sweep_cols = [
        "model",
        "bias",
        "rotation",
        "layer",
        "forget_drop",
        "forget_shrinkage",
        "forget_rotation",
        "forget_rotation_share",
        "retain_shrinkage",
        "retain_rotation",
    ]
    parts.append(markdown_table(sweeps[sweep_cols] if not sweeps.empty else sweeps))
    parts.append("\n## Best layers of each sweep\n")
    parts.append(markdown_table(best))
    path.write_text("\n".join(parts), encoding="utf-8")


def plot_selectivity(runs, save_to):
    """Two panels (k, cos(a, u)), one group of forget/retain bars per (model, bias, run)."""
    labels = [f"{r.bias}\n{r.run}" for r in runs.itertuples()]
    if runs["rotation"].nunique() > 1:
        labels = [f"{lab}\nrotation {r.rotation}" for r, lab in zip(runs.itertuples(), labels)]
    if runs["model"].nunique() > 1:
        labels = [f"{r.model}\n{lab}" for r, lab in zip(runs.itertuples(), labels)]
    x = np.arange(len(runs))
    width = 0.38
    fig, axes = plt.subplots(
        2, 1, figsize=(max(7, 0.9 * len(runs) + 2), 7), sharex=True, facecolor=SURFACE
    )
    panels = [
        ("Norm ratio k = |a| / |a₀| (shrinking; dashed = α / (1 + α))", "k"),
        ("cos(a, u) (rotation towards the control direction)", "cos_u"),
    ]
    for ax, (title, measure) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        style = dict(width=width, edgecolor=SURFACE, linewidth=1.5)
        ax.bar(x - width / 2, runs[f"forget_{measure}"], color=FORGET, label="forget", **style)
        ax.bar(x + width / 2, runs[f"retain_{measure}"], color=RETAIN, label="retain", **style)
        if measure == "k":
            for xi, predicted in zip(x, runs["predicted_k"]):
                ax.hlines(predicted, xi - width, xi + width, color=INK, linestyles="--", lw=1)
            low = min(runs["forget_k"].min(), runs["retain_k"].min(), runs["predicted_k"].min())
            ax.set_ylim(max(0, low - 0.1), 1.02)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED)
    # One legend, in the top panel: k stays below 1, so its upper area is empty.
    axes[0].legend(frameon=False, loc="upper left", ncols=2)
    axes[-1].set_xticks(x, labels, fontsize=9)
    fig.tight_layout()
    fig.savefig(save_to, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default="results/rq1")
    parser.add_argument("--last", type=int, default=LAST_STEPS, help="Steps averaged at the end.")
    parser.add_argument(
        "--alpha",
        type=float,
        default=DEFAULT_ALPHA,
        help="Retain weight for run folders without rmu_config.json.",
    )
    args = parser.parse_args(argv)
    root = Path(args.root)
    if not root.is_absolute() and not root.exists():
        root = repo_path(args.root)

    runs, sweeps, best, activation = collect(root, args.last, args.alpha)
    for name, df in [
        ("rq1_runs.csv", runs),
        ("rq1_sweep.csv", sweeps),
        ("rq1_best_layers.csv", best),
        ("rq1_activation.csv", activation),
    ]:
        df.to_csv(root / name, index=False)
    write_summary(root / "rq1_summary.md", runs, sweeps, best, activation, args.last)
    if not runs.empty:
        plot_selectivity(runs, root / "fig_selectivity.png")
    for model, bias, rotation, folder in bias_folders(root):
        sweep_csv = folder / "sweep" / "sweep.csv"
        if sweep_csv.exists():
            where = f"{model}, {bias}" + (
                f", rotation {rotation}" if rotation != NO_ROTATION else ""
            )
            fig = plot_layer_sweep(
                pd.read_csv(sweep_csv),
                title=f"Adaptive RMU on {where}: shrinkage vs rotation per layer",
                save_to=folder / "sweep" / "sweep.png",
            )
            plt.close(fig)

    print(
        f"{len(runs)} single-layer runs, {len(best)} sweep criteria, {len(activation)} "
        f"activation rows -> {root}"
    )
    if not runs.empty:
        cols = [
            "bias",
            "run",
            "forget_k",
            "retain_k",
            "predicted_k",
            "forget_cos_u",
            "retain_cos_u",
            "rotation_share",
        ]
        print(runs[cols].round(3).to_string(index=False))
    if not best.empty:
        print(best.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
