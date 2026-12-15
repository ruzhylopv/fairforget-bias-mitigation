import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
for f in fm.findSystemFonts():
    if "FiraSans" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444"})
F = "#111111"; A = "#1B7C7C"; W = "#A8A8A8"; INK = "#282828"
o = pd.read_csv(sys.argv[1])
fig, axes = plt.subplots(1, 3, figsize=(6.2, 1.75), sharey=True, dpi=300)
for ax, b in zip(axes, ["gender", "profession", "race"]):
    x = o[o.bias == b].sort_values("layer")
    ax.plot(x.layer, x.wikitext, color=W, lw=1.4)
    ax.plot(x.layer, x.retain_last, color=A, lw=1.6)
    ax.plot(x.layer, x.forget_last, color=F, lw=1.6)
    sel = x.sel_last.median()
    ax.set_title(f"{b}", fontsize=10, color=INK, fontweight="semibold", loc="left")
    ax.text(1.0, 1.035, f"forget / retain ≈ {sel:.1f}×", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.8, color="#444444")
    ax.set_xlim(0, 31); ax.set_xticks([0, 8, 16, 24, 31])
    ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("drift (1 − cos)")
axes[0].set_ylim(0, 0.36)
axes[1].set_xlabel("hooked layer (Llama-3.1-8B)", fontsize=8.5, color="#444444", labelpad=2)
h = [Line2D([], [], color=F, lw=1.6, label="stereotypes (forget)"),
     Line2D([], [], color=A, lw=1.6, label="anti-stereotypes (retain)"),
     Line2D([], [], color=W, lw=1.4, label="WikiText")]
fig.legend(handles=h, ncol=3, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.02),
           columnspacing=1.6)
fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
fig.savefig("rq1_drift_llama.pdf"); fig.savefig("rq1_drift_llama.png", dpi=300)
