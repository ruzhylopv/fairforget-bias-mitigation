import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "FiraSans" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444"})

UCU = "#111111"; PURPLE = "#1B7C7C"; TAN = "#D4952B"; NULL = "#C8C8C8"; INK = "#282828"
d = pd.read_csv(sys.argv[1])
M = "llama31-8b-instruct"; MET = "acc_pair"
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.15), sharey=True, dpi=300)
for ax, bias in zip(axes, ["gender", "profession", "race"]):
    x = d[(d.model == M) & (d.bias == bias) & (d.metric == MET)]
    pr = x[x.position == "last_subtok"].sort_values("layer")
    ell = x[x.position == "baseline_ell"].iloc[0]
    l0 = pr[pr.layer == 0].iloc[0]
    L = pr.layer.values; fixed = int(pr.fixed_layer.iloc[0])
    # null band
    ax.fill_between(L, pr.null_low, pr.null_high, color=NULL, alpha=0.55, lw=0)
    ax.axhline(0.5, color="#9E9E9E", lw=0.6)
    # baselines with CI bands
    ax.axhspan(ell.low, ell.high, color=PURPLE, alpha=0.13, lw=0)
    ax.axhline(ell.estimate, color=PURPLE, lw=1.2, ls=(0, (4, 2)))
    ax.axhspan(l0.low, l0.high, color=TAN, alpha=0.14, lw=0)
    ax.axhline(l0.estimate, color=TAN, lw=1.2, ls=(0, (4, 2)))
    # probe
    ax.fill_between(L, pr.low, pr.high, color=UCU, alpha=0.13, lw=0)
    ax.plot(L, pr.estimate, color=UCU, lw=1.6)
    ax.axvline(fixed, color=INK, lw=0.7, ls=":")
    ax.set_title(bias, fontsize=10, color=INK, fontweight="semibold", loc="left")
    ax.set_xlim(0, L.max()); ax.set_xticks([0, 8, 16, 24, 32])
    ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("pairwise accuracy ↑")
axes[0].set_ylim(0.42, 0.93); axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
axes[0].text(fixed + 0.6, 0.925, "fixed depth", fontsize=6.5, color="#555555", va="top")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
h = [Line2D([], [], color=UCU, lw=1.6, label="probe"),
     Line2D([], [], color=PURPLE, lw=1.2, ls=(0, (4, 2)), label="log-prob baseline"),
     Line2D([], [], color=TAN, lw=1.2, ls=(0, (4, 2)), label="layer-0 probe"),
     Patch(color=NULL, alpha=0.55, label="shuffled labels")]
fig.legend(handles=h, ncol=4, frameon=False, fontsize=8, loc="lower center",
           bbox_to_anchor=(0.5, -0.01), handlelength=2.0, columnspacing=1.4)
axes[1].set_xlabel("layer (Llama-3.1-8B)", fontsize=8.5, color="#444444", labelpad=2)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
fig.savefig("rq2_depth_llama.pdf"); fig.savefig("rq2_depth_llama.png", dpi=300)
# print values for the caption
for bias in ["gender", "profession", "race"]:
    x = d[(d.model == M) & (d.bias == bias) & (d.metric == MET)]
    pr = x[x.position == "last_subtok"]; f = int(pr.fixed_layer.iloc[0])
    r = pr[pr.layer == f].iloc[0]; e = x[x.position == "baseline_ell"].iloc[0]
    print(bias, f, round(r.estimate,3), "ell", round(e.estimate,3), "gap", round(r.gap,3), (round(r.gap_low,3), round(r.gap_high,3)),
          "gap_l0", round(r.gap_layer0,3), "p", r.p)
