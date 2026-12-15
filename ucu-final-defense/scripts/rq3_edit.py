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
D1 = "#111111"; RND = "#A8A8A8"; TEAL = "#1B7C7C"; INK = "#282828"
d = pd.read_csv(sys.argv[1])
M = "llama31-8b-instruct"
x = d[(d.model == M) & (d.kind == "proj") & (d.onesided == False)]
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.05), sharey=True, dpi=300)
for ax, bias in zip(axes, ["gender", "profession", "race"]):
    r = x[(x.bias == bias) & (x.arm == "random")]
    q = x[(x.bias == bias) & (x.arm == "d1")].sort_values("c")
    ax.axhline(0, color="#9E9E9E", lw=0.6)
    ax.scatter(r.forget_drift, r.dss, s=11, color=RND, lw=0, zorder=2)
    for _, row in q.iterrows():
        filled = row.c >= 20
        ax.errorbar(row.forget_drift, row.dss, yerr=[[row.dss - row.dss_low], [row.dss_high - row.dss]],
                    fmt="o", ms=5, color=D1, mfc=D1 if filled else "white", mew=1.2, elinewidth=1.1,
                    capsize=0, zorder=3)
    ax.set_title(bias, fontsize=10, color=INK, fontweight="semibold", loc="left")
    ax.set_xlim(-0.01, 0.65); ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("ΔSS, pp ↓")
axes[0].set_ylim(-16.5, 2.5)
axes[1].set_xlabel("edit size: drift on stereotype tokens (Llama-3.1-8B)", fontsize=8.5, color="#444444", labelpad=2)
h = [Line2D([], [], marker="o", ls="", color=D1, ms=5, label="flip along $d_1$ (c = 20)"),
     Line2D([], [], marker="o", ls="", color=D1, mfc="white", ms=5, mew=1.2, label="remove $d_1$ (c = 1)"),
     Line2D([], [], marker="o", ls="", color=RND, ms=5, label="random direction, any size")]
fig.legend(handles=h, ncol=3, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.3, columnspacing=1.6)
fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.6)
fig.savefig("rq3_edit_llama.pdf"); fig.savefig("rq3_edit_llama.png", dpi=300)
