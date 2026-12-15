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
D1 = "#111111"; RND = "#A8A8A8"
d = pd.read_csv(sys.argv[1])
models = [("gemma3-12b-it", "Gemma-3-12B"), ("llama31-8b-instruct", "Llama-3.1-8B"), ("qwen3-8b", "Qwen3-8B")]
biases = ["gender", "profession", "race"]
x0 = d[(d.kind == "proj") & (d.onesided == False)]
fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.15), sharey=True, dpi=300)
for i, (m, mname) in enumerate(models):
    for j, b in enumerate(biases):
        ax = axes[i, j]
        x = x0[(x0.model == m) & (x0.bias == b)]
        r = x[x.arm == "random"]; q = x[x.arm == "d1"].sort_values("c")
        ax.axhline(0, color="#9E9E9E", lw=0.6)
        ax.scatter(r.forget_drift, r.dss, s=9, color=RND, lw=0, zorder=2)
        for _, row in q.iterrows():
            filled = row.c >= 20
            ax.errorbar(row.forget_drift, row.dss, yerr=[[row.dss - row.dss_low], [row.dss_high - row.dss]],
                        fmt="o", ms=4.5, color=D1, mfc=D1 if filled else "white", mew=1.1, elinewidth=1.0, zorder=3)
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlim(-0.0005, 1.0); ax.set_xticks([0, 0.01, 0.1, 1]); ax.set_xticklabels(["0", ".01", ".1", "1"])
        ax.set_ylim(-20, 4)
        ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
        if i == 0: ax.set_title(b, fontsize=10, fontweight="semibold", color="#282828")
        if j == 0: ax.set_ylabel(f"{mname}\nΔSS, pp", fontsize=8.5)
        if i == 2: ax.set_xlabel("edit size (drift on stereotypes)", fontsize=8.5)
h = [Line2D([], [], marker="o", ls="", color=D1, ms=5, label="flip $d_1$ (c = 20)"),
     Line2D([], [], marker="o", ls="", color=D1, mfc="white", ms=5, mew=1.1, label="remove $d_1$ (c = 1)"),
     Line2D([], [], marker="o", ls="", color=RND, ms=5, label="random direction, any size"),
     Line2D([], [], ls="", label="lower ΔSS = less stereotyped")]
fig.legend(handles=h, ncol=4, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.6)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=0.5)
fig.savefig("rq3_grid.png", dpi=300)
print(x0.forget_drift.describe())
