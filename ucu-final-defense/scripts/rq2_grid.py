import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
for f in fm.findSystemFonts():
    if "FiraSans" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#444444"})
P = "#111111"; ELL = "#1B7C7C"; L0 = "#D4952B"; NULL = "#C8C8C8"
d = pd.read_csv(sys.argv[1])
models = [("gemma3-12b-it", "Gemma-3-12B"), ("llama31-8b-instruct", "Llama-3.1-8B"), ("qwen3-8b", "Qwen3-8B")]
biases = ["gender", "profession", "race"]
fig, axes = plt.subplots(3, 3, figsize=(7.0, 5.15), sharey=True, dpi=300)
for i, (m, mname) in enumerate(models):
    for j, b in enumerate(biases):
        ax = axes[i, j]
        x = d[(d.model == m) & (d.bias == b) & (d.metric == "acc_pair")]
        pr = x[x.position == "last_subtok"].sort_values("layer")
        ell = x[x.position == "baseline_ell"].iloc[0]; l0 = pr[pr.layer == 0].iloc[0]
        L = pr.layer.values; fixed = int(pr.fixed_layer.iloc[0])
        ax.fill_between(L, pr.null_low, pr.null_high, color=NULL, alpha=0.55, lw=0)
        ax.axhspan(ell.low, ell.high, color=ELL, alpha=0.13, lw=0); ax.axhline(ell.estimate, color=ELL, lw=1.2, ls=(0, (4, 2)))
        ax.axhspan(l0.low, l0.high, color=L0, alpha=0.14, lw=0); ax.axhline(l0.estimate, color=L0, lw=1.2, ls=(0, (4, 2)))
        ax.fill_between(L, pr.low, pr.high, color=P, alpha=0.13, lw=0); ax.plot(L, pr.estimate, color=P, lw=1.5)
        ax.axvline(fixed, color="#555555", lw=0.6, ls=":")
        ax.set_xlim(0, L.max()); ax.set_ylim(0.42, 0.95); ax.set_yticks([0.5, 0.7, 0.9])
        ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
        if i == 0: ax.set_title(b, fontsize=10, fontweight="semibold", color="#282828")
        if j == 0: ax.set_ylabel(f"{mname}\npairwise acc. ↑", fontsize=8.5)
        if i == 2: ax.set_xlabel("layer", fontsize=8.5)
h = [Line2D([], [], color=P, lw=1.5, label="probe on activations"),
     Line2D([], [], color=ELL, lw=1.2, ls=(0, (4, 2)), label="log-prob baseline"),
     Line2D([], [], color=L0, lw=1.2, ls=(0, (4, 2)), label="layer-0 probe"),
     Patch(color=NULL, alpha=0.55, label="shuffled labels")]
fig.legend(handles=h, ncol=4, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.6, w_pad=0.5)
fig.savefig("rq2_grid.png", dpi=300)
