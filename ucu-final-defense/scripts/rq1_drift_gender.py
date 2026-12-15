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
F = "#111111"; A = "#1B7C7C"; W = "#A8A8A8"
o = pd.read_csv(sys.argv[1]); x = o[o.bias == "gender"].sort_values("layer")
fig, ax = plt.subplots(figsize=(3.3, 2.0), dpi=300)
ax.plot(x.layer, x.wikitext, color=W, lw=1.4, label="WikiText")
ax.plot(x.layer, x.retain_last, color=A, lw=1.6, label="anti-stereotypes (retain)")
ax.plot(x.layer, x.forget_last, color=F, lw=1.6, label="stereotypes (forget)")
ax.set_xlim(0, 31); ax.set_xticks([0, 8, 16, 24, 31]); ax.set_ylim(0, 0.25)
ax.set_xlabel("hooked layer (Llama-3.1-8B, gender)", fontsize=8.5, color="#444444", labelpad=2)
ax.set_ylabel("drift (1 − cos)")
ax.grid(axis="y", color="#E6E6E6", lw=0.5); ax.set_axisbelow(True)
h, l = ax.get_legend_handles_labels()
ax.legend(h[::-1], l[::-1], frameon=False, fontsize=7.5, loc="upper right", handlelength=1.6)
fig.tight_layout(pad=0.3)
fig.savefig("rq1_drift_gender.pdf"); fig.savefig("rq1_drift_gender.png", dpi=300)
