import sys, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts():
    if "FiraSans" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#888888", "xtick.color": "#444444", "ytick.color": "#222222"})
WIN = "#7f1716"; LOSE = "#111111"; RND = "#BDBDBD"
d = pd.read_csv(sys.argv[1])
d = d[(d.c == 20) & (d.onesided == False)]
models = [("gemma3-12b-it", "Gemma-3"), ("lapa-12b-instruct", "Lapa"),
          ("llama31-8b-instruct", "Llama-3.1"), ("qwen3-8b", "Qwen3")]
biases = ["gender", "profession", "race"]

fig, ax = plt.subplots(figsize=(6.2, 6.4), dpi=300)
y = 0; yt, yl, groups = [], [], []
for m, mname in models:
    top = y
    for b in biases:
        r = d[(d.model == m) & (d.bias == b)].iloc[0]
        lo, hi = sorted([r.lo_dss, r.hi_dss])
        win = bool(r.beats_random)
        col = WIN if win else LOSE
        ax.plot([lo, hi], [y, y], color=RND, lw=9, solid_capstyle="round", zorder=1)
        ax.plot([r.dss_low, r.dss_high], [y, y], color=col, lw=1.4, zorder=2)
        ax.plot(r.dss, y, "o", ms=8, color=col, zorder=3)
        yt.append(y); yl.append(b)
        y += 1
    groups.append(((top + y - 1) / 2, mname, top, y - 1))
    y += 0.8

ax.axvline(0, color="#9E9E9E", lw=0.8, zorder=0)
ax.set_yticks(yt); ax.set_yticklabels(yl)
ax.tick_params(axis="y", length=0)
ax.invert_yaxis()
ax.set_xlim(-14, 3.5); ax.set_xticks([-12,-8,-4,0]); ax.set_xticklabels(["−12","−8","−4","0"])
ax.set_xlabel("change in stereotype score, pp", fontsize=11)
ax.grid(axis="x", color="#EBEBEB", lw=0.6); ax.set_axisbelow(True)
for yc, name, t, b in groups:
    ax.text(-0.27, yc, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=12, fontweight="semibold", color="#222222")
    ax.plot([-0.25, -0.25], [t - 0.3, b + 0.3], transform=ax.get_yaxis_transform(),
            color="#BBBBBB", lw=1, clip_on=False)
ax.annotate("", xy=(-13.6, -1.1), xytext=(-8.6, -1.1),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1), annotation_clip=False)
ax.text(-8.4, -1.1, "less stereotyped", va="center", ha="left", fontsize=10, color="#555555")

from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="-", lw=1.4, color=WIN, ms=8, label="flip $d_1$: beats random"),
     Line2D([], [], marker="o", ls="-", lw=1.4, color=LOSE, ms=8, label="flip $d_1$: no better"),
     Line2D([], [], lw=9, color=RND, solid_capstyle="round", label="random direction, same edit size")]
fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=10,
           bbox_to_anchor=(0.55, 0.0), columnspacing=1.4, handlelength=2.2)
fig.tight_layout(rect=(0.06, 0.1, 0.98, 0.97))
fig.savefig("rq3_dumbbell.png", dpi=300)
