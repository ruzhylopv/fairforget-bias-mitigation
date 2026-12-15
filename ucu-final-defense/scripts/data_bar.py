import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

for f in fm.findSystemFonts():
    if "FiraSans" in f: fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

UCU = "#7F0000"; WARM = "#A39382"; DARK = "#555555"; GREY = "#D9D9D6"
# pairs per split (Lapa, rotation 0) from docs/rq1.md; religion = StereoSet items, excluded
rows = [("race",        2350, 788, 790, 149),
        ("profession",  1919, 641, 641, 120),
        ("gender",       614, 205, 206,  40)]
religion = (326, 12)

fig, ax = plt.subplots(figsize=(4.4, 1.42), dpi=300)
y = range(len(rows) + 1)
for i, (name, tr, va, te, tg) in enumerate(rows):
    ax.barh(i, tr, color=UCU, height=0.62, label="train" if i == 0 else None)
    ax.barh(i, va, left=tr, color=WARM, height=0.62, label="val" if i == 0 else None)
    ax.barh(i, te, left=tr + va, color=DARK, height=0.62, label="test" if i == 0 else None)
    ax.text(tr + va + te + 60, i, f"{tr+va+te:,} pairs · {tg} targets", va="center", fontsize=7.5)
ax.barh(3, religion[0], color=GREY, height=0.62, hatch="////", edgecolor="#999999", linewidth=0)
ax.text(religion[0] + 60, 3, f"{religion[0]} items · {religion[1]} targets (excluded)",
        va="center", fontsize=7.5, color="#777777")
ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows] + ["religion"])
ax.set_xlim(0, 5600); ax.set_xlabel("sentence pairs (stereotype + anti-stereotype)")
ax.tick_params(axis="y", length=0)
ax.legend(ncol=3, frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.0),
          handlelength=1.0, columnspacing=1.0)
fig.tight_layout(pad=0.3)
fig.savefig("data_bar.pdf"); fig.savefig("data_bar.png", dpi=300)
