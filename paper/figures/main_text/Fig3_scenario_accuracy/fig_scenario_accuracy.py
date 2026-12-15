"""
CliniCARE-Bench Fig: Per-scenario verdict accuracy across all 16 systems.
Nature Communications-compliant restyle (Arial 5-7 pt, 180 mm double column, RGB).
Strip plot: one dot per system per scenario (colour = harness) + cross-arm mean line.
Data: supplementary_information.tex, tab:scenario-table (30 cases/scenario, n=750).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from pathlib import Path
from nature_style import apply_nature_style, PALETTE, INK, FS, HARNESS, DOUBLE_COL_IN

apply_nature_style()
FIGS = Path(__file__).resolve().parent / "figures"; FIGS.mkdir(exist_ok=True)

# 16 systems, table column order:
# O5 S5 | Sol Luna 5.5 5.4 5.4m | G3.6 G3.5 G3.1 | D4P D4F GLM Qwn MM3 K2.7
FAM = ["Claude Code"] * 2 + ["Codex"] * 5 + ["Gemini CLI"] * 3 + ["opencode"] * 6

# (scenario, [16 accuracies]) -- exact from tab:scenario-table, sorted by mean
SCEN = [
    ("eol-goal-concordance",     [93,93,100,97,93,97,93,90,90,100,77,93,90,83,87,90]),
    ("overdose-disposition",     [87,97,87,83,90,90,97,97,97,90,93,97,90,80,80,97]),
    ("renal-trajectory",         [87,93,90,90,93,90,97,83,93,90,90,87,83,87,90,83]),
    ("transfusion-audit",        [87,90,87,83,90,90,87,90,90,90,87,90,90,83,90,83]),
    ("discharge-audit",          [93,77,80,83,90,90,63,80,83,90,77,73,80,80,80,83]),
    ("advanced-imaging",         [83,87,87,90,83,77,67,87,87,77,80,73,87,77,73,77]),
    ("hfref-gdmt",               [80,87,83,63,83,73,70,83,83,77,80,73,80,73,70,70]),
    ("post-ct-aki",              [83,83,90,93,90,73,80,73,77,73,60,77,67,60,80,67]),
    ("sepsis-bundle",            [83,80,83,80,83,77,77,83,80,87,67,73,83,67,53,60]),
    ("goals-of-care",            [93,90,90,60,87,83,57,67,70,97,87,77,83,63,57,53]),
    ("frequent-admitter",        [77,70,83,77,77,63,63,87,77,83,67,73,83,77,63,67]),
    ("readmission-30d",          [70,70,73,80,80,77,67,77,70,83,73,63,73,70,70,60]),
    ("icu-delirium",             [67,83,60,63,63,67,67,77,73,63,60,60,77,67,63,80]),
    ("sepsis-source-abx",        [80,60,63,43,70,67,73,80,67,73,57,77,77,57,67,47]),
    ("med-reconciliation",       [87,70,73,57,60,60,53,60,70,83,73,53,83,57,57,60]),
    ("postop-complications",     [53,60,57,63,70,67,67,70,67,67,70,77,63,63,67,67]),
    ("pe-workup",                [77,63,70,63,67,63,50,63,63,67,63,67,57,67,57,57]),
    ("dka-resolution",           [83,57,87,60,90,77,23,73,67,60,53,47,70,43,53,63]),
    ("hyperkalemia-management",  [60,57,63,60,70,70,67,47,53,53,67,60,80,63,63,67]),
    ("ams-workup",               [60,80,63,50,67,67,50,70,60,57,60,50,67,63,53,73]),
    ("empiric-abx",              [70,73,63,57,70,63,63,63,63,67,63,60,67,50,40,43]),
    ("he-precipitant",           [57,53,60,57,60,57,67,67,63,63,60,67,63,57,53,73]),
    ("stroke-time-targets",      [67,57,53,50,63,57,53,70,73,53,63,67,57,53,67,60]),
    ("anticoag-reversal",        [67,70,60,40,60,57,47,67,70,57,53,80,50,57,63,40]),
    ("pneumonia-curb65",         [47,47,23,27,53,27,63,20,10,17,37,53,40,37,50,43]),
]
names = [s[0] for s in SCEN]
means = [float(np.mean(s[1])) for s in SCEN]
nscen = len(SCEN)

fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 4.6))
fig.subplots_adjust(left=0.075, right=0.995, top=0.985, bottom=0.30)

# dots: one per system per scenario, deterministic jitter by column index
for i, (_, vals) in enumerate(SCEN):
    for j, v in enumerate(vals):
        ax.scatter(i + (j - 7.5) * 0.030, v, s=9, facecolor=HARNESS[FAM[j]],
                   edgecolor="none", alpha=0.75, zorder=2)

# cross-arm mean line (difficulty gradient)
ax.plot(range(nscen), means, color=INK, lw=1.4, zorder=4)
ax.scatter(range(nscen), means, s=14, facecolor=INK, edgecolor="white", lw=0.5, zorder=5)

ax.set_xlim(-0.7, nscen - 0.3)
ax.set_ylim(0, 104)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_ylabel("Verdict accuracy (%)", fontsize=FS["axis"], color=INK)
ax.set_xticks(range(nscen))
ax.set_xticklabels(names, rotation=40, ha="right", fontsize=6.0, color=INK)
ax.tick_params(axis="x", length=0, pad=1.5)
ax.tick_params(axis="y", length=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#000000"); ax.spines["left"].set_linewidth(1.0)
ax.spines["bottom"].set_color("#000000"); ax.spines["bottom"].set_linewidth(1.0)
ax.yaxis.grid(True, color=PALETTE["gray_whisper"], lw=0.5, zorder=0)
ax.set_axisbelow(True)

handles = [Line2D([0], [0], marker="o", lw=0, markersize=5, markeredgecolor="none",
                  markerfacecolor=HARNESS[f], label=f, alpha=0.85)
           for f in ("Claude Code", "Codex", "Gemini CLI", "opencode")]
handles.append(Line2D([0], [0], color=INK, lw=1.4, marker="o", markersize=3.5,
                      label="Cross-arm mean"))
ax.legend(handles=handles, loc="upper right", fontsize=FS["legend"], labelcolor=INK,
          handletextpad=0.5, borderaxespad=0.6, labelspacing=0.4, ncol=1)

fig.savefig(FIGS / "fig_scenario_accuracy_nature.pdf")
fig.savefig(FIGS / "fig_scenario_accuracy_nature.png", dpi=600)
print("wrote", FIGS / "fig_scenario_accuracy_nature.pdf")
