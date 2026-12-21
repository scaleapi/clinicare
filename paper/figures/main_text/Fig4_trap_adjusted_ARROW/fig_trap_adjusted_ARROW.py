"""
HEB Fig: Defect-free (trap-adjusted) vs raw accuracy (dumbbell + arrow).
Nature Communications-compliant restyle (Arial 5-7 pt, 180 mm double column, RGB).
Error bars are +/-1 binomial SE at n = 750. Data: Table 1 (tab:main750).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from nature_style import apply_nature_style, PALETTE, INK, INK_SUB, FS, HARNESS, DOUBLE_COL_IN

apply_nature_style()
OUT = Path(__file__).resolve().parent / "figures"

# (harness, model, raw_acc, defect_free) -- top-to-bottom = defect-free-sorted order
DATA = [
    ("Codex",       "GPT-5.5",           76.0, 71.3),
    ("Claude Code", "Opus 5",            75.7, 69.9),
    ("Codex",       "GPT-5.6-Sol",       73.3, 67.9),
    ("Codex",       "GPT-5.4",           71.3, 66.0),
    ("Claude Code", "Sonnet 5",          74.4, 65.9),
    ("opencode",    "GLM-5.2",           73.2, 64.5),
    ("Codex",       "GPT-5.6-Luna",      68.1, 62.3),
    ("Gemini CLI",  "Gemini-3.5-Flash",  72.7, 60.5),
    ("Gemini CLI",  "Gemini-3.6-Flash",  74.4, 60.0),
    ("Gemini CLI",  "Gemini-3.1-Pro",    74.8, 58.8),
    ("opencode",    "DeepSeek-V4-Pro",   68.4, 58.4),
    ("opencode",    "DeepSeek-V4-Flash", 70.7, 58.1),
    ("Codex",       "GPT-5.4-mini",      67.7, 57.6),
    ("opencode",    "MiniMax-M3",        65.9, 54.3),
    ("opencode",    "Qwen-3.7-Plus",     66.1, 54.1),
    ("opencode",    "Kimi-K2.7-Code",    65.5, 53.2),
]
# Raw accuracy is over all 750 cases. The scorer takes defect-free accuracy over runs that produced
# a report (score_clinicare.py); every run of the sixteen systems did, so that is 750 as well, as
# the caption states. A system with missing reports would need its own count for the second bar.
N_CASES = 750

def binom_se(p_pct, nn=N_CASES):
    p = p_pct / 100.0
    return 100.0 * (p * (1 - p) / nn) ** 0.5

FAM_ORDER = ["Claude Code", "Codex", "Gemini CLI", "opencode"]
FAM_COLOR = HARNESS

rows = DATA
n = len(rows)
ys = list(range(n - 1, -1, -1))

fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 4.9))   # 180 mm x 124 mm
fig.subplots_adjust(left=0.165, right=0.99, top=0.99, bottom=0.085)

for y, (h, m, raw, defect) in zip(ys, rows):
    col = FAM_COLOR[h]
    se_r, se_d = binom_se(raw), binom_se(defect)
    ax.errorbar([raw, defect], [y, y], xerr=[[se_r, se_d], [se_r, se_d]],
                fmt="none", ecolor=PALETTE["gray_soft"], elinewidth=1.0,
                capsize=2.0, capthick=1.0, zorder=1)
    ax.add_patch(FancyArrowPatch(
        (raw, y), (defect, y), arrowstyle="-|>", mutation_scale=8,
        lw=2.0, color=col, shrinkA=3.6, shrinkB=3.6, capstyle="round", zorder=2))
    ax.scatter([raw], [y], s=34, facecolor="white", edgecolor=col, lw=1.3, zorder=3)
    ax.scatter([defect], [y], s=34, facecolor=col, edgecolor="white", lw=0.6, zorder=4)
    ax.text(defect - se_d - 0.45, y, f"{defect:.1f}", ha="right", va="center",
            fontsize=FS["value"], color=INK)

ax.set_yticks(ys)
ax.set_yticklabels([m for _, m, _, _ in rows], fontsize=FS["label"], color=INK)
ax.set_ylim(-0.7, n - 0.3)
ax.set_xlim(48.0, 78.5)
ax.set_xticks([50, 55, 60, 65, 70, 75])
ax.set_xlabel("Accuracy (%)", fontsize=FS["axis"], color=INK)
ax.tick_params(axis="both", length=0)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#000000")
ax.spines["bottom"].set_linewidth(1.0)
ax.xaxis.grid(True, color=PALETTE["gray_whisper"], lw=0.5, zorder=0)
ax.set_axisbelow(True)

fam_handles = [Line2D([0], [0], color=FAM_COLOR[f], lw=2.0, marker="o", markersize=5,
                      markerfacecolor=FAM_COLOR[f], markeredgecolor="white", label=f)
               for f in FAM_ORDER]
mark_handles = [
    Line2D([0], [0], marker="o", lw=0, markersize=6, markerfacecolor="white",
           markeredgecolor=INK_SUB, markeredgewidth=1.3, label="Raw accuracy"),
    Line2D([0], [0], marker="o", lw=0, markersize=6, markerfacecolor=INK_SUB,
           markeredgecolor="white", label="Defect-free"),
]
ax.legend(handles=fam_handles + mark_handles, loc="lower right", fontsize=FS["legend"],
          labelcolor=INK, handletextpad=0.5, borderaxespad=0.6, labelspacing=0.35)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig_trap_adjusted_ARROW_nature.pdf")
fig.savefig(OUT / "fig_trap_adjusted_ARROW_nature.png", dpi=600)
print("wrote", OUT / "fig_trap_adjusted_ARROW_nature.pdf")
