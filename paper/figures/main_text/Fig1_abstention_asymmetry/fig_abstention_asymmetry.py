"""
CliniCARE-Bench Fig: Directional abstention error is asymmetric (dumbbell + arrow).
Nature Communications-compliant restyle (Arial 5-7 pt, 180 mm double column, RGB).
Overabstention (open, n=581 definitive) -> overcommitment (filled, n=169 deferral);
error bars are +/-1 binomial SE.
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

# (harness, model, overabstention%, overcommitment%) -- overcommitment-sorted
DATA = [
    ("opencode",    "MiniMax-M3",         9.5, 55.6),
    ("opencode",    "Kimi-K2.7-Code",    10.2, 55.6),
    ("opencode",    "DeepSeek-V4-Flash",  7.2, 54.4),
    ("Codex",       "GPT-5.4-mini",      10.7, 51.5),
    ("opencode",    "Qwen-3.7-Plus",     12.6, 45.6),
    ("opencode",    "GLM-5.2",            6.5, 44.4),
    ("Gemini CLI",  "Gemini-3.5-Flash",   6.0, 42.6),
    ("opencode",    "DeepSeek-V4-Pro",    8.6, 42.6),
    ("Codex",       "GPT-5.5",            6.5, 40.8),
    ("Codex",       "GPT-5.6-Luna",      15.1, 39.6),
    ("Codex",       "GPT-5.4",           10.2, 39.1),
    ("Gemini CLI",  "Gemini-3.6-Flash",   5.5, 37.9),
    ("Claude Code", "Opus 5",             9.3, 34.3),
    ("Codex",       "GPT-5.6-Sol",       10.7, 33.1),
    ("Claude Code", "Sonnet 5",           9.5, 32.5),
    ("Gemini CLI",  "Gemini-3.1-Pro",     9.0, 21.3),
]
N_OVERABST, N_OVERCOMM = 581, 169

def binom_se(p_pct, nn):
    p = p_pct / 100.0
    return 100.0 * (p * (1 - p) / nn) ** 0.5

FAM_ORDER = ["Claude Code", "Codex", "Gemini CLI", "opencode"]
FAM_COLOR = HARNESS

rows = DATA
n = len(rows)
ys = list(range(n - 1, -1, -1))

fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, 4.9))   # 180 mm x 124 mm
fig.subplots_adjust(left=0.165, right=0.99, top=0.99, bottom=0.085)

for y, (h, m, oa, oc) in zip(ys, rows):
    col = FAM_COLOR[h]
    se_a, se_c = binom_se(oa, N_OVERABST), binom_se(oc, N_OVERCOMM)
    ax.errorbar([oa, oc], [y, y], xerr=[[se_a, se_c], [se_a, se_c]],
                fmt="none", ecolor=PALETTE["gray_soft"], elinewidth=1.0,
                capsize=2.0, capthick=1.0, zorder=1)
    ax.add_patch(FancyArrowPatch(
        (oa, y), (oc, y), arrowstyle="-|>", mutation_scale=8,
        lw=2.0, color=col, shrinkA=3.6, shrinkB=3.6, capstyle="round", zorder=3))
    ax.scatter([oa], [y], s=34, facecolor="white", edgecolor=col, lw=1.3, zorder=4)
    ax.scatter([oc], [y], s=34, facecolor=col, edgecolor="white", lw=0.6, zorder=5)

ax.set_yticks(ys)
ax.set_yticklabels([m for _, m, _, _ in rows], fontsize=FS["label"], color=INK)
ax.set_ylim(-0.7, n - 0.3)
ax.set_xlim(0, 61)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xlabel("Directional abstention error (%)", fontsize=FS["axis"], color=INK)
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
           markeredgecolor=INK_SUB, markeredgewidth=1.3,
           label=f"Overabstention (n = {N_OVERABST})"),
    Line2D([0], [0], marker="o", lw=0, markersize=6, markerfacecolor=INK_SUB,
           markeredgecolor="white", label=f"Overcommitment (n = {N_OVERCOMM})"),
]
ax.legend(handles=fam_handles + mark_handles, loc="lower right", fontsize=FS["legend"],
          labelcolor=INK, handletextpad=0.5, borderaxespad=0.6, labelspacing=0.35)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig_abstention_asymmetry_nature.pdf")
fig.savefig(OUT / "fig_abstention_asymmetry_nature.png", dpi=600)
print("wrote", OUT / "fig_abstention_asymmetry_nature.pdf")
