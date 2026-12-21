"""
CliniCARE-Bench Fig: Evidence traceability separates by agent harness, not model.
Nature Communications-compliant style (Arial 5-7 pt, 180 mm double column, RGB).

a, Retrieved-evidence support (P_claim) for every system, one labelled row per
   model, grouped by harness (family-mean line; stem to axis). Within-family spread
   is small; family means separate cleanly.
b, P_claim vs four-way verdict accuracy, coloured by harness; dashed = least-squares
   fit. Spearman rho = -0.33 across the sixteen systems.

Data: Supplementary Table `tab:grounding-full750` (P_claim) and the primary
leaderboard, Table 1 (verdict accuracy, corrected reference labels).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from nature_style import (
    apply_nature_style, PALETTE, INK, INK_SUB, FS, HARNESS, DOUBLE_COL_IN,
)

apply_nature_style()
plt.rcParams["mathtext.fontset"] = "dejavusans"  # sans-serif math, embeds cleanly
OUT = Path(__file__).resolve().parent / "figures"

# (harness, model, P_claim, verdict accuracy %)
DATA = [
    ("Claude Code", "Opus 5",            0.884, 75.7),
    ("Claude Code", "Sonnet 5",          0.869, 74.4),
    ("Codex",       "GPT-5.6-Sol",       0.971, 73.3),
    ("Codex",       "GPT-5.6-Luna",      0.965, 68.1),
    ("Codex",       "GPT-5.5",           0.964, 76.0),
    ("Codex",       "GPT-5.4",           0.961, 71.3),
    ("Codex",       "GPT-5.4-mini",      0.964, 67.7),
    ("Gemini CLI",  "Gemini-3.6-Flash",  0.899, 74.4),
    ("Gemini CLI",  "Gemini-3.5-Flash",  0.893, 72.7),
    ("Gemini CLI",  "Gemini-3.1-Pro",    0.903, 74.8),
    ("opencode",    "DeepSeek-V4-Pro",   0.908, 68.4),
    ("opencode",    "DeepSeek-V4-Flash", 0.917, 70.7),
    ("opencode",    "GLM-5.2",           0.925, 73.2),
    ("opencode",    "Qwen-3.7-Plus",     0.930, 66.1),
    ("opencode",    "MiniMax-M3",        0.912, 65.9),
    ("opencode",    "Kimi-K2.7-Code",    0.940, 65.5),
]
FAM_ORDER = ["Claude Code", "Codex", "Gemini CLI", "opencode"]

fam = np.array([d[0] for d in DATA])
pcl = np.array([d[2] for d in DATA])
acc = np.array([d[3] for d in DATA])

YLIM = (0.855, 0.985)                     # shared P_claim range (a: x-axis, b: y-axis)
PLABEL = r"Retrieved-evidence support, $P_\mathrm{claim}$"

fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(DOUBLE_COL_IN, 3.5),
    gridspec_kw={"width_ratios": [1.12, 0.88]},
)
fig.subplots_adjust(left=0.175, right=0.985, top=0.90, bottom=0.105, wspace=0.42)


# ===== Panel a: one labelled row per model, grouped by harness ==============
# Build row positions top -> bottom; within each family sort by P_claim desc.
rows, ylabels, ycols = [], [], []
y = 0.0
group_span = {}
for gi, f in enumerate(FAM_ORDER):
    if gi > 0:
        y -= 0.9                                   # gap between families
    members = sorted(
        [(m, p) for (h, m, p, _) in DATA if h == f],
        key=lambda t: t[1], reverse=True,
    )
    y_top = y
    for mod, p in members:
        rows.append((y, mod, p, f))
        ylabels.append(mod)
        ycols.append(HARNESS[f])
        y -= 1.0
    group_span[f] = (y + 1.0, y_top)               # (y_bottom, y_top)

y_positions = [r[0] for r in rows]
XMIN, XMAX = YLIM

# family-mean line + value, drawn first (behind points)
for f in FAM_ORDER:
    m = fam == f
    mean = pcl[m].mean()
    yb, yt = group_span[f]
    axA.plot([mean, mean], [yb - 0.35, yt + 0.35], color=HARNESS[f], lw=1.3,
             zorder=2, solid_capstyle="round")
    axA.text(mean, yt + 0.85, f"{mean:.3f}", ha="center", va="bottom",
             fontsize=FS["value"], color=HARNESS[f], fontweight="bold")

# stems (axis -> point) then points
for (yv, mod, p, f) in rows:
    axA.plot([XMIN, p], [yv, yv], color=HARNESS[f], lw=0.9, alpha=0.35, zorder=1)
    axA.scatter([p], [yv], s=24, facecolor=HARNESS[f], edgecolor="white",
                linewidth=0.5, zorder=4)

axA.set_yticks(y_positions)
axA.set_yticklabels(ylabels, fontsize=FS["label"])
for tick, col in zip(axA.get_yticklabels(), ycols):
    tick.set_color(col)
axA.set_ylim(min(y_positions) - 0.7, max(y_positions) + 1.25)
axA.set_xlim(XMIN, XMAX)
axA.set_xticks([0.86, 0.90, 0.94, 0.98])
axA.set_xlabel(PLABEL, fontsize=FS["axis"], color=INK)
axA.tick_params(axis="both", length=0)
for s in ("top", "right", "left"):
    axA.spines[s].set_visible(False)
axA.spines["bottom"].set_color(INK)
axA.spines["bottom"].set_linewidth(1.0)
axA.xaxis.grid(True, color=PALETTE["gray_whisper"], lw=0.5, zorder=0)
axA.set_axisbelow(True)

# ===== Panel b: P_claim vs verdict accuracy, coloured by harness ============
for f in FAM_ORDER:
    m = fam == f
    axB.scatter(acc[m], pcl[m], s=24, facecolor=HARNESS[f], edgecolor="white",
                linewidth=0.5, zorder=3, label=f)
b1, b0 = np.polyfit(acc, pcl, 1)
xs = np.array([acc.min() - 0.7, acc.max() + 0.7])
axB.plot(xs, b0 + b1 * xs, color=PALETTE["gray_soft"], lw=1.0,
         linestyle=(0, (4, 2)), zorder=1)
axB.set_xlim(63.5, 78.0)
axB.set_xticks([64, 68, 72, 76])
axB.set_ylim(*YLIM)
axB.set_yticks([0.86, 0.90, 0.94, 0.98])
axB.set_xlabel("Verdict accuracy (%)", fontsize=FS["axis"], color=INK)
axB.set_ylabel(r"$P_\mathrm{claim}$", fontsize=FS["axis"], color=INK)
axB.text(0.97, 0.965, r"Spearman $\rho = -0.33$", transform=axB.transAxes,
         ha="right", va="top", fontsize=FS["annot"], color=INK_SUB)
axB.tick_params(axis="both", length=0)
for s in ("top", "right"):
    axB.spines[s].set_visible(False)
for s in ("left", "bottom"):
    axB.spines[s].set_color(INK)
    axB.spines[s].set_linewidth(1.0)
axB.grid(True, color=PALETTE["gray_whisper"], lw=0.5, zorder=0)
axB.set_axisbelow(True)

# harness legend lives only in panel b (panel a is self-labelling); tuck it into
# the empty lower-left corner of the scatter.
axB.legend(loc="lower left", fontsize=FS["legend"], frameon=False,
           handletextpad=0.4, labelspacing=0.3, borderaxespad=0.5)

# panel labels (figure coords, robust to the wide left label margin)
fig.text(0.012, 0.945, "a", fontsize=8.0, fontweight="bold", color=INK)
fig.text(0.545, 0.945, "b", fontsize=8.0, fontweight="bold", color=INK)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "fig_harness_precision_nature.pdf")
fig.savefig(OUT / "fig_harness_precision_nature.png", dpi=600)
print("wrote", OUT / "fig_harness_precision_nature.pdf")
