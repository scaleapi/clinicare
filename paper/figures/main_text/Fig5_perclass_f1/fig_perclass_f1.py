"""
CliniCARE-Bench Fig: Per-class F1 heatmap on the 750-case cohort, all 16 systems.
Nature Communications-compliant restyle (Arial 5-7 pt, 180 mm double column, RGB).
Rows = systems (grouped by harness, colour strip on the left); columns = the four
verdict classes; the two Indeterminate classes are outlined. Sequential white->blue
encodes F1. Data: supplementary_information.tex, tab:main750-perclass.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from pathlib import Path
from nature_style import apply_nature_style, INK, FS, HARNESS, DOUBLE_COL_IN

apply_nature_style()
FIGS = Path(__file__).resolve().parent / "figures"; FIGS.mkdir(exist_ok=True)

MODELS = [
    ("Opus 5", "Claude Code"), ("Sonnet 5", "Claude Code"),
    ("GPT-5.6-Sol", "Codex"), ("GPT-5.6-Luna", "Codex"), ("GPT-5.5", "Codex"),
    ("GPT-5.4", "Codex"), ("GPT-5.4-mini", "Codex"),
    ("Gemini-3.6-Flash", "Gemini CLI"), ("Gemini-3.5-Flash", "Gemini CLI"),
    ("Gemini-3.1-Pro", "Gemini CLI"),
    ("DeepSeek-V4-Pro", "opencode"), ("DeepSeek-V4-Flash", "opencode"),
    ("GLM-5.2", "opencode"), ("Qwen-3.7-Plus", "opencode"),
    ("MiniMax-M3", "opencode"), ("Kimi-K2.7-Code", "opencode"),
]
COLS = ["Yes", "No", "Lack of\nData", "Medically\nAmbiguous"]
# F1 per class (Yes, No, lack, amb) -- exact from tab:main750-perclass
F = np.array([
    [0.805, 0.773, 0.650, 0.596],
    [0.799, 0.755, 0.664, 0.426],
    [0.792, 0.738, 0.648, 0.500],
    [0.748, 0.716, 0.545, 0.411],
    [0.830, 0.757, 0.623, 0.600],
    [0.777, 0.737, 0.575, 0.464],
    [0.769, 0.689, 0.506, 0.353],
    [0.807, 0.726, 0.677, 0.473],
    [0.789, 0.719, 0.653, 0.377],
    [0.777, 0.754, 0.716, 0.500],
    [0.748, 0.692, 0.569, 0.444],
    [0.799, 0.710, 0.511, 0.340],
    [0.800, 0.745, 0.600, 0.393],
    [0.742, 0.679, 0.492, 0.463],
    [0.744, 0.687, 0.445, 0.354],
    [0.753, 0.685, 0.413, 0.350],
])
names = [m[0] for m in MODELS]
fams = [m[1] for m in MODELS]
nrow, ncol = F.shape
INDET = [2, 3]  # the two Indeterminate classes -> outlined

CMAP = LinearSegmentedColormap.from_list(
    "f1blue", ["#FFFFFF", "#C3D5E8", "#6E9BC5", "#2E5E8C", "#0B3D66"])

fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.0))
ax = fig.add_axes([0.255, 0.135, 0.575, 0.82])     # heatmap
axb = fig.add_axes([0.10, 0.135, 0.016, 0.82])     # harness colour strip
cax = fig.add_axes([0.86, 0.30, 0.017, 0.49])      # colourbar

im = ax.imshow(F, aspect="auto", cmap=CMAP, vmin=0.0, vmax=1.0)

# cell annotations (adaptive text colour)
for i in range(nrow):
    for j in range(ncol):
        v = F[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=FS["value"],
                color="white" if v > 0.58 else INK)

ax.set_xticks(range(ncol)); ax.set_xticklabels(COLS, fontsize=FS["axis"], color=INK)
ax.set_yticks(range(nrow)); ax.set_yticklabels(names, fontsize=FS["label"], color=INK)
ax.xaxis.set_ticks_position("bottom")
ax.tick_params(axis="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
ax.grid(which="minor", color="white", lw=1.0)
ax.tick_params(which="minor", length=0)

# dashed outline around each Indeterminate column
for c in INDET:
    ax.add_patch(Rectangle((c - 0.5, -0.5), 1, nrow, fill=False, ls=(0, (4, 2)),
                           ec="#000000", lw=1.0, zorder=5, clip_on=False))

# harness colour strip + rotated group labels
axb.set_xlim(0, 1); axb.set_ylim(nrow - 0.5, -0.5)     # match imshow (row 0 on top)
axb.axis("off")
seen = {}
for i, f in enumerate(fams):
    seen.setdefault(f, []).append(i)
for f, idxs in seen.items():
    top, bot = min(idxs) - 0.5, max(idxs) + 0.5
    axb.add_patch(Rectangle((0, top), 1, bot - top, color=HARNESS[f], ec="none"))
    axb.text(-1.15, (top + bot) / 2, f, rotation=90, ha="center", va="center",
             fontsize=FS["annot"], color=INK)

cb = fig.colorbar(im, cax=cax)
cb.set_label("Per-class F1", fontsize=FS["axis"], color=INK)
cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
cb.ax.tick_params(labelsize=FS["tick"], length=0, colors=INK)
cb.outline.set_visible(False)

fig.savefig(FIGS / "fig_perclass_f1_nature.pdf")
fig.savefig(FIGS / "fig_perclass_f1_nature.png", dpi=600)
print("wrote", FIGS / "fig_perclass_f1_nature.pdf")
