"""
CliniCARE-Bench Fig: Accuracy clusters in a narrow band and does not track cost.
Corrected build: data from the primary leaderboard (tab:main750), warm
orange/blue/purple harness palette, "Cost per run" axis, and a rebuilt Gemini
annotation (the three Gemini arms sit at two separate cost points, so they are
labelled as the isolated 3.1-Pro plus the overlapping 3.5/3.6-Flash pair, each
leader ending on a real marker rather than on an error-bar).
Error bars = +/-1 binomial SE at each arm's n. Nature-legible, full text-width.
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from math import sqrt
from pathlib import Path
from scale_brand_style import apply_scale_style, PALETTE, INK, INK_SUB, FS

apply_scale_style()
OUT = Path(__file__).resolve().parent / "figures"; OUT.mkdir(exist_ok=True)

# (family, model, usd_per_run, accuracy, n) -- exact from tab:main750 (vendor arms, n=750)
DATA = [
    ("Claude Code", "Opus 5",           2.05, 75.7, 750),
    ("Claude Code", "Sonnet 5",         0.92, 74.4, 750),
    ("Codex",       "GPT-5.6-Sol",      1.12, 73.3, 750),
    ("Codex",       "GPT-5.6-Luna",     0.21, 68.1, 750),
    ("Codex",       "GPT-5.5",          1.51, 76.0, 750),
    ("Codex",       "GPT-5.4",          0.73, 71.3, 750),
    ("Codex",       "GPT-5.4-mini",     0.20, 67.7, 750),
    ("Gemini CLI",  "Gemini-3.6-Flash", 1.15, 74.4, 750),
    ("Gemini CLI",  "Gemini-3.5-Flash", 1.17, 72.7, 750),
    ("Gemini CLI",  "Gemini-3.1-Pro",   0.95, 74.8, 750),
]
# warm harness palette, matched to the working figure
FAM_COLOR = {"Claude Code": "#e27553", "Codex": "#598dd2", "Gemini CLI": "#a37cad"}

def se(p_pct, n):
    p = p_pct / 100.0
    return 100.0 * sqrt(p * (1 - p) / n)

TEXT_WIDTH_IN = 6.86
LBL = INK_SUB  # point labels are muted grey (#5C5C5C) in the reference figure
fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 4.2))
fig.subplots_adjust(left=0.088, right=0.985, top=0.98, bottom=0.145)

accs = [d[3] for d in DATA]
amin, amax = min(accs), max(accs)
ax.axhspan(amin, amax, color=PALETTE["gray_whisper"], zorder=0)  # accuracy-spread band

pos = {}
for fam, model, usd, acc, n in DATA:
    col = FAM_COLOR[fam]
    ax.errorbar(usd, acc, yerr=se(acc, n), fmt="none", ecolor=col,
                elinewidth=1.0, capsize=2.2, alpha=0.55, zorder=2)
    ax.scatter([usd], [acc], s=70, facecolor=col, edgecolor="white", lw=0.8, zorder=3)
    pos[model] = (usd, acc)

def lbl(model, dx, dy, ha="left", color=LBL):
    x, y = pos[model]
    ax.annotate(model, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=FS["label"], color=color)

lbl("Opus 5", 9, 6)
lbl("Sonnet 5", -10, -8, ha="right")
# Sol sits between the Sonnet / Gemini 3.1-Pro pair and the two Flash arms; its label goes in
# the clear space above, with a leader between their error bars.
ax.annotate("GPT-5.6-Sol", xy=pos["GPT-5.6-Sol"], xytext=(1.03, 77.3),
            ha="center", va="center", fontsize=FS["label"], color=LBL,
            arrowprops=dict(arrowstyle="-", color=PALETTE["gray_soft"], lw=0.7,
                            shrinkA=3, shrinkB=3))
lbl("GPT-5.5", 0, 15, ha="center")
lbl("GPT-5.4", -9, -9, ha="right")
lbl("GPT-5.6-Luna", 8, 9)
# mini and Luna nearly coincide; drop the mini leader straight into the empty
# low-left corner so it starts on its own marker and never crosses the Luna point.
ax.annotate("GPT-5.4-mini", xy=pos["GPT-5.4-mini"], xytext=(0.214, 65.0),
            ha="left", va="center", fontsize=FS["label"], color=LBL,
            arrowprops=dict(arrowstyle="-", color=PALETTE["gray_soft"], lw=0.7,
                            shrinkA=3, shrinkB=3))

PURP = FAM_COLOR["Gemini CLI"]
# The 3.1-Pro arm is isolated at a lower cost point; label it on its own, with
# the leader approaching from the upper-left so it lands on the marker's edge
# rather than running down the vertical error-bar.
ax.annotate("Gemini 3.1-Pro", xy=pos["Gemini-3.1-Pro"], xytext=(0.62, 76.2),
            ha="right", va="center", fontsize=FS["annot"], color=LBL,
            arrowprops=dict(arrowstyle="-", color=PURP, lw=0.8, shrinkA=2, shrinkB=4))
# The 3.5/3.6-Flash arms sit at ~$1.16; one label, a leader to each marker,
# routed into the open space to the right so neither runs along an error bar.
ax.annotate("Gemini 3.5 / 3.6-Flash", xy=pos["Gemini-3.6-Flash"],
            xytext=(1.42, 71.0), ha="left", va="center",
            fontsize=FS["annot"], color=LBL,
            arrowprops=dict(arrowstyle="-", color=PURP, lw=0.8, shrinkA=2, shrinkB=5))
ax.annotate("", xy=pos["Gemini-3.5-Flash"], xytext=(1.42, 71.0),
            arrowprops=dict(arrowstyle="-", color=PURP, lw=0.8, shrinkA=2, shrinkB=5))

ax.set_xscale("log")
ax.set_xlim(0.17, 2.55)
ax.set_ylim(64.2, 78.4)
xt = [0.2, 0.3, 0.5, 1.0, 2.0]
ax.set_xticks(xt); ax.set_xticklabels([f"${v:g}" for v in xt])
yt = [66, 68, 70, 72, 74, 76, 78]
ax.set_yticks(yt); ax.set_yticklabels([str(v) for v in yt])
ax.minorticks_off()
for t in ax.get_xticklabels() + ax.get_yticklabels():
    t.set_fontfamily("monospace")
ax.set_xlabel("Cost per run (USD, log scale)", fontsize=FS["axis"], color=INK)
ax.set_ylabel("Accuracy (%)", fontsize=FS["axis"], color=INK)
ax.tick_params(length=4.0, width=1.0, direction="out")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(PALETTE["gray_medium"])
ax.set_axisbelow(True)
ax.grid(axis="y", color=PALETTE["gray_whisper"], linewidth=0.7, zorder=0)

handles = [Line2D([0], [0], marker="o", lw=0, markersize=7,
                  markerfacecolor=FAM_COLOR[f], markeredgecolor="white", label=f)
           for f in ("Claude Code", "Codex", "Gemini CLI")]
ax.legend(handles=handles, loc="lower right", fontsize=FS["legend"], labelcolor=INK,
          handletextpad=0.5, borderaxespad=0.8, title="Harness family",
          title_fontsize=FS["legend"])

fig.savefig(OUT / "fig_cost_accuracy_fixed.pdf")
fig.savefig(OUT / "fig_cost_accuracy_fixed.png", dpi=200)
print("wrote", OUT / "fig_cost_accuracy_fixed.pdf")
