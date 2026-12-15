"""Regenerate the six result figures for CliniCARE-Bench from the tex tables.

Styling follows the Scale 2.0 *brand* look (Host Grotesk sans, Geist Mono for
numeric labels, restrained furniture; see ``scale_brand_style.py``). The marker
colours are deliberately kept as the original harness-family accents
(terracotta / blue / purple / green) rather than the muted brand accents.

Data is transcribed directly from ``result_metric_aligned.tex``:
  * the primary leaderboard (Table tab:main750)             -> trap, under-abstention, cost
  * the commented per-class F1 table (tab:main750-perclass) -> per-class heatmap
  * the commented scenario table (tab:scenario-table)       -> scenario strip plot
The coverage matrix is a structural figure (not tied to leaderboard values) and
is reproduced from its fixed scenario/skill/specialty design.

Run from the template root:
    python figure_sources/regenerate_result_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from scale_brand_style import INK, INK_FAINT, INK_SUB, PALETTE, apply_scale_style, save

apply_scale_style()

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures"

# Neutral inks / greys pulled from the brand palette
GRID = PALETTE["gray_whisper"]
FAINT = PALETTE["gray_soft"]
RULE = PALETTE["gray_medium"]
BAND = PALETTE["gray_whisper"]
NAVY = PALETTE["atlas"]          # structural dots / bars (brand Atlas Blue)

# Sequential ramp for the heatmap: white -> slate -> atlas (brand house style)
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "scale_seq", [PALETTE["white"], PALETTE["slate"], PALETTE["atlas"]])

# ---------------------------------------------------------------------------
# Harness families -- ORIGINAL accent colours preserved (not the brand accents)
# ---------------------------------------------------------------------------
FAMILY_COLOR = {
    "Claude Code": "#E27553",   # terracotta
    "Codex":       "#598DD2",   # blue
    "Gemini CLI":  "#A37CAD",   # purple
    "opencode":    "#62A16E",   # forest green
}
FAMILY_ORDER = ["Claude Code", "Codex", "Gemini CLI", "opencode"]


def _mono(obj):
    """Set a text/collection to the Geist Mono numeric face."""
    obj.set_fontfamily("monospace")
    return obj


# ---------------------------------------------------------------------------
# Primary leaderboard (Table tab:main750). Values are percentages except USD.
# fields: model, family, acc, trap_adj, over_com, over_abs, usd
# ---------------------------------------------------------------------------
LEADERBOARD = [
    ("Opus 5",           "Claude Code", 75.6, 70.0, 32.0, 10.5, 2.05),
    ("Sonnet 5",         "Claude Code", 73.9, 65.6, 30.7, 10.8, 0.92),
    ("GPT-5.6-Sol",      "Codex",       73.2, 67.5, 31.3, 12.0, 1.12),
    ("GPT-5.6-Luna",     "Codex",       66.8, 60.8, 39.3, 16.5, 0.21),
    ("GPT-5.5",          "Codex",       76.1, 71.3, 38.7,  7.7, 1.51),
    ("GPT-5.4",          "Codex",       71.1, 65.6, 36.7, 11.2, 0.73),
    ("GPT-5.4-mini",     "Codex",       66.4, 56.1, 52.7, 12.2, 0.20),
    ("Gemini-3.6-Flash", "Gemini CLI",  72.9, 59.1, 38.0,  7.3, 1.15),
    ("Gemini-3.5-Flash", "Gemini CLI",  71.9, 60.0, 42.0,  7.5, 1.17),
    ("Gemini-3.1-Pro",   "Gemini CLI",  72.7, 57.9, 21.3, 11.2, 0.95),
    ("DeepSeek-V4-Pro",  "opencode",    68.7, 58.7, 40.7,  9.7, None),
    ("DeepSeek-V4-Flash","opencode",    70.7, 58.3, 52.0,  7.8, None),
    ("GLM-5.2",          "opencode",    73.6, 64.8, 42.0,  7.5, None),
    ("Qwen-3.7-Plus",    "opencode",    65.3, 53.1, 46.0, 14.0, None),
    ("MiniMax-M3",       "opencode",    65.9, 54.7, 55.3, 10.5, None),
    ("Kimi-K2.7-Code",   "opencode",    66.5, 54.1, 52.7, 10.5, None),
]

# Per-class F1 (Table tab:main750-perclass): Yes, No, lack, amb -- leaderboard order
PERCLASS = [
    ("Opus 5",           "Claude Code", 0.809, 0.771, 0.628, 0.596),
    ("Sonnet 5",         "Claude Code", 0.796, 0.749, 0.643, 0.426),
    ("GPT-5.6-Sol",      "Codex",       0.795, 0.740, 0.619, 0.500),
    ("GPT-5.6-Luna",     "Codex",       0.739, 0.708, 0.494, 0.411),
    ("GPT-5.5",          "Codex",       0.830, 0.762, 0.605, 0.600),
    ("GPT-5.4",          "Codex",       0.775, 0.736, 0.555, 0.464),
    ("GPT-5.4-mini",     "Codex",       0.764, 0.678, 0.442, 0.353),
    ("Gemini-3.6-Flash", "Gemini CLI",  0.801, 0.714, 0.621, 0.473),
    ("Gemini-3.5-Flash", "Gemini CLI",  0.786, 0.714, 0.611, 0.377),
    ("Gemini-3.1-Pro",   "Gemini CLI",  0.771, 0.733, 0.653, 0.500),
    ("DeepSeek-V4-Pro",  "opencode",    0.752, 0.695, 0.556, 0.444),
    ("DeepSeek-V4-Flash","opencode",    0.800, 0.705, 0.500, 0.340),
    ("GLM-5.2",          "opencode",    0.804, 0.743, 0.597, 0.426),
    ("Qwen-3.7-Plus",    "opencode",    0.737, 0.678, 0.438, 0.463),
    ("MiniMax-M3",       "opencode",    0.742, 0.690, 0.408, 0.380),
    ("Kimi-K2.7-Code",   "opencode",    0.751, 0.699, 0.431, 0.350),
]

# Scenario accuracy (Table tab:scenario-table). Column order matches SCEN_ARMS.
SCEN_ARMS = [
    ("Opus 5", "Claude Code"), ("Sonnet 5", "Claude Code"),
    ("GPT-5.6-Sol", "Codex"), ("GPT-5.6-Luna", "Codex"), ("GPT-5.5", "Codex"),
    ("GPT-5.4", "Codex"), ("GPT-5.4-mini", "Codex"),
    ("Gemini-3.6-Flash", "Gemini CLI"), ("Gemini-3.5-Flash", "Gemini CLI"),
    ("Gemini-3.1-Pro", "Gemini CLI"),
    ("DeepSeek-V4-Pro", "opencode"), ("DeepSeek-V4-Flash", "opencode"),
    ("GLM-5.2", "opencode"), ("Qwen-3.7-Plus", "opencode"),
    ("MiniMax-M3", "opencode"), ("Kimi-K2.7-Code", "opencode"),
]
SCENARIOS = [
    ("eol-goal-concordance",   [93,93,100,97,93,97,93,90,90,100,77,93,90,83,87,90], 91.7),
    ("overdose-disposition",   [87,97,87,83,90,90,97,97,97,90,93,97,90,80,80,97], 90.6),
    ("renal-trajectory",       [87,93,90,90,93,90,97,83,93,90,90,87,83,87,90,83], 89.2),
    ("transfusion-audit",      [87,90,87,83,90,90,87,90,90,90,87,90,90,83,90,83], 87.9),
    ("discharge-audit",        [93,77,80,83,90,90,63,80,83,90,77,73,80,80,80,83], 81.5),
    ("advanced-imaging",       [83,87,87,90,83,77,67,87,87,77,80,73,87,77,73,77], 80.6),
    ("hfref-gdmt",             [80,87,83,63,83,73,70,83,83,77,80,73,80,73,70,70], 76.9),
    ("post-ct-aki",            [83,83,90,93,90,73,80,73,77,73,60,77,67,60,80,67], 76.7),
    ("sepsis-bundle",          [83,80,83,80,83,77,77,83,80,87,67,73,83,67,53,60], 76.0),
    ("goals-of-care",          [93,90,90,60,87,83,57,67,70,97,87,77,83,63,57,53], 75.8),
    ("frequent-admitter",      [77,70,83,77,77,63,63,87,77,83,67,73,83,77,63,67], 74.2),
    ("readmission-30d",        [70,70,73,80,80,77,67,77,70,83,73,63,73,70,70,60], 72.3),
    ("icu-delirium",           [67,83,60,63,63,67,67,77,73,63,60,60,77,67,63,80], 68.1),
    ("sepsis-source-abx",      [80,60,63,43,70,67,73,80,67,73,57,77,77,57,67,47], 66.0),
    ("med-reconciliation",     [87,70,73,57,60,60,53,60,70,83,73,53,83,57,57,60], 66.0),
    ("postop-complications",   [53,60,57,63,70,67,67,70,67,67,70,77,63,63,67,67], 65.4),
    ("pe-workup",              [77,63,70,63,67,63,50,63,63,67,63,67,57,67,57,57], 63.3),
    ("dka-resolution",         [83,57,87,60,90,77,23,73,67,60,53,47,70,43,53,63], 62.9),
    ("hyperkalemia-management",[60,57,63,60,70,70,67,47,53,53,67,60,80,63,63,67], 62.5),
    ("ams-workup",             [60,80,63,50,67,67,50,70,60,57,60,50,67,63,53,73], 61.9),
    ("empiric-abx",            [70,73,63,57,70,63,63,63,63,67,63,60,67,50,40,43], 61.0),
    ("he-precipitant",         [57,53,60,57,60,57,67,67,63,63,60,67,63,57,53,73], 61.0),
    ("stroke-time-targets",    [67,57,53,50,63,57,53,70,73,53,63,67,57,53,67,60], 60.2),
    ("anticoag-reversal",      [67,70,60,40,60,57,47,67,70,57,53,80,50,57,63,40], 58.5),
    ("pneumonia-curb65",       [47,47,23,27,53,27,63,20,10,17,37,53,40,37,50,43], 37.1),
]


def _out(name):
    return str(FIGURE_DIR / name)


def _family_legend_handles(open_label, filled_label):
    handles = [
        Line2D([0], [0], color=FAMILY_COLOR[f], lw=2.4, marker="o",
               markersize=5, markerfacecolor=FAMILY_COLOR[f],
               markeredgecolor=FAMILY_COLOR[f], label=f)
        for f in FAMILY_ORDER
    ]
    handles.append(Line2D([0], [0], color=INK, lw=0, marker="o", markersize=6,
                          markerfacecolor="white", markeredgecolor=INK,
                          label=open_label))
    handles.append(Line2D([0], [0], color=INK, lw=0, marker="o", markersize=6,
                          markerfacecolor=INK, markeredgecolor=INK,
                          label=filled_label))
    return handles


def _arrow_plot(rows, open_key, filled_key, xlabel, xlim, fname,
                open_label, filled_label, label_fmt="{:.1f}"):
    """Generic horizontal open->filled connector plot, sorted by filled desc."""
    ordered = sorted(rows, key=lambda r: r[filled_key], reverse=True)
    n = len(ordered)
    fig, ax = plt.subplots(figsize=(6.86, 5.4))
    ys = list(range(n))[::-1]  # first row at top

    span = xlim[1] - xlim[0]
    for y, r in zip(ys, ordered):
        c = FAMILY_COLOR[r["family"]]
        xo, xf = r[open_key], r[filled_key]
        ax.add_patch(FancyArrowPatch(
            (xo, y), (xf, y), arrowstyle="-|>", mutation_scale=9,
            lw=2.3, color=c, shrinkA=3.2, shrinkB=3.2, zorder=2))
        ax.plot(xo, y, marker="o", ms=7, mfc="white", mec=c, mew=1.6, zorder=3)
        ax.plot(xf, y, marker="o", ms=7, mfc=c, mec=c, zorder=4)
        if xf <= xo:
            t = ax.text(xf - span * 0.012, y, label_fmt.format(xf), ha="right",
                        va="center", fontsize=7.0, color=INK_SUB)
        else:
            t = ax.text(xf + span * 0.012, y, label_fmt.format(xf), ha="left",
                        va="center", fontsize=7.0, color=INK_SUB)
        _mono(t)

    ax.set_yticks(ys)
    ax.set_yticklabels([r["model"] for r in ordered], fontsize=8)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for lbl in ax.get_xticklabels():
        _mono(lbl)

    ax.legend(handles=_family_legend_handles(open_label, filled_label),
              loc="lower right", fontsize=7.4, handletextpad=0.5,
              labelspacing=0.4, borderpad=0.6)
    fig.tight_layout()
    save(fig, _out(fname))
    plt.close(fig)


def generate_trap():
    rows = [dict(model=m, family=f, acc=a, trap=t)
            for (m, f, a, t, *_) in LEADERBOARD]
    _arrow_plot(rows, "acc", "trap", "Accuracy (%)", (44, 78),
                "fig_trap_adjusted_ARROW", "Raw accuracy", "Defect-free")


def generate_underabstention():
    rows = [dict(model=m, family=f, over_abs=oa, over_com=oc)
            for (m, f, _a, _t, oc, oa, _u) in LEADERBOARD]
    _arrow_plot(rows, "over_abs", "over_com",
                "Directional abstention error (%)", (4, 60),
                "fig_underabstention", "Over-abstention", "Over-commitment")


def generate_cost_accuracy():
    vendor = [(m, f, a, u) for (m, f, a, _t, _oc, _oa, u) in LEADERBOARD
              if u is not None]
    fig, ax = plt.subplots(figsize=(6.86, 4.2))

    accs = [a for _m, _f, a, _u in vendor]
    ax.axhspan(min(accs), max(accs), color=BAND, zorder=0, lw=0)

    n = 750
    for m, f, a, u in vendor:
        se = np.sqrt((a / 100) * (1 - a / 100) / n) * 100
        c = FAMILY_COLOR[f]
        ax.errorbar(u, a, yerr=se, fmt="o", ms=6.5, color=c, mec=c,
                    ecolor=c, elinewidth=1.0, capsize=2.4, zorder=3)

    offsets = {
        "Opus 5": (8, 2, "left"), "Sonnet 5": (-8, 9, "right"),
        "GPT-5.6-Sol": (7, 12, "left"), "GPT-5.6-Luna": (10, 2, "left"),
        "GPT-5.5": (-8, 9, "right"), "GPT-5.4": (-8, -11, "right"),
    }
    for m, f, a, u in vendor:
        if m in offsets:
            dx, dy, ha = offsets[m]
            ax.annotate(m, xy=(u, a), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center",
                        fontsize=7.2, color=INK_SUB)
    # GPT-5.4-mini sits directly under GPT-5.6-Luna at the far left; drop its
    # label below with a short leader so it clears the axis and its neighbour
    mini = next(v for v in vendor if v[0] == "GPT-5.4-mini")
    ax.annotate("GPT-5.4-mini", xy=(mini[3], mini[2]), xytext=(0, -20),
                textcoords="offset points", ha="center", va="top",
                fontsize=7.2, color=INK_SUB,
                arrowprops=dict(arrowstyle="-", color=FAINT, lw=0.6))
    # leader points to the nearest Gemini marker (bottom-right of the cluster);
    # zorder below the markers so the marker caps the line -> it reads as touching
    gem = [(u, a) for m, f, a, u in vendor if f == "Gemini CLI"]
    tx, ty = max(gem, key=lambda p: p[0])  # rightmost/lowest marker
    ax.annotate("Gemini CLI ×3\n(3.1-Pro, 3.5-Flash, 3.6-Flash)",
                xy=(tx, ty), xytext=(1.5, 70.7), textcoords="data",
                ha="left", va="center", fontsize=7.2, color=INK_SUB, zorder=1,
                arrowprops=dict(arrowstyle="-",
                                color=FAMILY_COLOR["Gemini CLI"], lw=0.7,
                                shrinkA=2, shrinkB=0))

    ax.set_xscale("log")
    ax.set_xlabel("Cost per run (USD, log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlim(0.16, 2.6)
    ax.set_xticks([0.2, 0.3, 0.5, 1.0, 2.0])
    ax.get_xaxis().set_major_formatter(
        plt.FuncFormatter(lambda v, _p: f"\\${v:g}"))
    ax.minorticks_off()
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        _mono(lbl)

    handles = [Line2D([0], [0], marker="o", lw=0, ms=6,
                      color=FAMILY_COLOR[f], label=f)
               for f in ["Claude Code", "Codex", "Gemini CLI"]]
    ax.legend(handles=handles, title="Harness family", loc="lower right",
              fontsize=7.4, title_fontsize=7.6)
    fig.tight_layout()
    save(fig, _out("fig_cost_accuracy"))
    plt.close(fig)


def generate_perclass_f1():
    data = np.array([[r[2], r[3], r[4], r[5]] for r in PERCLASS])
    labels = [r[0] for r in PERCLASS]
    fams = [r[1] for r in PERCLASS]
    cols = ["Yes", "No", "Lack of\nData", "Medically\nAmbiguous"]
    nrows, ncols = data.shape

    fig, (axf, ax) = plt.subplots(
        1, 2, figsize=(6.86, 5.6),
        gridspec_kw={"width_ratios": [0.05, 1], "wspace": 0.52})
    im = ax.imshow(data, cmap=HEAT_CMAP, vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(nrows):
        for j in range(ncols):
            v = data[i, j]
            t = ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.2, color="white" if v > 0.55 else INK)
            _mono(t)

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(cols, fontsize=8)
    ax.xaxis.tick_bottom()
    ax.set_yticks(range(nrows))
    ax.set_yticklabels(labels, fontsize=8)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, ncols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)

    ax.add_patch(Rectangle((1.5, -0.5), 2, nrows, fill=False, edgecolor=INK,
                           lw=1.2, linestyle=(0, (4, 3)), zorder=5,
                           clip_on=False))

    axf.set_xlim(0, 1)
    axf.set_ylim(nrows - 0.5, -0.5)
    axf.set_axis_off()
    for fam in FAMILY_ORDER:
        idx = [i for i, ff in enumerate(fams) if ff == fam]
        top, bot = min(idx) - 0.5, max(idx) + 0.5
        axf.add_patch(Rectangle((0.55, top), 0.45, bot - top,
                                facecolor=FAMILY_COLOR[fam], edgecolor="none",
                                clip_on=False, zorder=4))
        axf.text(0.35, (top + bot) / 2, fam, rotation=90, ha="center",
                 va="center", fontsize=7.2, color=INK_SUB)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02,
                        ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_label("Per-class F1", fontsize=8)
    cbar.ax.tick_params(labelsize=7, length=0)
    for lbl in cbar.ax.get_yticklabels():
        _mono(lbl)
    save(fig, _out("fig_perclass_f1"))
    plt.close(fig)


def generate_scenario_accuracy():
    ordered = sorted(SCENARIOS, key=lambda s: s[2], reverse=True)
    fig, ax = plt.subplots(figsize=(6.86, 5.2))

    rng = np.random.default_rng(7)
    fams = [f for _m, f in SCEN_ARMS]
    for x, (name, vals, mean) in enumerate(ordered):
        jitter = (rng.random(len(vals)) - 0.5) * 0.5
        for dx, v, fam in zip(jitter, vals, fams):
            ax.plot(x + dx, v, marker="o", ms=3.4, mfc=FAMILY_COLOR[fam],
                    mec="white", mew=0.3, alpha=0.9, zorder=2)
    means = [s[2] for s in ordered]
    ax.plot(range(len(ordered)), means, "-o", color=INK, lw=1.6, ms=4.2,
            zorder=4, label="Cross-arm mean")

    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels([s[0] for s in ordered], rotation=55, ha="right",
                       fontsize=7.0)
    ax.set_ylabel("Verdict accuracy (%)")
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(True, axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for lbl in ax.get_yticklabels():
        _mono(lbl)

    handles = [Line2D([0], [0], marker="o", lw=0, ms=5,
                      color=FAMILY_COLOR[f], label=f) for f in FAMILY_ORDER]
    handles.append(Line2D([0], [0], marker="o", color=INK, lw=1.6, ms=4.5,
                          label="Cross-arm mean"))
    ax.legend(handles=handles, loc="upper right", fontsize=7.3,
              labelspacing=0.35)
    fig.tight_layout()
    save(fig, _out("fig_scenario_accuracy"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Coverage matrix (structural design figure)
# ---------------------------------------------------------------------------
SKILLS = [
    "Score / threshold", "Time-sensitive audit", "Sequence / pathway",
    "Guideline concordance", "Completeness audit", "Diagnostic / etiologic",
    "Cross-modal validation", "Reconciliation", "Negative / absence",
    "Longitudinal synthesis",
]
# scenario, skill-column indices, medical specialty, n
COVERAGE = [
    ("advanced-imaging",        [8],         "Radiology",         1),
    ("post-ct-aki",             [0, 5],      "Nephrology",        2),
    ("pe-workup",               [3, 4, 6],   "Pulmonary",         3),
    ("discharge-audit",         [6, 7],      "Cross-specialty",   2),
    ("renal-trajectory",        [0, 9],      "Nephrology",        2),
    ("sepsis-bundle",           [1, 2],      "Critical care",     2),
    ("readmission-30d",         [3, 6, 9],   "Cross-specialty",   3),
    ("empiric-abx",             [1, 2],      "Infect. disease",   2),
    ("med-reconciliation",      [7],         "Cross-specialty",   1),
    ("dka-resolution",          [1, 2],      "Endocrinology",     2),
    ("hfref-gdmt",              [3, 8],      "Cardiovascular",    2),
    ("stroke-time-targets",     [0, 1, 3],   "Neurology",         3),
    ("he-precipitant",          [4, 5],      "Gastro/hepatology", 2),
    ("overdose-disposition",    [1, 3],      "Med. toxicology",   2),
    ("icu-delirium",            [3, 4],      "Critical care",     2),
    ("goals-of-care",           [4, 8],      "Hospice/palliative",2),
    ("anticoag-reversal",       [3],         "Hematology",        1),
    ("pneumonia-curb65",        [0, 3],      "Pulmonary",         2),
    ("hyperkalemia-management", [0, 1, 2],   "Nephrology",        3),
    ("postop-complications",    [5, 6, 8],   "General surgery",   3),
    ("transfusion-audit",       [0, 3],      "Transfusion med.",  2),
    ("eol-goal-concordance",    [1, 6],      "Hospice/palliative",2),
    ("sepsis-source-abx",       [2, 5],      "Infect. disease",   2),
    ("frequent-admitter",       [5, 6, 9],   "Cross-specialty",   3),
    ("ams-workup",              [4],         "Neurology",         1),
]


def generate_coverage_matrix():
    nrows = len(COVERAGE)
    ncols = len(SKILLS)

    fig, ax = plt.subplots(figsize=(8.4, 9.4))
    ax.set_axis_off()

    XOFF = 3.8

    def xcol(j):
        return j + XOFF

    def yrow(i):
        return nrows - i

    gcol0, gcolN = xcol(0), xcol(ncols - 1)
    n_x = gcolN + 1.3
    spec_x = gcolN + 2.1

    for j in range(ncols):
        ax.plot([xcol(j), xcol(j)], [0.4, nrows + 0.4], color=GRID, lw=0.7,
                zorder=0)
    for i, (name, skills, spec, n) in enumerate(COVERAGE):
        y = yrow(i)
        ax.plot([gcol0 - 0.4, gcolN + 0.4], [y, y], color=GRID, lw=0.6,
                zorder=0)
        _mono(ax.text(-0.7, y, str(i + 1), ha="right", va="center",
                      fontsize=8, color=FAINT))
        ax.text(-0.3, y, name, ha="left", va="center", fontsize=8.5, color=INK)
        for j in skills:
            ax.plot(xcol(j), y, marker="o", ms=7, color=NAVY, zorder=3)
        _mono(ax.text(n_x, y, str(n), ha="center", va="center", fontsize=8,
                      color=FAINT))
        ax.text(spec_x, y, spec, ha="left", va="center", fontsize=8,
                color=INK_SUB)

    skill_base = nrows + 0.8
    for j, sk in enumerate(SKILLS):
        ax.text(xcol(j), skill_base, sk, rotation=90, ha="center", va="bottom",
                fontsize=8, color=INK)
    ax.text(n_x, skill_base, "n", ha="center", va="bottom", fontsize=8,
            color=FAINT)

    rule_y = nrows + 10.4
    title_y = nrows + 10.8
    ax.text(0.1, title_y, "Scenario", fontsize=11, ha="left", color=INK)
    ax.text((gcol0 + gcolN) / 2, title_y, "Reasoning skill", fontsize=11,
            ha="center", color=INK)
    ax.text(spec_x, title_y, "Medical specialty", fontsize=11, ha="left",
            color=INK)
    for x0, x1 in [(-0.7, 2.9), (gcol0 - 0.4, gcolN + 0.4),
                   (spec_x - 0.2, spec_x + 4.2)]:
        ax.plot([x0, x1], [rule_y, rule_y], color=RULE, lw=0.9)

    counts = [sum(1 for _n, sk, _s, _c in COVERAGE if j in sk)
              for j in range(ncols)]
    base = -1.2
    maxh = 2.4
    for j, cnt in enumerate(counts):
        h = maxh * cnt / max(counts)
        ax.add_patch(Rectangle((xcol(j) - 0.28, base), 0.56, h, facecolor=NAVY,
                               edgecolor="none"))
        _mono(ax.text(xcol(j), base - 0.35, str(cnt), ha="center", va="top",
                      fontsize=8, color=INK_SUB))
    ax.text(-0.3, base + maxh * 0.15, "scenarios per skill", ha="left",
            va="center", fontsize=8, color=FAINT)

    ax.set_xlim(-1.4, spec_x + 4.4)
    ax.set_ylim(base - 1.0, nrows + 11.6)
    save(fig, _out("coverage_matrix"))
    plt.close(fig)


def main():
    generate_trap()
    generate_underabstention()
    generate_cost_accuracy()
    generate_perclass_f1()
    generate_scenario_accuracy()
    generate_coverage_matrix()


if __name__ == "__main__":
    main()
