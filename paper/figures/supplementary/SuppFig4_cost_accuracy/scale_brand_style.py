"""
Scale 2.0 *brand* style for CliniCARE-Bench data figures (Nature-legible).

Distinct from the vendored ``scale_plot_style.py`` (serif, vivid). This module
follows brand.scale.com: Host Grotesk (sans) headings/body, Geist Mono for
numeric labels, and the muted Scale accent palette. Figures are designed at the
paper's true text width (~6.86in) so point sizes render 1:1 at final size and
stay >=7pt, per Nature figure guidelines.

    from scale_brand_style import apply_scale_style, PALETTE, title_block, source_note
"""
from __future__ import annotations

import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- paper geometry (scaleai-paper.cls: letter, 0.82in L/R margins) ----
TEXT_WIDTH_IN = 6.86          # \textwidth == \linewidth (single column)

# ---- fonts: brand Aeonik -> OSS fallbacks Host Grotesk / Geist Mono ----
_FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")  # bundled copy
_FILES = ("HostGrotesk.ttf", "GeistMono.ttf")

FAMILY = "sans-serif"   # -> Host Grotesk
MONO = "monospace"      # -> Geist Mono

# ---- Scale 2.0 palette (brand.scale.com) ----
PALETTE = {
    "black": "#000000", "white": "#FFFFFF",
    "evergreen": "#193A29",   # Evergreen Core
    "atlas": "#273252",       # Atlas Blue
    "tan": "#A8927C",         # Foundry Tan
    "purple": "#79648C",      # Archive Purple
    "slate": "#839CB2",       # Cloud Slate
    "gray_soft": "#929292", "gray_medium": "#C7C7C7", "gray_whisper": "#EAEAEA",
}
INK = "#111111"          # titles / body
INK_SUB = "#5C5C5C"      # subtitle
INK_FAINT = "#7A7A7A"    # source note / faint furniture

CATEGORICAL = [PALETTE["atlas"], PALETTE["tan"], PALETTE["evergreen"],
               PALETTE["purple"], PALETTE["slate"], PALETTE["gray_soft"]]

# Nature-legible type scale (points, at 1:1 final size)
FS = {"title": 11.0, "subtitle": 8.2, "axis": 8.5, "tick": 8.0,
      "label": 8.0, "value": 7.2, "annot": 7.5, "legend": 7.8, "source": 6.8}


def _register_fonts():
    for f in _FILES:
        p = os.path.join(_FONT_DIR, f)
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
            except Exception:
                pass
    names = {f.name for f in font_manager.fontManager.ttflist}
    sans = [n for n in ("Host Grotesk", "Helvetica Neue", "Helvetica", "Arial") if n in names]
    sans.append("DejaVu Sans")
    mono = [n for n in ("Geist Mono",) if n in names] + ["Menlo", "DejaVu Sans Mono"]
    return sans, mono


def apply_scale_style():
    sans, mono = _register_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.monospace": mono,
        "font.size": FS["tick"],
        "text.color": INK,
        "axes.edgecolor": PALETTE["gray_medium"],
        "axes.labelcolor": INK,
        "axes.labelsize": FS["axis"],
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_FAINT, "ytick.color": INK,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "grid.color": PALETTE["gray_whisper"], "grid.linewidth": 0.7,
        "figure.facecolor": PALETTE["white"], "axes.facecolor": PALETTE["white"],
        "savefig.facecolor": PALETTE["white"], "savefig.dpi": 400,
        "legend.frameon": False, "legend.fontsize": FS["legend"],
        "lines.linewidth": 1.3,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def title_block(fig, title, subtitle=None, x=0.012, y=0.975, sub_dy=0.052):
    """Bold takeaway title with a lighter gray finding line above it."""
    if subtitle:
        fig.text(x, y, subtitle, ha="left", va="top",
                 fontsize=FS["subtitle"], color=INK_SUB)
        fig.text(x, y - sub_dy, title, ha="left", va="top",
                 fontsize=FS["title"], fontweight="bold", color=INK)
    else:
        fig.text(x, y, title, ha="left", va="top",
                 fontsize=FS["title"], fontweight="bold", color=INK)


def source_note(fig, text, x=0.5, y=0.013):
    fig.text(x, y, text, ha="center", va="bottom",
             fontsize=FS["source"], style="italic", color=INK_FAINT)
