"""
Nature Communications-compliant figure style (harness-benchmark figures).

Conforms to the Nature research figure specifications:
  * Sans-serif, preferably Helvetica or Arial  -> Arial (system TTF, embedded).
  * All text 5-7 pt (panel labels would be 8 pt bold; single-panel figs here
    carry none).
  * Double-column width 180 mm (single column 88 mm) at 1:1 final size.
  * Fonts embedded, non-outlined (pdf.fonttype 42); RGB colour; vector PDF out.
  * Substantive rules >= ~1 pt; only hairline gridlines are lighter.

Keeps the CliniCARE/HEB harness colour convention so the figure set stays
internally consistent.
"""
from __future__ import annotations
import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- Nature print geometry ----
MM = 1.0 / 25.4
DOUBLE_COL_IN = 180 * MM      # 7.087 in  (double column)
SINGLE_COL_IN = 88 * MM       # 3.465 in  (single column)
MAX_HEIGHT_IN = 220 * MM      # 8.661 in  (max figure height)

# ---- fonts: Nature prefers Helvetica/Arial. Arial.ttf subsets/embeds cleanly. ----
_ARIAL_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]
_HELV_CANDIDATES = ["/System/Library/Fonts/Helvetica.ttc"]

# ---- palette (Scale 2.0 furniture + vivid harness accents) ----
PALETTE = {
    "black": "#000000", "white": "#FFFFFF",
    "gray_soft": "#8C8C8C", "gray_medium": "#BDBDBD", "gray_whisper": "#E6E6E6",
}
INK = "#000000"          # Nature body/labels: true black
INK_SUB = "#333333"
INK_FAINT = "#5C5C5C"

# Colour-blind-safe harness accents (Okabe-Ito base + deep rose for Gemini).
# Verified CIEDE2000 under deuteran/protan/tritan sim: worst-case pairwise dE = 12.4.
HARNESS = {
    "Claude Code": "#D55E00",   # vermillion
    "Codex":       "#0072B2",   # blue
    "Gemini CLI":  "#AA3377",   # deep rose
    "opencode":    "#009E73",   # bluish green
}

# ---- type scale: every value within Nature's 5-7 pt window ----
FS = {"axis": 7.0, "tick": 6.0, "label": 6.5, "value": 6.0,
      "annot": 6.0, "legend": 6.5}


def _register_fonts():
    fam = "DejaVu Sans"
    for p in _ARIAL_CANDIDATES:
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            fam = "Arial"
            break
    else:
        for p in _HELV_CANDIDATES:
            if os.path.exists(p):
                try:
                    font_manager.fontManager.addfont(p)
                    fam = "Helvetica"
                except Exception:
                    pass
                break
    names = {f.name for f in font_manager.fontManager.ttflist}
    # Arimo and Liberation Sans are metric-compatible with Arial; they stand in where Arial and
    # Helvetica are not installed (most Linux machines).
    stack = [n for n in (fam, "Arial", "Helvetica", "Helvetica Neue", "Arimo", "Liberation Sans")
             if n in names and n != "DejaVu Sans"]
    stack.append("DejaVu Sans")
    return stack


def apply_nature_style():
    sans = _register_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": sans,
        "font.size": FS["tick"],
        "text.color": INK,
        "axes.edgecolor": "#000000",
        "axes.labelcolor": INK,
        "axes.labelsize": FS["axis"],
        "axes.linewidth": 1.0,          # >= 1 pt rule
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
        "grid.color": PALETTE["gray_whisper"], "grid.linewidth": 0.5,
        "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF", "savefig.dpi": 600,
        "legend.frameon": False, "legend.fontsize": FS["legend"],
        "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "pdf.compression": 6,
    })
    return sans
