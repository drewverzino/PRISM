"""Shared matplotlib style for PRISM presentation figures.

Design system: light background, single accent color, assertion-style titles
(the title states the takeaway; the chart is the evidence). All figures are
sized for a 16:9 slide at 200 dpi.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
# Baruch / Zicklin School of Business — white/black theme, Zicklin Dark Blue ACCENT
# (Zicklin Dark Blue #004280 is Zicklin's official primary; matches deck.html :root)
PAPER = "#FFFFFF"         # white page background (matches slide --paper)
ACCENT = "#004280"        # Zicklin Dark Blue — strategy / primary series
ACCENT_LIGHT = "#8CAAC6"  # light blue fills / histogram bars
BTC = "#2B2E33"           # dark charcoal — BTC-the-series ONLY
SPY = "#9CA3AB"           # neutral gray — SPY benchmark
POS = "#004280"           # Zicklin Dark Blue — pass / positive
NEG = "#0B0D0F"           # near-black — fail / negative value
AMBER = "#6B7280"         # slate gray — CT book / choppy regime
INK = "#0B0D0F"           # near-black text (on white)
MUTED = "#5B6770"         # Baruch official Grey (PMS 431) — secondary text
GRID = "#E1E4E8"          # light cool gridlines
PANEL = "#FFFFFF"         # white panel fill

REGIME_COLORS = {
    "trending": "#EAF0F6",  # pale blue tint
    "choppy": "#F0F1F2",    # pale neutral tint
    "stress": "#E8E9EA",    # pale charcoal tint
}
REGIME_EDGE = {
    "trending": "#004280",
    "choppy": "#6B7280",
    "stress": "#0B0D0F",
}

# Figures render UNDER a native slide title bar: exact-canvas export, no titles.
FIGSIZE_FULL = (12.6, 5.5)    # full content area below the slide header (16:9 deck)
FIGSIZE_HALF = (6.2, 5.5)     # half-width content figure
FIGSIZE_WIDE = (12.6, 4.6)    # shallow banner figure
DPI = 200


def apply_style() -> None:
    """Apply the deck-wide rcParams. Call once per script before plotting."""
    mpl.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "axes.axisbelow": True,   # gridlines behind bars/lines, never striped across them
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.dpi": 100,
        "savefig.dpi": DPI,
        "savefig.bbox": None,         # exact canvas — uniform slide placement
        "savefig.pad_inches": 0.0,
    })


def m(s: str) -> str:
    """True-minus helper: matplotlib's unicode_minus fixes tick labels only,
    not text()/annotate() strings — route manual annotations through this."""
    return s.replace("-", "−")


def assertion_title(fig: plt.Figure, takeaway: str, context: str = "") -> None:
    """No-op: titles/context now live on the slide (native text), not in the figure.

    Kept so figure scripts remain churn-free; the takeaway/context strings are
    transplanted into build_deck.js slide headers.
    """
    return None


def save(fig: plt.Figure, name: str) -> str:
    """Save a figure into docs/presentation/figures/ and return the path."""
    from pathlib import Path
    out_dir = Path(__file__).resolve().parents[2] / "docs" / "presentation" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    # exact-canvas export: every figure has identical pixel dimensions, so
    # slide placement is uniform (no per-figure tight-crop drift)
    fig.savefig(path, bbox_inches=None, pad_inches=0)
    plt.close(fig)
    return str(path)
