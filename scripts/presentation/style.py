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
# Research Note — warm-cream light theme, deep-teal ACCENT (matches deck.html :root)
PAPER = "#F6F4EE"         # warm cream page background (matches slide --paper)
ACCENT = "#0E6E56"        # deep teal — strategy / primary series
ACCENT_LIGHT = "#8FC2B2"  # light teal fills / histogram bars
BTC = "#BE7A1E"           # ochre/amber — BTC-the-series ONLY (darkened for light bg)
SPY = "#8A8378"           # warm gray — SPY benchmark
POS = "#1D7A4C"           # green — pass / positive (readable on light)
NEG = "#C0492F"           # warm red — fail / negative value (readable on light)
AMBER = "#BE7A1E"         # ochre — CT book / choppy regime
INK = "#1B1D1F"           # near-black text (on cream)
MUTED = "#6A645A"         # warm gray secondary text
GRID = "#E2DCD0"          # light warm gridlines
PANEL = "#FFFFFF"         # white panel fill

REGIME_COLORS = {
    "trending": "#E7F0EC",  # pale teal tint
    "choppy": "#F5ECDA",    # pale amber tint
    "stress": "#F7E7E0",    # pale red tint
}
REGIME_EDGE = {
    "trending": "#0E6E56",
    "choppy": "#BE7A1E",
    "stress": "#C0492F",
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
