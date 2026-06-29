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
# Graphite — neutral dark theme, blue ACCENT only (matches deck.html :root)
PAPER = "#121519"         # neutral charcoal page background
ACCENT = "#5B9DF0"        # clean blue — strategy / primary series
ACCENT_LIGHT = "#9BC2F7"  # light blue fills
BTC = "#E0A84A"           # amber — BTC-the-series ONLY
SPY = "#8B94A2"           # neutral slate — SPY benchmark
POS = "#46B98A"           # green — pass / positive
NEG = "#E0705A"           # warm red — fail / negative value
AMBER = "#E0A84A"         # amber — CT book / choppy regime
INK = "#EAEEF4"           # light text (on dark)
MUTED = "#8B94A2"         # neutral slate secondary text
GRID = "#2E343E"          # neutral gridlines
PANEL = "#1B1F26"         # neutral panel fill

REGIME_COLORS = {
    "trending": "#1C2A3D",  # dark blue tint
    "choppy": "#322E1E",    # dark amber tint
    "stress": "#322120",    # dark red tint
}
REGIME_EDGE = {
    "trending": "#5B9DF0",
    "choppy": "#E0A84A",
    "stress": "#E0705A",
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
