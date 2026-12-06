"""Render the schematic temporal/spectral uncertainty comparison (Figure 1).

The deterministic curves illustrate the formulation; they are not experiment data.
Run with Python, NumPy, Matplotlib, and a LaTeX installation from any directory.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica"],
    "font.size": 6.0,
    "text.usetex": True,
    "text.latex.preamble": (
        r"\usepackage{fix-cm}\usepackage[T1]{fontenc}"
        r"\usepackage{newtxtext}\usepackage{amsmath}"
    ),
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.55,
})

BLUE = "#80AED3"
ORANGE = "#FFB37D"
GREEN = "#91C185"
PURPLE = "#BAA5D4"
RED = "#EA5D54"
INK = "#2B2F34"
MUTED = "#7B8188"
GRID = "#D4D7DB"


def tint(color, amount):
    return tuple(amount * v + (1.0 - amount) for v in to_rgb(color))


def panel(ax, title):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    frame = FancyBboxPatch(
        (0.006, 0.018), 0.988, 0.964,
        boxstyle="round,pad=0.002,rounding_size=0.025",
        facecolor="white", edgecolor=MUTED, linewidth=0.55, zorder=-5,
    )
    ax.add_patch(frame)
    header = Rectangle((0.005, 0.815), 0.99, 0.17,
                       facecolor=tint(BLUE, 0.18), edgecolor="none", zorder=-4)
    header.set_clip_path(frame)
    ax.add_patch(header)
    ax.plot([0.006, 0.994], [0.815, 0.815], color=GRID, lw=0.45)
    ax.text(0.5, 0.90, title, ha="center", va="center", color=INK,
            fontsize=6.4, fontweight="bold")


def line(ax, t, values, box, color, lw=0.7, alpha=1):
    x, y, w, h = box
    ax.plot(x + w * t, y + h * values, color=color, lw=lw,
            alpha=alpha, solid_capstyle="round", clip_on=False)


def ribbon(ax, t, values, width, box, color, alpha):
    x, y, w, h = box
    ax.fill_between(x + w * t, y + h * (values - width),
                    y + h * (values + width), color=color,
                    alpha=alpha, linewidth=0)


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->",
                               mutation_scale=4.8, linewidth=0.50,
                               color=color, shrinkA=0, shrinkB=0))


def temporal_panel(ax, t, trend, observed):
    panel(ax, r"\textbf{Temporal scale} $\sigma_t$")
    box = (0.06, 0.21, 0.51, 0.48)
    x, y, w, h = box
    ax.plot([x, x, x + w], [y + h, y, y], color=MUTED, lw=0.55)
    mean = 0.50 + 0.28 * trend / np.max(np.abs(trend))
    mixed = 0.50 + 0.28 * observed / np.max(np.abs(observed))
    ribbon(ax, t, mean, 0.17, box, RED, 0.20)
    line(ax, t, mixed, box, INK, lw=0.50, alpha=0.65)
    line(ax, t, mean, box, RED, lw=0.85)
    ax.text(x + 0.01, 0.745, "mixed signal", color=MUTED,
            fontsize=5.0, ha="left", va="center")
    ax.text(x + w / 2, 0.13, r"$t$", fontsize=6.0,
            color=INK, ha="center", va="center")
    for label, color, cy, target in [
        ("low", BLUE, 0.64, 0.50),
        ("middle", ORANGE, 0.45, 0.45),
        ("high", GREEN, 0.26, 0.40),
    ]:
        ax.text(0.705, cy, label, ha="right", va="center",
                fontsize=4.9, color=INK)
        ax.add_patch(Rectangle((0.72, cy - 0.033), 0.05, 0.066,
                               facecolor=color, edgecolor=color, lw=0.4))
        arrow(ax, (0.785, cy), (0.845, target), color)
    ax.add_patch(FancyBboxPatch(
        (0.845, 0.355), 0.12, 0.19,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=tint(PURPLE, 0.32), edgecolor=PURPLE, linewidth=0.6,
    ))
    ax.text(0.905, 0.45, r"$\sigma_t$", ha="center", va="center",
            fontsize=7.0, color=INK)
    ax.text(0.825, 0.175, "aggregate scale", ha="center", va="center",
            fontsize=4.9, color=MUTED)


def spectral_panel(ax, t, components):
    panel(ax, r"\textbf{Spectral scales} $\sigma(f,t)$")
    rows = [
        ("low", BLUE, 0.68, 0.055, 1),
        ("middle", ORANGE, 0.46, 0.11, 2),
        ("high", GREEN, 0.24, 0.18, 3),
    ]
    for (label, color, cy, width, b), signal in zip(rows, components):
        ax.text(0.035, cy, label, ha="left", va="center",
                fontsize=5.3, color=INK)
        box = (0.235, cy - 0.065, 0.43, 0.13)
        center = 0.5 + 0.26 * signal / np.max(np.abs(signal))
        ribbon(ax, t, center, width, box, color, 0.35)
        line(ax, t, center, box, color, lw=0.85)
        ax.plot([0.23, 0.675], [cy - 0.078, cy - 0.078],
                color=GRID, linewidth=0.45)
        ax.add_patch(FancyBboxPatch(
            (0.79, cy - 0.065), 0.17, 0.13,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=tint(color, 0.32), edgecolor=color, linewidth=0.65,
        ))
        ax.text(0.875, cy, rf"$\sigma_t^{{({b})}}$", ha="center", va="center",
                fontsize=6.4, color=INK)
        arrow(ax, (0.69, cy), (0.775, cy), color)
    ax.text(0.45, 0.10, r"$t$", ha="center", va="center", fontsize=6.0, color=INK)
    ax.text(0.875, 0.10, "band-wise", ha="center", va="center",
            fontsize=4.9, color=MUTED)


def main():
    # Retain the original deterministic mixed-signal components.
    t = np.linspace(0, 1, 220)
    low = 0.62 * np.sin(2 * np.pi * (1.35 * t + 0.04))
    middle = 0.18 * np.sin(2 * np.pi * (4.0 * t + 0.15))
    high = 0.16 * np.sin(2 * np.pi * (17.0 * t + 0.12))
    observed = low + middle + high
    # Match the existing PDF's physical footprint to preserve manuscript pagination.
    fig, axes = plt.subplots(1, 2, figsize=(243.108 / 72, 77.8176 / 72),
                             gridspec_kw={"wspace": 0.065})
    temporal_panel(axes[0], t, low, observed)
    spectral_panel(axes[1], t, (low, middle, high))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.992, bottom=0.008)
    out = Path(__file__).resolve().with_name("spectral_motivation")
    for extension in ["pdf", "svg", "png"]:
        fig.savefig(out.with_suffix("." + extension), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
