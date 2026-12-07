import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


DATA = [
    # CRPS and MSE are ETTh1 values from tab/tab1.tex and tab/tab_point_forecast.tex.
    # Inference time is the ETTh1, H=192, batch_size=8, num_samples=20 benchmark.
    {"model": "SpecVAE", "crps": 0.340, "mse": 0.481, "time_ms": 150.533},
    {"model": "NsDiff", "crps": 0.392, "mse": 0.594, "time_ms": 921.580},
    {"model": "TimeGrad", "crps": 0.606, "mse": 1.062, "time_ms": 92487.578},
    {"model": "CSDI", "crps": 0.492, "mse": 0.949, "time_ms": 10812.497},
    {"model": "TimeDiff", "crps": 0.465, "mse": 0.517, "time_ms": 7671.422},
    {"model": "DiffusionTS", "crps": 0.603, "mse": 1.089, "time_ms": 66322.630},
    {"model": "TMDM", "crps": 0.452, "mse": 0.696, "time_ms": 1658.622},
]

# Shared method-diagram palette; two lighter tints distinguish seven methods.
COLORS = {
    "SpecVAE": "#EA5D54",     # RGB 234, 93, 84
    "NsDiff": "#80AED3",      # RGB 128, 174, 211
    "TimeGrad": "#BAA5D4",    # RGB 186, 165, 212
    "CSDI": "#FFB37D",        # RGB 255, 179, 125
    "TimeDiff": "#B9D2E7",    # light tint of blue
    "DiffusionTS": "#FFC69E", # light tint of orange
    "TMDM": "#91C185",        # RGB 145, 193, 133
}

OFFSETS = {
    "SpecVAE": (0.010, -0.018),
    "NsDiff": (0.006, 0.035),
    "TimeGrad": (-0.072, -0.065),
    "CSDI": (-0.033, 0.052),
    "TimeDiff": (0.006, -0.065),
    "DiffusionTS": (-0.083, 0.060),
    "TMDM": (0.010, 0.030),
}


def bubble_area(time_ms):
    """Readable bubble area using log time because runtimes span over 600x."""
    return 65 + 215 * (np.log10(time_ms) - 2.0)


def format_time(time_ms):
    if time_ms >= 1000:
        return f"{time_ms / 1000:.1f}s"
    return f"{time_ms:.0f}ms"


def main():
    parser = argparse.ArgumentParser(description="Draw the ETTh1 accuracy-latency bubble plot.")
    parser.add_argument("--output-dir", type=Path, default=Path("figs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.75, 2.85))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.18)

    for row in DATA:
        ax.scatter(
            row["crps"],
            row["mse"],
            s=bubble_area(row["time_ms"]),
            color=COLORS[row["model"]],
            edgecolor="white",
            linewidth=0.75,
            alpha=0.82,
            zorder=3,
        )
        dx, dy = OFFSETS[row["model"]]
        label = f"{row['model']}\n{format_time(row['time_ms'])}"
        weight = "bold" if row["model"] == "SpecVAE" else "normal"
        ax.text(
            row["crps"] + dx,
            row["mse"] + dy,
            label,
            fontsize=6.7,
            fontweight=weight,
            ha="left",
            va="center",
            color="#111111",
            zorder=4,
        )

    ax.scatter(
        DATA[0]["crps"],
        DATA[0]["mse"],
        marker="*",
        s=70,
        color="#FFFFFF",
        edgecolor=COLORS["SpecVAE"],
        linewidth=0.8,
        zorder=5,
    )

    legend_times = [150, 1000, 10000, 90000]
    handles = [
        ax.scatter([], [], s=bubble_area(t), color="#999999", alpha=0.55, edgecolor="white", linewidth=0.6)
        for t in legend_times
    ]
    ax.legend(
        handles,
        [format_time(t) for t in legend_times],
        title="Inference time",
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        borderaxespad=0.0,
        labelspacing=0.42,
        handletextpad=1.1,
        title_fontsize=7,
    )

    ax.set_xlabel("CRPS (lower is better)")
    ax.set_ylabel("MSE (lower is better)")
    ax.set_xlim(0.31, 0.65)
    ax.set_ylim(0.39, 1.18)
    ax.grid(True, color="#E5E7EB", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(args.output_dir / "inference_time_bubble.pdf", bbox_inches="tight")
    fig.savefig(args.output_dir / "inference_time_bubble.png", dpi=300, bbox_inches="tight")
    fig.savefig(args.output_dir / "inference_time_bubble.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
