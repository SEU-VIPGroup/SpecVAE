import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9.4,
    "axes.labelsize": 9.4,
    "axes.titlesize": 9,
    "legend.fontsize": 9.4,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.4,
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

def bubble_area(time_ms):
    """Readable bubble area using log time because runtimes span over 600x."""
    return 65 + 215 * (np.log10(time_ms) - 2.0)


def format_time(time_ms):
    if time_ms >= 1000:
        return f"{time_ms / 1000:.1f}s"
    return f"{time_ms:.0f}ms"


def main():
    parser = argparse.ArgumentParser(description="Draw the ETTh1 accuracy-latency bubble plot at final column size.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":9.4,"axes.labelsize":9.4,"legend.fontsize":9.4,
                        "xtick.labelsize":9.4,"ytick.labelsize":9.4})
    fig, ax = plt.subplots(figsize=(3.3125, 2.18))
    fig.subplots_adjust(left=0.19, right=0.94, top=0.78, bottom=0.24)
    labels = {
        "SpecVAE":(.342,.435,"left"), "NsDiff":(.392,.655,"center"),
        "TimeGrad":(.627,1.015,"right"), "CSDI":(.492,.875,"center"),
        "TimeDiff":(.47,.48,"left"), "DiffusionTS":(.63,1.16,"right"),
        "TMDM":(.458,.755,"left"),
    }
    for row in DATA:
        ax.scatter(row["crps"],row["mse"],s=bubble_area(row["time_ms"]),
                   color=COLORS[row["model"]],edgecolor="white",linewidth=.65,alpha=.82,zorder=3)
        x,y,ha=labels[row["model"]]
        ax.text(x,y,row["model"],fontsize=9.4,ha=ha,va="center",color="#222222",
                weight="bold" if row["model"]=="SpecVAE" else "normal",zorder=4)
    ax.scatter(DATA[0]["crps"],DATA[0]["mse"],marker="*",s=65,color="white",
               edgecolor=COLORS["SpecVAE"],linewidth=.7,zorder=5)
    # The same logarithmic bubble-area mapping as the original figure.
    times=[150,1000,90000]
    handles=[ax.scatter([],[],s=bubble_area(t),color="#999999",alpha=.55,
                        edgecolor="white",linewidth=.5) for t in times]
    # Reserve space above and below the largest legend marker at final column size.
    fig.legend(handles,[format_time(t) for t in times],loc="upper center",
               bbox_to_anchor=(.57,.96),ncol=3,frameon=False,fontsize=9.4,
               handletextpad=.5,columnspacing=1.25)
    fig.text(.02,.885,"Latency",fontsize=9.4,ha="left",va="center")
    ax.set_xlabel("CRPS (lower is better)",labelpad=2)
    ax.set_ylabel("MSE (lower is better)",labelpad=2)
    ax.set_xlim(.31,.65);ax.set_ylim(.39,1.19)
    ax.set_xticks([.35,.45,.55,.65]);ax.set_yticks([.4,.6,.8,1.0])
    ax.tick_params(length=2,pad=2)
    ax.grid(True,color="#E5E7EB",linewidth=.55)
    ax.spines[["top","right"]].set_visible(False)
    for extension in ["pdf","png","svg"]:
        output = args.output_dir/("inference_time_bubble."+extension)
        fig.savefig(output,dpi=600,facecolor="white")
        if extension == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines())+"\n")
    plt.close(fig)

if __name__ == "__main__":
    main()
