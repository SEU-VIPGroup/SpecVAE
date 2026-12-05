"""Render the archived non-DC Solar spectral diagnostic without rerunning inference."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "supplementary/figure-data/solar_nondc_spectrum.csv")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.data.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    freq = [float(r["frequency"]) for r in rows]
    residual = [float(r["residual_energy_norm"]) for r in rows]
    uncertainty = [float(r["predicted_uncertainty_norm"]) for r in rows]
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42,
                         "font.size": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.fontsize": 9, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(3.3, 2.3), constrained_layout=True)
    ax.plot(freq, residual, color="#222222", lw=1.6, label="Residual spectral energy")
    ax.plot(freq, uncertainty, color="#0072B2", lw=1.6, label="Predicted uncertainty")
    ax.set(xlabel="Normalized frequency", ylabel="Normalized spectrum",
           xlim=(min(freq), max(freq)), ylim=(0, 1.08))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#dddddd", lw=0.6, alpha=0.7)
    ax.legend(frameon=False, loc="upper right", handlelength=1.4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == "__main__":
    main()
