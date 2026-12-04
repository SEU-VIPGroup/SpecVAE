#!/usr/bin/env python3
"""Collect SpecVAE ProbTS horizon metrics into paper-ready tables."""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path


DEFAULT_DATASETS = [
    "etth1",
    "etth2",
    "ettm1",
    "ettm2",
    "electricity_ltsf",
    "exchange_ltsf",
    "illness_ltsf",
    "solar_ltsf",
    "traffic_ltsf",
]

DEFAULT_HORIZONS = [96, 192, 336, 720]

DEFAULT_METRICS = [
    "test_CRPS",
    "test_ND",
    "test_NRMSE",
    "test_MSE",
    "test_MASE",
    "test_CRPS-Sum",
    "test_ND-Sum",
    "test_NRMSE-Sum",
]

EXP_DIR_RE = re.compile(r"^(.+)_SpecVAEModel_CTX(\d+)_PRED(\d+)_seed(\d+)_log_")


def parse_experiment_path(csv_path: Path) -> dict[str, int | str]:
    for part in reversed(csv_path.parts):
        match = EXP_DIR_RE.match(part)
        if match:
            return {
                "dataset": match.group(1),
                "context_length": int(match.group(2)),
                "prediction_length": int(match.group(3)),
                "seed": int(match.group(4)),
            }
    raise ValueError(f"Cannot infer dataset/horizon/seed from {csv_path}")


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def collect_results(results_root: str | Path) -> list[dict[str, int | float | str | None]]:
    root = Path(results_root)
    rows: list[dict[str, int | float | str | None]] = []
    for csv_path in sorted(root.rglob("horizons_results.csv")):
        metadata = parse_experiment_path(csv_path)
        with csv_path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            for raw in reader:
                horizon = int(float(raw.get("horizon") or metadata["prediction_length"]))
                row: dict[str, int | float | str | None] = {
                    "dataset": metadata["dataset"],
                    "horizon": horizon,
                    "seed": metadata["seed"],
                    "context_length": metadata["context_length"],
                    "prediction_length": metadata["prediction_length"],
                    "result_dir": str(csv_path.parent),
                }
                for key, value in raw.items():
                    if key.startswith("test_"):
                        row[key] = parse_float(value)
                rows.append(row)
    return rows


def find_missing_pairs(
    rows: list[dict[str, int | float | str | None]],
    datasets: list[str],
    horizons: list[int],
) -> list[dict[str, int | str]]:
    expected_pairs = [(dataset, horizon) for dataset in datasets for horizon in horizons]
    return find_missing_expected_pairs(rows, expected_pairs)


def find_missing_expected_pairs(
    rows: list[dict[str, int | float | str | None]],
    expected_pairs: list[tuple[str, int]],
) -> list[dict[str, int | str]]:
    observed = {(str(row["dataset"]), int(row["horizon"])) for row in rows}
    missing = []
    for dataset, horizon in expected_pairs:
        if (dataset, horizon) not in observed:
            missing.append({"dataset": dataset, "horizon": horizon})
    return missing


def format_metric(values: list[float]) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return f"{values[0]:.4f}"
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.4f} +/- {std:.4f}"


def grouped_values(
    rows: list[dict[str, int | float | str | None]],
    dataset: str,
    horizon: int,
    metric: str,
) -> list[float]:
    values = []
    for row in rows:
        if row["dataset"] == dataset and int(row["horizon"]) == horizon:
            value = row.get(metric)
            if isinstance(value, (int, float)):
                values.append(float(value))
    return values


def write_long_csv(
    rows: list[dict[str, int | float | str | None]],
    output_path: Path,
    metrics: list[str],
) -> None:
    fieldnames = [
        "dataset",
        "horizon",
        "seed",
        "context_length",
        "prediction_length",
        *metrics,
        "result_dir",
    ]
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (str(item["dataset"]), int(item["horizon"]), int(item["seed"]))):
            writer.writerow(row)


def write_missing_csv(missing: list[dict[str, int | str]], output_path: Path) -> None:
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "horizon"])
        writer.writeheader()
        writer.writerows(missing)


def write_metric_pivots(
    rows: list[dict[str, int | float | str | None]],
    output_dir: Path,
    datasets: list[str],
    horizons: list[int],
    metrics: list[str],
    expected_pairs: list[tuple[str, int]] | None = None,
) -> None:
    for metric in metrics:
        metric_name = metric.replace("test_", "").replace("-", "_").lower()
        output_path = output_dir / f"specvae_summary_{metric_name}.csv"
        with output_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            if expected_pairs is not None:
                writer.writerow(["dataset", "horizon", metric_name])
                for dataset, horizon in expected_pairs:
                    writer.writerow(
                        [
                            dataset,
                            horizon,
                            format_metric(grouped_values(rows, dataset, horizon, metric)),
                        ]
                    )
            else:
                writer.writerow(["dataset", *[f"h{horizon}" for horizon in horizons]])
                for dataset in datasets:
                    writer.writerow(
                        [
                            dataset,
                            *[
                                format_metric(grouped_values(rows, dataset, horizon, metric))
                                for horizon in horizons
                            ],
                        ]
                    )


def write_markdown_table(
    rows: list[dict[str, int | float | str | None]],
    output_path: Path,
    datasets: list[str],
    horizons: list[int],
    metrics: list[str],
    expected_pairs: list[tuple[str, int]] | None = None,
) -> None:
    headers = ["Dataset", "Horizon", *[metric.replace("test_", "") for metric in metrics]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    if expected_pairs is None:
        expected_pairs = [(dataset, horizon) for dataset in datasets for horizon in horizons]
    for dataset, horizon in expected_pairs:
        values = [
            format_metric(grouped_values(rows, dataset, horizon, metric))
            for metric in metrics
        ]
        lines.append("| " + " | ".join([dataset, str(horizon), *values]) + " |")
    output_path.write_text("\n".join(lines) + "\n")


def write_outputs(
    rows: list[dict[str, int | float | str | None]],
    output_dir: str | Path,
    datasets: list[str],
    horizons: list[int],
    metrics: list[str],
    expected_pairs: list[tuple[str, int]] | None = None,
) -> list[dict[str, int | str]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_long_csv(rows, output_dir / "specvae_all_metrics_long.csv", metrics)
    write_metric_pivots(rows, output_dir, datasets, horizons, metrics, expected_pairs=expected_pairs)
    write_markdown_table(
        rows,
        output_dir / "specvae_paper_table.md",
        datasets,
        horizons,
        metrics,
        expected_pairs=expected_pairs,
    )
    if expected_pairs is None:
        missing = find_missing_pairs(rows, datasets, horizons)
    else:
        missing = find_missing_expected_pairs(rows, expected_pairs)
    write_missing_csv(missing, output_dir / "specvae_missing_runs.csv")
    return missing


def split_csv_arg(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_expected_pairs(value: str) -> list[tuple[str, int]]:
    pairs = []
    for item in split_csv_arg(value):
        dataset, sep, horizon = item.partition(":")
        if not sep:
            raise ValueError(f"Expected DATASET:HORIZON pair, got {item!r}")
        pairs.append((dataset, int(horizon)))
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default="./results_specvae_ltsf_all")
    parser.add_argument("--output-dir", default="./results_specvae_ltsf_all/summary")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--horizons", default=",".join(str(item) for item in DEFAULT_HORIZONS))
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--expected-pairs", default="")
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    datasets = split_csv_arg(args.datasets)
    horizons = [int(item) for item in split_csv_arg(args.horizons)]
    metrics = split_csv_arg(args.metrics)
    expected_pairs = parse_expected_pairs(args.expected_pairs) if args.expected_pairs else None
    rows = collect_results(args.results_root)
    missing = write_outputs(rows, args.output_dir, datasets, horizons, metrics, expected_pairs=expected_pairs)
    print(f"Collected {len(rows)} horizon result rows from {args.results_root}")
    print(f"Wrote summary files to {args.output_dir}")
    if missing:
        print(f"Missing {len(missing)} dataset/horizon pairs; see specvae_missing_runs.csv")
        return 2 if args.require_complete else 0
    print("All requested dataset/horizon pairs are present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
