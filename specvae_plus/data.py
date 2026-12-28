"""Benchmark presets, train-only scaling and non-overlapping evaluation targets."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Preset:
    path: str
    channels: int
    patch: int
    lr: float
    batch: int = 16
    horizon: int = 192


PRESETS = {
    "ETTh1": Preset("ETT-small/ETTh1.csv", 7, 8, 5e-5),
    "ETTh2": Preset("ETT-small/ETTh2.csv", 7, 24, 2e-4),
    "ETTm1": Preset("ETT-small/ETTm1.csv", 7, 24, 5e-5),
    "ETTm2": Preset("ETT-small/ETTm2.csv", 7, 16, 5e-5),
    "ECL": Preset("electricity/electricity.csv", 321, 8, 5e-5),
    "EXG": Preset("exchange_rate/exchange_rate.csv", 8, 8, 1e-4),
    "ILI": Preset("illness/national_illness.csv", 7, 8, 2e-4, horizon=36),
    "Solar": Preset("solar_AL/solar_AL.txt", 137, 8, 1e-4),
    "Traffic": Preset("traffic/traffic.csv", 862, 16, 5e-5, batch=4),
}


@dataclass
class Splits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def verify(self, name):
        """Compare the actual standardized inputs with the benchmark run records."""
        expected = json.loads(Path(__file__).with_name("splits.json").read_text())[name]
        for split, digest in expected.items():
            values = getattr(self, split)
            if hashlib.sha256(values.tobytes()).hexdigest() != digest:
                raise ValueError(
                    f"{name} {split} differs from the reference data. Check file version, dates, column order and precision."
                )


def split_series(values, name):
    """Training is a [T,C] series. Each held-out row contains history and target."""
    preset = PRESETS[name]
    if values.ndim != 2 or values.shape[1] != preset.channels or not np.isfinite(values).all():
        raise ValueError(f"Expected {preset.channels} finite channels for {name}")
    length = 168
    horizon = preset.horizon
    if name.startswith("ETT"):
        month = 30 * 24 * (4 if name.startswith("ETTm") else 1)
        end_train, end_val, end_test = 12 * month, 16 * month, 20 * month
    else:
        end_train = int(0.7 * len(values))
        end_val, end_test = len(values) - int(0.2 * len(values)), len(values)
    if (
        end_test > len(values)
        or end_train < length + 2 * horizon
        or min(end_val - end_train, end_test - end_val) < horizon
    ):
        raise ValueError(f"Too few observations for the {name} split")
    train = values[:end_train]
    mean, std = train.mean(0), train.std(0)
    std = np.where(std == 0, 1.0, std)
    z = ((values[:end_test] - mean) / std).astype(np.float32)

    def windows(start, stop):
        return np.stack(
            [
                z[i - length : i + horizon]
                for i in range(start, stop - horizon + 1, length + horizon)
            ]
        )

    return Splits(
        z[:end_train],
        windows(end_train, end_val),
        windows(end_val, end_test),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def load_data(name, data_dir):
    """Read the files from the same dataset directory as the conference launcher."""
    file = Path(data_dir) / PRESETS[name].path
    if name == "Solar":
        frame = pd.read_csv(file, header=None)
    else:
        frame = pd.read_csv(file)
        if name == "EXG":
            # Some distributions sort dates lexically (Jan 10 before Jan 2).
            dates = pd.to_datetime(frame.iloc[:, 0])
            frame = frame.iloc[dates.argsort()]
        frame = frame.iloc[:, 1:]
        if name.startswith("ETT"):
            frame = frame[["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]]
    return split_series(frame.to_numpy(dtype=np.float64), name)
