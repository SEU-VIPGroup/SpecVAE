# SpecVAE+

SpecVAE+ extends [SpecVAE](../README.md#specvae-aaai-27) with spectral continuation and residual dependence modeling for probabilistic time series forecasting. It produces an ensemble of future paths for a multivariate history.

## Quick start

Run the commands below from the **repository root**. Use Python 3.10+ and a PyTorch build for your CPU or CUDA device. The standalone implementation uses the existing [SpecVAE backbone](../method/probts/model/nn/prob/k2VAE/SpecVAE_nn.py) with local RevIN and MLP layers. The conference installer continues to use the corresponding layers from [K²VAE](https://github.com/decisionintelligence/K2VAE).

```bash
python -m pip install -r specvae_plus/requirements.txt
python -m specvae_plus --help
python -m pip install pytest
python -m pytest -q tests/test_specvae_plus.py
```

The tests include a small training and inference example with synthetic data. For a benchmark run, place the files below under `datasets/` or pass the directory containing them with `--data-dir`.

```bash
python -m specvae_plus --dataset ILI --data-dir datasets --seed 1 --device cpu
python -m specvae_plus --dataset ILI --data-dir datasets \
  --evaluate results/specvae_plus/ILI/seed_1/predictor.pt --device cpu
```

The first command trains, selects a checkpoint, fits any eligible calibration maps and evaluates the resulting predictor. The second command reloads it and repeats evaluation using the stored seed. Each run creates two files under `results/specvae_plus/<dataset>/seed_<seed>/`.

- `predictor.pt` contains model weights, period, training statistics, calibration buffers and the validation decision.
- `results.json` records epoch losses, paired validation CRPS, the selected policy and test scores.

Choose another `--output` directory for a new run with the same dataset and seed. The CLI uses CUDA when available. Use `--eager` to disable CUDA graph capture or `--device cpu` for CPU execution. The original experiments used GPUs. Scores can differ across hardware, software versions and random seeds.

## Benchmark data

| Dataset | File relative to the data directory | Channels | Horizon | Patch | Learning rate | Batch | Train / val / test windows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ETTh1 | `ETT-small/ETTh1.csv` | 7 | 192 | 8 | 0.00005 | 16 | 8281 / 8 / 8 |
| ETTh2 | `ETT-small/ETTh2.csv` | 7 | 192 | 24 | 0.00020 | 16 | 8281 / 8 / 8 |
| ETTm1 | `ETT-small/ETTm1.csv` | 7 | 192 | 24 | 0.00005 | 16 | 34201 / 32 / 32 |
| ETTm2 | `ETT-small/ETTm2.csv` | 7 | 192 | 16 | 0.00005 | 16 | 34201 / 32 / 32 |
| ECL | `electricity/electricity.csv` | 321 | 192 | 8 | 0.00005 | 16 | 18053 / 7 / 15 |
| EXG | `exchange_rate/exchange_rate.csv` | 8 | 192 | 8 | 0.00010 | 16 | 4952 / 2 / 4 |
| ILI | `illness/national_illness.csv` | 7 | 36 | 8 | 0.00020 | 16 | 473 / 1 / 1 |
| Solar | `solar_AL/solar_AL.txt` | 137 | 192 | 8 | 0.00010 | 16 | 36433 / 15 / 29 |
| Traffic | `traffic/traffic.csv` | 862 | 192 | 16 | 0.00005 | 4 | 11921 / 5 / 10 |

Use the same public benchmark files as the conference release. CSVs have a header and a timestamp in the first column. Solar is a comma-separated numeric file without a header. The [loader](data.py) restores the benchmark ETT channel order and sorts EXG by date. Add `--verify-data` to compare every standardized split with the [reference checksums](splits.json) before training. Differences in channel order, file precision or split boundaries can change these checksums.

To run the nine datasets with seeds 1, 2 and 3 in a fresh output directory, use

```bash
DATA_DIR=/path/to/datasets OUTPUT_DIR=results/plus_grid bash scripts/run_specvae_plus.sh
```

Each run uses a 168-step context. ETT uses 12, 4 and 4 consecutive 30-day months. Other datasets use the first 70% for training and the last 20% for testing, rounding both down. The remainder forms the validation split. Training windows advance by one step. Validation and test targets start at their respective split boundaries and advance by the context plus the forecast horizon. Incomplete targets are discarded. On ILI the validation target covers weeks 677–712 and the test target covers weeks 774–809.

## Forecasting from a checkpoint

```python
import pandas as pd
import torch
from specvae_plus import Predictor

model = Predictor.load("results/specvae_plus/ILI/seed_1/predictor.pt")
values = pd.read_csv("datasets/illness/national_illness.csv").iloc[:, 1:]
history = values.to_numpy(dtype="float32")[-168:][None]
paths = model.predict(history, num_samples=100)  # [1, 100, 36, 7]
mean = paths.mean(dim=1)
lower, upper = paths.quantile(torch.tensor([0.05, 0.95]), dim=1)
```

`predict` accepts raw histories of shape `[batch, context, channels]` in training channel order and returns paths in the original units. `sample` accepts standardized tensors on the model device and returns standardized paths. Its `force_base=True` option uses the saved backbone's original sampler. For the independently trained AAAI model, use the [conference workflow](../README.md#framework-setup).

## Method and evaluation

1. [Spectral continuation](spectral.py) estimates a common period from training data. Filtered cycles are aligned with the forecast horizon. Separate gates blend location and scale with the backbone predictions. When no period is found, the model uses a local level and a lead-dependent scale.
2. [Residual dependence](model.py) starts from the spectrum and channel correlation of training residuals. A learned, input-independent spectral correction shapes correlated noise while retaining unit marginal variance. CRPS on increments and block averages trains this correction. Separate losses supervise the continuation and conditional scale without updating the backbone.
3. [Training](training.py) uses Adam with weight decay 0.00001, a cosine schedule and 10 full epochs. Validation CRPS selects the epoch and can restore the original decoder. The learning rates above apply to the backbone. The spectral correction, continuation and conditional scale use 0.002, 0.005 and 0.002.
4. [Calibration](calibration.py) limits scale contraction using cycle count and phase coherence. [Selection](selection.py) fits conditional residual maps on training windows and chooses among eligible maps on validation data. Series with repeated lower boundaries can also receive a cross-fitted [rank adjustment](ranks.py). Test targets are used only for scoring.
5. [Evaluation](metrics.py) uses 100 paths and training-set standardization. It reports empirical CRPS, ten-bin QICE in percent, MAE and MSE. The last two use the ensemble mean. Compute each metric separately per seed before averaging.
