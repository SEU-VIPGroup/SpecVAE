# Reproducibility Notes

## Method Files

SpecVAE adds two files to the host ProbTS/K2VAE-style framework:

- `probts/model/nn/prob/k2VAE/SpecVAE_nn.py`
- `probts/model/forecaster/prob_forecaster/SpecVAE_Forecaster.py`

The model implements learnable soft spectral decomposition, band-wise latent dynamics, cross-band coupling, and an all-band spectral location-scale decoder.

## Main Benchmark Setting

The provided scripts reproduce the main long-horizon setting:

- input length: 168
- prediction length: 192 for all datasets except ILI
- ILI prediction length: 36
- default epochs in this artifact: 10
- checkpoint selection: validation CRPS through the host framework
- number of test samples: 100
- default seed: 1

All settings can be overridden through environment variables in `scripts/run_all_ltsf.sh`.

## Running A Single Dataset

```bash
DATA_DIR=/path/to/datasets \
PYTHONPATH=/path/to/host/framework \
PYTHON_BIN=python \
scripts/run_etth1_quick.sh
```

## Running All Datasets

```bash
DATA_DIR=/path/to/datasets \
PYTHONPATH=/path/to/host/framework \
PYTHON_BIN=python \
GPU_IDS="0 1 2 3" \
scripts/run_all_ltsf.sh
```

To run a subset:

```bash
DATASETS="etth1 solar_ltsf" scripts/run_all_ltsf.sh
```

To change seeds:

```bash
SEEDS="1 2 3" scripts/run_all_ltsf.sh
```

## Collecting Results

The batch launcher calls `scripts/collect_specvae_results.py` automatically. To rerun aggregation:

```bash
python scripts/collect_specvae_results.py \
  --results-root ./results/specvae_ltsf/<run_tag> \
  --output-dir ./results/specvae_ltsf/<run_tag>/summary
```

The summary directory contains a long CSV, per-metric pivot CSV files, a Markdown table, and a missing-run report.

For the main paper setting, the launcher calls the collector with `--expected-pairs`, which avoids reporting ILI at horizon 192 or the other datasets at horizon 36.
