# SpecVAE and SpecVAE+

| Version | Method | Getting started |
| --- | --- | --- |
| SpecVAE (AAAI-27) | Three-band variational forecasting with frequency-aware location and scale | [Paper](paper/SpecVAE_AAAI2027.pdf) · [ProbTS setup](#framework-setup) |
| SpecVAE+ | Spectral continuation and residual dependence modeling | [Standalone PyTorch guide](specvae_plus/README.md) · [Model](specvae_plus/model.py) |

## SpecVAE+

SpecVAE+ reuses the SpecVAE backbone and adds phase-aligned continuation and correlated forecast errors. Run from the repository root with Python 3.10+ and the [benchmark files](specvae_plus/README.md#benchmark-data).

```bash
python -m pip install -r specvae_plus/requirements.txt
python -m specvae_plus --dataset ETTh1 --data-dir datasets --seed 1
```

The [SpecVAE+ guide](specvae_plus/README.md) covers training, calibration, checkpoint inference and the nine-dataset benchmark. The remaining sections describe the original conference release.

## SpecVAE (AAAI-27)

Implementation and supplementary material for **Beyond Temporal Heteroscedasticity: Frequency-Aware Uncertainty Dynamics for Probabilistic Time Series Forecasting** (AAAI-27 Main Track).

**Yijun Wang, Larysa Marchanka, Xiu-Shen Wei**

School of Computer Science and Engineering, Southeast University; Department of Fundamental and Applied Mathematics, Francisk Skorina Gomel State University.

Xiu-Shen Wei is also affiliated with the Key Laboratory of New Generation Artificial Intelligence Technology and Its Interdisciplinary Applications (Southeast University), Ministry of Education, Nanjing, China.

## Paper and supplementary material

[Read the camera-ready paper](paper/SpecVAE_AAAI2027.pdf) ([LaTeX source](paper/source)). The paper has 7 content pages and 9 pages including references. Its experiments report the main comparison, component ablations, synthetic frequency localization, alignment with residual spectra, qualitative ETTh1 prediction intervals, and efficiency.

The method diagram is available as a [vector PDF](paper/source/figs/main/SpecVAE_method_vector.pdf) with [editable TikZ source](paper/source/figs/main/SpecVAE_method_vector.tex). The introductory uncertainty illustration uses the same palette and has a [reproducible plotting script](paper/source/figs/main/plot_spectral_motivation.py).

[Read or download the technical appendix](supplementary/SpecVAE_Appendix.pdf) ([LaTeX source](supplementary/source)). Supplementary Material E contains the reconstruction-gradient derivation, idealized fixed-variance spectral analysis, and covariance aggregation analysis. Full auxiliary experiment tables and qualitative interval showcases remain in their corresponding appendix sections.

The Solar diagnostic figure can be regenerated from the archived data without rerunning inference:

```bash
python -m pip install matplotlib
python scripts/render_solar_profile.py --output solar_profile.pdf
```

Add `--distinguish-lines` to reproduce the solid-circle and dashed-triangle styles used in main-text Figure 3. Its CSV and diagnostic metadata are in [supplementary/figure-data](supplementary/figure-data).

## Framework setup

The implementation extends the ProbTS-based [K²VAE framework](https://github.com/decisionintelligence/K2VAE), which provides the data module, forecaster base class, RevIN, and MLP components. Use Python 3.10 and Bash 4.3 or newer for the batch launcher.

```bash
git clone https://github.com/decisionintelligence/K2VAE.git
git clone https://github.com/SEU-VIPGroup/SpecVAE.git
python -m pip install ./K2VAE
python -m pip install -r SpecVAE/requirements.txt
cd SpecVAE
bash install_into_probts.sh ../K2VAE
export PYTHONPATH="$(cd ../K2VAE && pwd)${PYTHONPATH:+:$PYTHONPATH}"
```

Follow the upstream framework's installation and dataset instructions for CUDA, optional dependencies, and data preparation.

## Package Layout

- `method/`: SpecVAE model and forecaster files to copy into the host forecasting framework.
- `configs/SpecVAE.yaml`: default LightningCLI configuration for SpecVAE.
- `runner/run.py`: training/evaluation entry point with validation checkpointing and optional early stopping.
- `scripts/run_etth1_quick.sh`: quick ETTh1 smoke run.
- `scripts/run_all_ltsf.sh`: batch launcher for the nine datasets used in the paper.
- `scripts/collect_specvae_results.py`: result aggregation utility.
- `tests/`: lightweight checks for result collection, CLI wiring, and SpecVAE components.
- `docs/`: reproduction notes.

## Installation Into a Host Framework

The original conference release is an adapter package. It requires the public ProbTS/K2VAE framework dependencies described above.

From this package root, install the method files into a host repository:

```bash
HOST_ROOT=/path/to/probts_or_k2vae_framework
./install_into_probts.sh "$HOST_ROOT"
```

Then run from either this package root with `PYTHONPATH` pointing to the host framework, or directly inside the host repository after copying `configs/`, `runner/`, and `scripts/`.

## Quick Start

Set the dataset directory and run an ETTh1 smoke experiment:

```bash
export DATA_DIR=/path/to/datasets
export PYTHONPATH=/path/to/probts_or_k2vae_framework
PYTHON_BIN=python scripts/run_etth1_quick.sh
```

Run the full benchmark grid:

```bash
export DATA_DIR=/path/to/datasets
export PYTHONPATH=/path/to/probts_or_k2vae_framework
PYTHON_BIN=python SEEDS="1 2 3" GPU_IDS="0 1 2 3" bash scripts/run_all_ltsf.sh
```

The default full script uses input length 168, prediction length 192, 10 epochs, validation-CRPS checkpoint selection, and 100 test samples. ILI uses horizon 36 by default.

## Datasets

The launcher expects the following relative paths under `DATA_DIR`:

- `ETT-small/ETTh1.csv`
- `ETT-small/ETTh2.csv`
- `ETT-small/ETTm1.csv`
- `ETT-small/ETTm2.csv`
- `electricity/electricity.csv`
- `exchange_rate/exchange_rate.csv`
- `illness/national_illness.csv`
- `solar_AL/solar_AL.txt`
- `traffic/traffic.csv`

Dataset aliases passed to the framework are:

`etth1 etth2 ettm1 ettm2 electricity_ltsf exchange_ltsf illness_ltsf solar_ltsf traffic_ltsf`.

## Verification

Basic package checks:

```bash
python -m py_compile $(find . -name '*.py')
python -m unittest discover -s tests -p 'test_collect_specvae_results.py'
python -m unittest discover -s tests -p 'test_early_stopping_wiring.py'
```

Run `python -m pytest -q tests` to check both versions locally. The bundled RevIN and MLP layers support standalone tests and SpecVAE+. The conference installer continues to use the host framework’s layers.

The full launcher passes dataset-specific expected pairs to the collector, so ILI is summarized at horizon 36 and the other datasets at horizon 192.

## Experimental settings

The launchers use `LIMIT_TRAIN_BATCHES=100` by default. Appendix F reports dataset-specific patch lengths, learning rates, and other settings. Adjust `CONFIG` or the configuration accordingly; a batch-launcher run uses the supplied configuration for all selected datasets.

## Acknowledgments

This work was supported by National Natural Science Foundation of China under Grant (62522602, 62272231), Basic Research Program of Jiangsu under Grant (BK20250073), the Fundamental Research Funds for the Central Universities (4009002401, 2242025K30024), and the Big Data Computing Center of Southeast University.

The implementation builds on the ProbTS-based K²VAE framework linked above.

## Contact

Yijun Wang: wang-yj@seu.edu.cn  
Xiu-Shen Wei (corresponding author): weixs@seu.edu.cn
