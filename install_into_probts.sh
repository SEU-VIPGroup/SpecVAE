#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 /path/to/probts_or_k2vae_framework" >&2
  exit 2
fi

HOST_ROOT="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ ! -d "${HOST_ROOT}" ]]; then
  echo "Host root does not exist: ${HOST_ROOT}" >&2
  exit 2
fi

install_file() {
  local src="$1"
  local dst="$2"
  mkdir -p "$(dirname "${dst}")"
  cp "${SCRIPT_DIR}/${src}" "${dst}"
  echo "installed ${dst}"
}

install_file \
  "method/probts/model/nn/prob/k2VAE/SpecVAE_nn.py" \
  "${HOST_ROOT}/probts/model/nn/prob/k2VAE/SpecVAE_nn.py"

install_file \
  "method/probts/model/forecaster/prob_forecaster/SpecVAE_Forecaster.py" \
  "${HOST_ROOT}/probts/model/forecaster/prob_forecaster/SpecVAE_Forecaster.py"

mkdir -p "${HOST_ROOT}/config/specvae" "${HOST_ROOT}/scripts/specvae"
cp "${SCRIPT_DIR}/configs/SpecVAE.yaml" "${HOST_ROOT}/config/specvae/SpecVAE.yaml"
cp "${SCRIPT_DIR}/runner/run.py" "${HOST_ROOT}/run_specvae.py"
cp "${SCRIPT_DIR}/scripts/collect_specvae_results.py" "${HOST_ROOT}/scripts/specvae/collect_specvae_results.py"

echo "SpecVAE files installed. Set PYTHONPATH=${HOST_ROOT} before running."
