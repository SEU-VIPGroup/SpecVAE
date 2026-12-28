#!/usr/bin/env bash
# Run one process per dataset and seed. Extra arguments go to the training CLI.
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in ETTh1 ETTh2 ETTm1 ETTm2 ECL EXG ILI Solar Traffic; do
  for seed in 1 2 3; do
    "${PYTHON_BIN:-python}" -m specvae_plus --data-dir "${DATA_DIR:-datasets}" \
      --output "${OUTPUT_DIR:-results/specvae_plus}" --dataset "$dataset" --seed "$seed" "$@"
  done
done
