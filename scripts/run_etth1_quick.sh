#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG="${CONFIG:-${ROOT_DIR}/configs/SpecVAE.yaml}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/datasets}"
RESULTS_ROOT="${RESULTS_ROOT:-${ROOT_DIR}/results/specvae_etth1_quick}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-1}"

CTX_LEN="${CTX_LEN:-168}"
PRED_LEN="${PRED_LEN:-192}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-8}"
LIMIT_TRAIN_BATCHES="${LIMIT_TRAIN_BATCHES:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${PYTHONPATH:-.}:${ROOT_DIR}/method"

"${PYTHON_BIN}" "${ROOT_DIR}/runner/run.py" \
  --config "${CONFIG}" \
  --seed_everything "${SEED}" \
  --data.data_manager.init_args.path "${DATA_DIR}" \
  --data.data_manager.init_args.dataset etth1 \
  --data.data_manager.init_args.split_val true \
  --data.data_manager.init_args.context_length "${CTX_LEN}" \
  --data.data_manager.init_args.prediction_length "${PRED_LEN}" \
  --trainer.default_root_dir "${RESULTS_ROOT}" \
  --trainer.accelerator gpu \
  --trainer.devices 1 \
  --trainer.max_epochs "${MAX_EPOCHS}" \
  --early_stopping_patience "${EARLY_STOPPING_PATIENCE}" \
  --trainer.limit_train_batches "${LIMIT_TRAIN_BATCHES}" \
  --data.batch_size "${BATCH_SIZE}" \
  --data.test_batch_size "${TEST_BATCH_SIZE}" \
  --data.num_workers "${NUM_WORKERS}" \
  --model.num_samples "${NUM_SAMPLES}"
