#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-${ROOT_DIR}/configs/SpecVAE.yaml}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/datasets}"
RESULTS_ROOT="${RESULTS_ROOT:-${ROOT_DIR}/results/specvae_ltsf}"
RUN_TAG="${RUN_TAG:-run_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/specvae_ltsf/${RUN_TAG}}"
COLLECT_SCRIPT="${COLLECT_SCRIPT:-${SCRIPT_DIR}/collect_specvae_results.py}"

DATASETS="${DATASETS:-etth1 etth2 ettm1 ettm2 electricity_ltsf exchange_ltsf illness_ltsf solar_ltsf traffic_ltsf}"
SEEDS="${SEEDS:-1}"
GPU_IDS="${GPU_IDS:-0}"
MAX_PARALLEL="${MAX_PARALLEL:-}"

CTX_LEN="${CTX_LEN:-168}"
DEFAULT_PRED_LEN="${DEFAULT_PRED_LEN:-192}"
ILI_PRED_LEN="${ILI_PRED_LEN:-36}"
MAX_EPOCHS="${MAX_EPOCHS:-10}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-8}"
LIMIT_TRAIN_BATCHES="${LIMIT_TRAIN_BATCHES:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-}"
LIMIT_TEST_BATCHES="${LIMIT_TEST_BATCHES:-}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_MISSING="${SKIP_MISSING:-0}"
COLLECT_AFTER="${COLLECT_AFTER:-1}"

read -r -a DATASET_LIST <<< "${DATASETS}"
read -r -a SEED_LIST <<< "${SEEDS}"
read -r -a GPU_LIST <<< "${GPU_IDS}"

if [[ -z "${MAX_PARALLEL}" ]]; then
  MAX_PARALLEL="${#GPU_LIST[@]}"
fi

dataset_file() {
  case "$1" in
    etth1) echo "ETT-small/ETTh1.csv" ;;
    etth2) echo "ETT-small/ETTh2.csv" ;;
    ettm1) echo "ETT-small/ETTm1.csv" ;;
    ettm2) echo "ETT-small/ETTm2.csv" ;;
    electricity_ltsf) echo "electricity/electricity.csv" ;;
    exchange_ltsf) echo "exchange_rate/exchange_rate.csv" ;;
    illness_ltsf) echo "illness/national_illness.csv" ;;
    solar_ltsf) echo "solar_AL/solar_AL.txt" ;;
    traffic_ltsf) echo "traffic/traffic.csv" ;;
    *) return 1 ;;
  esac
}

prediction_length() {
  case "$1" in
    illness_ltsf) echo "${ILI_PRED_LEN}" ;;
    *) echo "${DEFAULT_PRED_LEN}" ;;
  esac
}

join_csv() {
  local IFS=,
  echo "$*"
}

expected_pair_arg() {
  local pairs=()
  local dataset horizon
  for dataset in "${DATASET_LIST[@]}"; do
    horizon="$(prediction_length "${dataset}")"
    pairs+=("${dataset}:${horizon}")
  done
  join_csv "${pairs[@]}"
}

dataset_available() {
  local rel
  rel="$(dataset_file "$1")"
  [[ -f "${DATA_DIR}/${rel}" ]]
}

check_datasets() {
  local missing=()
  local dataset rel
  for dataset in "${DATASET_LIST[@]}"; do
    rel="$(dataset_file "${dataset}")"
    if [[ ! -f "${DATA_DIR}/${rel}" ]]; then
      missing+=("${dataset}:${DATA_DIR}/${rel}")
    fi
  done

  if [[ "${#missing[@]}" -gt 0 ]]; then
    printf '[data] missing required dataset files:\n' >&2
    printf '  %s\n' "${missing[@]}" >&2
    if [[ "${SKIP_MISSING}" != "1" ]]; then
      printf '[data] set SKIP_MISSING=1 to run available datasets only.\n' >&2
      exit 2
    fi
  fi
}

run_one() {
  local dataset="$1"
  local seed="$2"
  local gpu="$3"
  local horizon
  horizon="$(prediction_length "${dataset}")"
  local job_root="${RESULTS_ROOT}/${RUN_TAG}/${dataset}/pred_${horizon}/seed_${seed}"
  local log_file="${LOG_DIR}/${dataset}_h${horizon}_seed${seed}_gpu${gpu}.log"
  local extra_args=()

  mkdir -p "${job_root}" "${LOG_DIR}"

  if [[ -n "${LIMIT_VAL_BATCHES}" ]]; then
    extra_args+=(--trainer.limit_val_batches "${LIMIT_VAL_BATCHES}")
  fi
  if [[ -n "${LIMIT_TEST_BATCHES}" ]]; then
    extra_args+=(--trainer.limit_test_batches "${LIMIT_TEST_BATCHES}")
  fi

  echo "[run] dataset=${dataset} horizon=${horizon} seed=${seed} gpu=${gpu} log=${log_file}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%s PYTHONPATH=%q %q %q --config %q ...\n' \
      "${gpu}" "${PYTHONPATH:-.}:${ROOT_DIR}/method" "${PYTHON_BIN}" "${ROOT_DIR}/runner/run.py" "${CONFIG}"
    return 0
  fi

  (
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export PYTHONPATH="${PYTHONPATH:-.}:${ROOT_DIR}/method"

    "${PYTHON_BIN}" "${ROOT_DIR}/runner/run.py" \
      --config "${CONFIG}" \
      --seed_everything "${seed}" \
      --data.data_manager.init_args.path "${DATA_DIR}" \
      --data.data_manager.init_args.dataset "${dataset}" \
      --data.data_manager.init_args.split_val true \
      --data.data_manager.init_args.context_length "${CTX_LEN}" \
      --data.data_manager.init_args.prediction_length "${horizon}" \
      --trainer.default_root_dir "${job_root}" \
      --trainer.accelerator gpu \
      --trainer.devices 1 \
      --trainer.max_epochs "${MAX_EPOCHS}" \
      --early_stopping_patience "${EARLY_STOPPING_PATIENCE}" \
      --trainer.limit_train_batches "${LIMIT_TRAIN_BATCHES}" \
      --data.batch_size "${BATCH_SIZE}" \
      --data.test_batch_size "${TEST_BATCH_SIZE}" \
      --data.num_workers "${NUM_WORKERS}" \
      --model.num_samples "${NUM_SAMPLES}" \
      "${extra_args[@]}"
  ) >"${log_file}" 2>&1
}

check_datasets

mkdir -p "${RESULTS_ROOT}/${RUN_TAG}" "${LOG_DIR}"
echo "[run] tag=${RUN_TAG}"
echo "[run] datasets=${DATASETS}"
echo "[run] seeds=${SEEDS}"
echo "[run] gpu_ids=${GPU_IDS} max_parallel=${MAX_PARALLEL}"

running=0
failed=0
job_index=0

for dataset in "${DATASET_LIST[@]}"; do
  if ! dataset_available "${dataset}"; then
    echo "[skip] dataset=${dataset} missing data"
    continue
  fi
  for seed in "${SEED_LIST[@]}"; do
    while (( running >= MAX_PARALLEL )); do
      if ! wait -n; then
        failed=1
      fi
      running=$((running - 1))
    done

    gpu="${GPU_LIST[$((job_index % ${#GPU_LIST[@]}))]}"
    run_one "${dataset}" "${seed}" "${gpu}" &
    running=$((running + 1))
    job_index=$((job_index + 1))
  done
done

while (( running > 0 )); do
  if ! wait -n; then
    failed=1
  fi
  running=$((running - 1))
done

summary_dir="${RESULTS_ROOT}/${RUN_TAG}/summary"
if [[ "${COLLECT_AFTER}" == "1" && "${DRY_RUN}" != "1" ]]; then
  "${PYTHON_BIN}" "${COLLECT_SCRIPT}" \
    --results-root "${RESULTS_ROOT}/${RUN_TAG}" \
    --output-dir "${summary_dir}" \
    --datasets "$(join_csv "${DATASET_LIST[@]}")" \
    --expected-pairs "$(expected_pair_arg)"
  echo "[summary] ${summary_dir}/specvae_paper_table.md"
  echo "[summary] ${summary_dir}/specvae_all_metrics_long.csv"
fi

if [[ "${failed}" -ne 0 ]]; then
  echo "[run] one or more jobs failed; inspect ${LOG_DIR}" >&2
  exit 1
fi

echo "[run] finished successfully"
