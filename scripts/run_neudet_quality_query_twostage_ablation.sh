#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
read -r -a python_cmd <<< "${PYTHON_BIN}"
GPU="${GPU:-0}"
SEED="${SEED:-42}"
REPEATS="${REPEATS:-1}"
DETERMINISTIC="${DETERMINISTIC:-1}"
DATASET_ROOT="${DATASET_ROOT:-../NEU-DET-COCO-811}"
TEST_CHECKPOINT="${TEST_CHECKPOINT:-best.pth}"
BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-output}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "rtdetr" && "${PYTHON_BIN}" == "python" ]]; then
    echo "Warning: CONDA_DEFAULT_ENV is '${CONDA_DEFAULT_ENV:-unset}', expected 'rtdetr'."
    echo "Activate it first, or set PYTHON_BIN='conda run --no-capture-output -n rtdetr python'."
fi

run_experiment() {
    local name="$1"
    local train_config="$2"
    local test_config="$3"
    local run_root="${BASE_OUTPUT_ROOT}/${name}"

    if [[ -e "${run_root}" ]]; then
        echo "Refuse to overwrite existing result: ${run_root}"
        exit 1
    fi

    CONFIG="${train_config}" \
    TEST_CONFIG="${test_config}" \
    RUN_ROOT="${run_root}" \
    SEED="${SEED}" \
    REPEATS="${REPEATS}" \
    GPU="${GPU}" \
    PYTHON_BIN="${PYTHON_BIN}" \
    DETERMINISTIC="${DETERMINISTIC}" \
    TEST_AFTER_TRAIN=1 \
    TEST_CHECKPOINT="${TEST_CHECKPOINT}" \
    bash scripts/run_neudet_seed42_repeat.sh

    "${python_cmd[@]}" scripts/analyze_neudet_results.py \
        --run-root "${run_root}" \
        --dataset-root "${DATASET_ROOT}" \
        --output "${run_root}/analysis_summary.json" \
        2>&1 | tee "${run_root}/analysis.log"
}

run_experiment \
    "neudet811_quality_query_twostage_seed${SEED}_repeat" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query_twostage.yml" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query_twostage_test.yml"

run_experiment \
    "neudet811_texture_p3_quality_query_twostage_seed${SEED}_repeat" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query_twostage.yml" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query_twostage_test.yml"

