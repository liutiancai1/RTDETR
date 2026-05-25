#!/usr/bin/env bash
set -euo pipefail

# Run this script after:
#   conda activate rtdetr
PYTHON_BIN="${PYTHON_BIN:-python}"
GPU="${GPU:-0}"
SEED="${SEED:-42}"
REPEATS="${REPEATS:-1}"
DETERMINISTIC="${DETERMINISTIC:-1}"
DATASET_ROOT="${DATASET_ROOT:-../NEU-DET-COCO-811}"
TEST_CHECKPOINT="${TEST_CHECKPOINT:-best.pth}"
BASE_OUTPUT_ROOT="${BASE_OUTPUT_ROOT:-output}"

if ! "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
    echo "Python environment check failed. Run this first: conda activate rtdetr"
    exit 1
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

    "${PYTHON_BIN}" scripts/analyze_neudet_results.py \
        --run-root "${run_root}" \
        --dataset-root "${DATASET_ROOT}" \
        --output "${run_root}/analysis_summary.json" \
        2>&1 | tee "${run_root}/analysis.log"
}

run_experiment \
    "neudet811_texture_p3_quality_aux_seed${SEED}_repeat" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_aux.yml" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_aux_test.yml"

run_experiment \
    "neudet811_texture_p3_quality_rank_a025_seed${SEED}_repeat" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025.yml" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a025_test.yml"

run_experiment \
    "neudet811_texture_p3_quality_rank_a05_seed${SEED}_repeat" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05.yml" \
    "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_rank_a05_test.yml"
