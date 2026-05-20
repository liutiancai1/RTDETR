#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/rtdetr/rtdetr_r18vd_6x_neudet_dff_p3.yml}"
TEST_CONFIG="${TEST_CONFIG:-configs/rtdetr/rtdetr_r18vd_6x_neudet_dff_p3_test.yml}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

RUN_OUTPUT="${RUN_OUTPUT:-output/neudet811_dff_p3_seed${SEED}_run1}"
DETERMINISTIC="${DETERMINISTIC:-1}"
RUN_PREFLIGHT="${RUN_PREFLIGHT:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"
TEST_AFTER_TRAIN="${TEST_AFTER_TRAIN:-1}"
TEST_CHECKPOINT="${TEST_CHECKPOINT:-best.pth}"
TUNING="${TUNING:-}"

if [[ "${RUN_PREFLIGHT}" == "1" ]]; then
    echo "===== preflight: unit tests ====="
    "${PYTHON_BIN}" -m unittest tests.test_rtdetr_dff_neck
fi

if [[ "${PREFLIGHT_ONLY}" == "1" ]]; then
    echo "Preflight finished."
    exit 0
fi

if [[ -e "${RUN_OUTPUT}" ]]; then
    echo "Refuse to overwrite existing result: ${RUN_OUTPUT}"
    exit 1
fi

mkdir -p "${RUN_OUTPUT}"
train_log="${RUN_OUTPUT}/train.log"

cmd=("${PYTHON_BIN}" tools/train.py -c "${CONFIG}" --output-dir "${RUN_OUTPUT}" --seed "${SEED}")

if [[ "${DETERMINISTIC}" == "1" ]]; then
    cmd+=(--deterministic)
fi

if [[ -n "${TUNING}" ]]; then
    cmd+=(-t "${TUNING}")
fi

echo "===== dff-p3 seed${SEED} train start =====" | tee "${train_log}"
echo "CUDA_VISIBLE_DEVICES=${GPU} PYTHONHASHSEED=${SEED} ${cmd[*]}" | tee -a "${train_log}"

CUDA_VISIBLE_DEVICES="${GPU}" PYTHONHASHSEED="${SEED}" "${cmd[@]}" 2>&1 | tee -a "${train_log}"

if [[ ! -f "${RUN_OUTPUT}/${TEST_CHECKPOINT}" ]]; then
    echo "Training finished but ${RUN_OUTPUT}/${TEST_CHECKPOINT} was not created." | tee -a "${train_log}"
    exit 1
fi

echo "===== dff-p3 seed${SEED} train done: ${RUN_OUTPUT} =====" | tee -a "${train_log}"

if [[ "${TEST_AFTER_TRAIN}" == "1" ]]; then
    test_checkpoint="${RUN_OUTPUT}/${TEST_CHECKPOINT}"
    test_output="${RUN_OUTPUT}/test"
    test_log="${RUN_OUTPUT}/test.log"

    if [[ -e "${test_output}" || -e "${test_log}" ]]; then
        echo "Refuse to overwrite existing test result: ${test_output} or ${test_log}"
        exit 1
    fi

    test_cmd=("${PYTHON_BIN}" tools/train.py -c "${TEST_CONFIG}" -r "${test_checkpoint}" --test-only --output-dir "${test_output}" --save-predictions --seed "${SEED}")

    if [[ "${DETERMINISTIC}" == "1" ]]; then
        test_cmd+=(--deterministic)
    fi

    echo "===== dff-p3 seed${SEED} test start =====" | tee "${test_log}"
    echo "CUDA_VISIBLE_DEVICES=${GPU} PYTHONHASHSEED=${SEED} ${test_cmd[*]}" | tee -a "${test_log}"

    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONHASHSEED="${SEED}" "${test_cmd[@]}" 2>&1 | tee -a "${test_log}"

    if [[ ! -f "${test_output}/eval.pth" ]]; then
        echo "Test finished but ${test_output}/eval.pth was not created." | tee -a "${test_log}"
        exit 1
    fi

    echo "===== dff-p3 seed${SEED} test done: ${test_output} =====" | tee -a "${test_log}"
fi
