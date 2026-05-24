#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-configs/rtdetr/rtdetr_r18vd_6x_neudet.yml}"
TEST_CONFIG="${TEST_CONFIG:-configs/rtdetr/rtdetr_r18vd_6x_neudet_test.yml}"
SEED="${SEED:-42}"
REPEATS="${REPEATS:-3}"
GPU="${GPU:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
read -r -a python_cmd <<< "${PYTHON_BIN}"

RUN_ROOT="${RUN_ROOT:-output/neudet811_seed42_repeat}"
DETERMINISTIC="${DETERMINISTIC:-1}"
TEST_AFTER_TRAIN="${TEST_AFTER_TRAIN:-1}"
TEST_CHECKPOINT="${TEST_CHECKPOINT:-best.pth}"
TUNING="${TUNING:-}"

mkdir -p "${RUN_ROOT}"

for run_id in $(seq 1 "${REPEATS}"); do
    run_name="seed${SEED}_run${run_id}"
    run_output="${RUN_ROOT}/${run_name}"
    run_log="${run_output}/train.log"
    run_test_output="${run_output}/test"
    run_test_log="${run_output}/test.log"

    if [[ -e "${run_output}" ]]; then
        echo "Refuse to overwrite existing result: ${run_output}"
        exit 1
    fi

    mkdir -p "${run_output}"

    cmd=("${python_cmd[@]}" tools/train.py -c "${CONFIG}" --output-dir "${run_output}" --seed "${SEED}")

    if [[ "${DETERMINISTIC}" == "1" ]]; then
        cmd+=(--deterministic)
    fi

    if [[ -n "${TUNING}" ]]; then
        cmd+=(-t "${TUNING}")
    fi

    echo "===== ${run_name} start =====" | tee "${run_log}"
    echo "CUDA_VISIBLE_DEVICES=${GPU} PYTHONHASHSEED=${SEED} ${cmd[*]}" | tee -a "${run_log}"

    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONHASHSEED="${SEED}" "${cmd[@]}" 2>&1 | tee -a "${run_log}"

    if [[ ! -f "${run_output}/${TEST_CHECKPOINT}" ]]; then
        echo "Training finished but ${run_output}/${TEST_CHECKPOINT} was not created." | tee -a "${run_log}"
        exit 1
    fi

    echo "===== ${run_name} done: ${run_output} =====" | tee -a "${run_log}"

    if [[ "${TEST_AFTER_TRAIN}" == "1" ]]; then
        test_checkpoint="${run_output}/${TEST_CHECKPOINT}"

        if [[ ! -f "${test_checkpoint}" ]]; then
            echo "Refuse to test: checkpoint not found: ${test_checkpoint}" | tee "${run_test_log}"
            exit 1
        fi

        if [[ -e "${run_test_output}" || -e "${run_test_log}" ]]; then
            echo "Refuse to overwrite existing test result: ${run_test_output} or ${run_test_log}"
            exit 1
        fi

        test_cmd=("${python_cmd[@]}" tools/train.py -c "${TEST_CONFIG}" -r "${test_checkpoint}" --test-only --output-dir "${run_test_output}" --save-predictions --seed "${SEED}")

        if [[ "${DETERMINISTIC}" == "1" ]]; then
            test_cmd+=(--deterministic)
        fi

        echo "===== ${run_name} test start =====" | tee "${run_test_log}"
        echo "CUDA_VISIBLE_DEVICES=${GPU} PYTHONHASHSEED=${SEED} ${test_cmd[*]}" | tee -a "${run_test_log}"

        CUDA_VISIBLE_DEVICES="${GPU}" PYTHONHASHSEED="${SEED}" "${test_cmd[@]}" 2>&1 | tee -a "${run_test_log}"

        if [[ ! -f "${run_test_output}/eval.pth" ]]; then
            echo "Test finished but ${run_test_output}/eval.pth was not created." | tee -a "${run_test_log}"
            exit 1
        fi

        echo "===== ${run_name} test done: ${run_test_output} =====" | tee -a "${run_test_log}"
    fi
done

echo "All ${REPEATS} runs finished. Outputs: ${RUN_ROOT}"
