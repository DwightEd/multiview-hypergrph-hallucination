#!/bin/bash
# Usage:
#   bash run_MVHTR_layer.sh
#
# Edit the CONFIGS array and NUM_RUNS to control experiments.

# Number of times to repeat each config (different seeds)
NUM_RUNS=3

# Each config: "model_name dataset_name layers proj_dim train_ratio train_batch_size train_epochs"
# layers: "all" or comma-separated, e.g. "0,8,16,24,31"
CONFIGS=(
    "Llama-3.1-8B nq_open 0,8,16,24,31 1024 0.75 64 100"
    "Llama-3.1-8B tydiqa 0,8,16,24,31 1024 0.75 64 100"
)

# ============================================================

total=${#CONFIGS[@]}
exp_id=0

for config in "${CONFIGS[@]}"; do
    read -r model_name dataset_name layers proj_dim train_ratio train_batch_size train_epochs <<< "$config"

    for run in $(seq 1 $NUM_RUNS); do
        exp_id=$((exp_id + 1))
        seed=$((41 + run))

        echo "============================================================"
        echo "[${exp_id}/$((total * NUM_RUNS))] model=${model_name} dataset=${dataset_name}"
        echo "  layers=${layers} proj_dim=${proj_dim}"
        echo "  train_ratio=${train_ratio} batch=${train_batch_size} epochs=${train_epochs}"
        echo "  run=${run}/${NUM_RUNS} seed=${seed}"
        echo "============================================================"

        python run_MVHTR_layer.py \
            --model_name "${model_name}" \
            --dataset_name "${dataset_name}" \
            --layers "${layers}" \
            --proj_dim "${proj_dim}" \
            --train_ratio "${train_ratio}" \
            --train_batch_size "${train_batch_size}" \
            --train_epochs "${train_epochs}" \
            --train_step_log 10 \
            --seeds "${seed}"

        echo ""
    done
done

echo "All experiments done. Total: $((total * NUM_RUNS)) runs."
