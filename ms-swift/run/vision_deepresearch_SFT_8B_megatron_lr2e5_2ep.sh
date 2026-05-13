#!/usr/bin/env bash
set -euo pipefail

export LOGGING_LEVEL_NVTE="${LOGGING_LEVEL_NVTE:-WARNING}"
export NVTE_LOG_LEVEL="${NVTE_LOG_LEVEL:-warning}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"

export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export WORLD_SIZE="${WORLD_SIZE:-$((NNODES * NPROC_PER_NODE))}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
DATASET_PATH="${DATASET_PATH:-data/sft/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/Qwen3-VL-8B-Instruct-sft}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-outputs/tb_logs}"

echo "Distributed config: NNODES=${NNODES} NODE_RANK=${NODE_RANK} NPROC_PER_NODE=${NPROC_PER_NODE} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=${MASTER_PORT}"

megatron sft \
    --model "${MODEL_PATH}" \
    --load_safetensors true \
    --save_safetensors true \
    --dataset "${DATASET_PATH}" \
    --load_from_cache_file true \
    --tensor_model_parallel_size "${TENSOR_MODEL_PARALLEL_SIZE:-4}" \
    --micro_batch_size "${MICRO_BATCH_SIZE:-1}" \
    --global_batch_size "${GLOBAL_BATCH_SIZE:-64}" \
    --recompute_granularity full \
    --recompute_method uniform \
    --recompute_num_layers 1 \
    --max_epochs "${MAX_EPOCHS:-2}" \
    --finetune true \
    --cross_entropy_loss_fusion true \
    --lr "${LR:-2e-5}" \
    --lr_warmup_fraction "${LR_WARMUP_FRACTION:-0.05}" \
    --min_lr "${MIN_LR:-5e-7}" \
    --save "${OUTPUT_DIR}" \
    --eval_interval "${EVAL_INTERVAL:-50000000}" \
    --save_strategy epoch \
    --max_length "${MAX_LENGTH:-64000}" \
    --packing false \
    --num_workers "${NUM_WORKERS:-8}" \
    --dataset_num_proc "${DATASET_NUM_PROC:-128}" \
    --no_save_optim true \
    --no_save_rng true \
    --sequence_parallel true \
    --context_parallel_size "${CONTEXT_PARALLEL_SIZE:-1}" \
    --attention_backend flash \
    --report_to "${REPORT_TO:-none}" \
    --tensorboard_dir "${TENSORBOARD_DIR}"
