#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-30B-A3B-Instruct}"
export EXP_NAME="${EXP_NAME:-vision_deepresearch_30b_a3b_grpo}"
export DATASET_NAME="${DATASET_NAME:-Vision-DeepResearch-QA-30B}"

export NNODES="${NNODES:-1}"
export N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
export TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-96}"
export N_RESP_PER_PROMPT="${N_RESP_PER_PROMPT:-6}"
export TRAIN_PROMPT_MINI_BSZ="${TRAIN_PROMPT_MINI_BSZ:-96}"
export N_PARALLEL_TASKS="${N_PARALLEL_TASKS:-128}"
export N_PARALLEL_TOOLS="${N_PARALLEL_TOOLS:-512}"

export GEN_TP="${GEN_TP:-4}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-512}"
export TRAIN_TP="${TRAIN_TP:-4}"
export TRAIN_PP="${TRAIN_PP:-2}"
export TRAIN_EP="${TRAIN_EP:-8}"
export TRAIN_ETP="${TRAIN_ETP:-1}"
export TRAIN_CP="${TRAIN_CP:-4}"

export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-64000}"
export AGENT_MAX_LLM_CALLS="${AGENT_MAX_LLM_CALLS:-40}"
export AGENT_MAX_PROMPT_TOKENS="${AGENT_MAX_PROMPT_TOKENS:-64000}"
export AGENT_MAX_TURN_TOKENS="${AGENT_MAX_TURN_TOKENS:-4096}"
export AGENT_TIMEOUT_SECONDS="${AGENT_TIMEOUT_SECONDS:-2400}"
export AGENT_CONDENSER_MAX_TOOL_RESPONSES="${AGENT_CONDENSER_MAX_TOOL_RESPONSES:-18}"
export AGENT_CONDENSER_MIN_TOOL_RESPONSES="${AGENT_CONDENSER_MIN_TOOL_RESPONSES:-18}"
export AGENT_CONDENSER_MAX_IMAGES="${AGENT_CONDENSER_MAX_IMAGES:-18}"
export AGENT_CONDENSER_MIN_IMAGES="${AGENT_CONDENSER_MIN_IMAGES:-5}"

"${SCRIPT_DIR}/train_8b_grpo.sh" \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_aux_loss_coeff="${MOE_AUX_LOSS_COEFF:-0.01}" \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_z_loss_coeff="${MOE_Z_LOSS_COEFF:-0.001}" \
    "$@"
