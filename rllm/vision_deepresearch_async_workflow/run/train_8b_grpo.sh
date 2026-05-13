#!/usr/bin/env bash
set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RLLM_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${RLLM_ROOT}/.." && pwd)"

export PYTHONPATH="${REPO_ROOT}/Megatron-LM:${REPO_ROOT}:${RLLM_ROOT}:${RLLM_ROOT}/verl:${RLLM_ROOT}/vision_deepresearch_async_workflow/shims:${REPO_ROOT}/mbridge:${PYTHONPATH:-}"

# Public tool providers. Set SERPER_API_KEY for web/image/scholar/visual search.
export SERPER_API_KEY="${SERPER_API_KEY:-}"
export JINA_API_KEY="${JINA_API_KEY:-}"
export VISUAL_SEARCH_GITHUB_TOKEN="${VISUAL_SEARCH_GITHUB_TOKEN:-${GITHUB_TOKEN:-}}"
export VISUAL_SEARCH_GITHUB_REPO="${VISUAL_SEARCH_GITHUB_REPO:-}"
export VISUAL_SEARCH_GITHUB_BRANCH="${VISUAL_SEARCH_GITHUB_BRANCH:-main}"
export VISUAL_SEARCH_GITHUB_UPLOAD_DIR="${VISUAL_SEARCH_GITHUB_UPLOAD_DIR:-img}"

export DEEPRESEARCH_ASYNC_SGLANG_STRING_STOP="${DEEPRESEARCH_ASYNC_SGLANG_STRING_STOP:-1}"
export DEEPRESEARCH_LLM_CALL_TIMEOUT_SECONDS="${DEEPRESEARCH_LLM_CALL_TIMEOUT_SECONDS:-600}"
export DEEPRESEARCH_LLM_ABORT_TIMEOUT_SECONDS="${DEEPRESEARCH_LLM_ABORT_TIMEOUT_SECONDS:-10}"
export DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS="${DEEPRESEARCH_TOOL_RESPONSE_MAX_CHARS:-24000}"
export PYTHON_CODE_MAX_CONCURRENCY="${PYTHON_CODE_MAX_CONCURRENCY:-4}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
export VLLM_ENGINE_ITERATION_TIMEOUT_S="${VLLM_ENGINE_ITERATION_TIMEOUT_S:-100000000000}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export VLLM_ALLREDUCE_USE_SYMM_MEM="${VLLM_ALLREDUCE_USE_SYMM_MEM:-0}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

rollout_mode="${ROLLOUT_MODE:-async}"
rollout_name="${ROLLOUT_NAME:-sglang}"
if [[ "${rollout_mode}" == "async" ]]; then
  return_raw_chat="True"
else
  return_raw_chat="False"
fi

dtype="${DTYPE:-bfloat16}"
adv_estimator="${ADV_ESTIMATOR:-rloo}"

kl_coef="${KL_COEF:-0.0}"
use_kl_loss="${USE_KL_LOSS:-False}"
kl_loss_coef="${KL_LOSS_COEF:-0.0}"
clip_ratio_high="${CLIP_RATIO_HIGH:-0.28}"

train_prompt_bsz="${TRAIN_PROMPT_BSZ:-96}"
n_resp_per_prompt="${N_RESP_PER_PROMPT:-6}"
train_prompt_mini_bsz="${TRAIN_PROMPT_MINI_BSZ:-96}"
n_parallel_tasks="${N_PARALLEL_TASKS:-128}"
n_parallel_tools="${N_PARALLEL_TOOLS:-512}"

max_prompt_length="${MAX_PROMPT_LENGTH:-4096}"
max_response_length="${MAX_RESPONSE_LENGTH:-64000}"
agent_max_llm_calls="${AGENT_MAX_LLM_CALLS:-40}"
agent_max_prompt_tokens="${AGENT_MAX_PROMPT_TOKENS:-64000}"
agent_max_turn_tokens="${AGENT_MAX_TURN_TOKENS:-4096}"
agent_timeout_seconds="${AGENT_TIMEOUT_SECONDS:-2400}"
agent_condenser_max_tool_responses="${AGENT_CONDENSER_MAX_TOOL_RESPONSES:-20}"
agent_condenser_min_tool_responses="${AGENT_CONDENSER_MIN_TOOL_RESPONSES:-12}"
agent_condenser_max_images="${AGENT_CONDENSER_MAX_IMAGES:-24}"
agent_condenser_min_images="${AGENT_CONDENSER_MIN_IMAGES:-8}"

use_dynamic_bsz="${USE_DYNAMIC_BSZ:-True}"
actor_ppo_max_token_len_per_gpu="${ACTOR_PPO_MAX_TOKEN_LEN_PER_GPU:-64000}"
infer_ppo_max_token_len_per_gpu="${INFER_PPO_MAX_TOKEN_LEN_PER_GPU:-64000}"

offload="${OFFLOAD:-True}"
gen_tp="${GEN_TP:-4}"
max_num_seqs="${MAX_NUM_SEQS:-512}"

train_tp="${TRAIN_TP:-2}"
train_pp="${TRAIN_PP:-2}"
train_ep="${TRAIN_EP:-1}"
train_etp="${TRAIN_ETP:-1}"
train_cp="${TRAIN_CP:-2}"

temperature="${TEMPERATURE:-0.7}"
top_p="${TOP_P:-1.0}"
top_k="${TOP_K:--1}"
val_top_p="${VAL_TOP_P:-0.95}"
loss_agg_mode="${LOSS_AGG_MODE:-seq-mean-token-sum}"

stepwise_advantage_enable="${STEPWISE_ADVANTAGE_ENABLE:-False}"
stepwise_advantage_mode="${STEPWISE_ADVANTAGE_MODE:-broadcast}"
stepwise_advantage_normalize_by_steps="${STEPWISE_ADVANTAGE_NORMALIZE_BY_STEPS:-True}"

NNODES="${NNODES:-1}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"
project_name="${PROJECT_NAME:-vision-deepresearch}"
exp_name="${EXP_NAME:-vision_deepresearch_8b_grpo}"
dataset_name="${DATASET_NAME:-Vision-DeepResearch-QA}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
CKPTS_DIR="${CKPTS_DIR:-outputs/checkpoints/${exp_name}}"
log_episodes="${LOG_EPISODES:-False}"
episode_log_dir="${EPISODE_LOG_DIR:-outputs/traces/${exp_name}}"
trainer_logger="${TRAINER_LOGGER:-'[\"console\",\"wandb\"]'}"

cd "${RLLM_ROOT}"

python3 -m vision_deepresearch_async_workflow.train_deepresearch_workflow_megatron \
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    data.train_batch_size=${train_prompt_bsz} \
    data.val_batch_size="${VAL_BATCH_SIZE:-512}" \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=${return_raw_chat} \
    data.dataset_name="${dataset_name}" \
    data.seed="${SEED:-3407}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.dtype=${dtype} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.max_num_seqs=${max_num_seqs} \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.disable_overlap_schedule=True \
    actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION:-0.65}" \
    actor_rollout_ref.rollout.enforce_eager="${ENFORCE_EAGER:-True}" \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.megatron.dtype=${dtype} \
    actor_rollout_ref.ref.megatron.param_offload=${offload} \
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${train_ep} \
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${train_etp} \
    actor_rollout_ref.ref.megatron.context_parallel_size=${train_cp} \
    actor_rollout_ref.ref.megatron.use_mbridge=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.megatron.dtype=${dtype} \
    actor_rollout_ref.actor.megatron.param_offload=${offload} \
    actor_rollout_ref.actor.megatron.optimizer_offload=${offload} \
    actor_rollout_ref.actor.megatron.grad_offload=${offload} \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${train_pp} \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${train_tp} \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${train_ep} \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${train_etp} \
    actor_rollout_ref.actor.megatron.context_parallel_size=${train_cp} \
    actor_rollout_ref.actor.megatron.use_mbridge=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len_per_gpu} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-2e-6}" \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=1 \
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.use_precision_aware_optimizer=True \
    +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=${offload} \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=True \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    algorithm.use_kl_in_reward=False \
    rllm.workflow.use_workflow=True \
    +rllm.workflow.workflow_args.max_llm_calls=${agent_max_llm_calls} \
    +rllm.workflow.workflow_args.max_prompt_tokens=${agent_max_prompt_tokens} \
    +rllm.workflow.workflow_args.max_turn_tokens=${agent_max_turn_tokens} \
    rllm.workflow.workflow_args.timeout=${agent_timeout_seconds} \
    +rllm.workflow.workflow_args.condenser_max_tool_responses=${agent_condenser_max_tool_responses} \
    +rllm.workflow.workflow_args.condenser_min_tool_responses=${agent_condenser_min_tool_responses} \
    +rllm.workflow.workflow_args.condenser_max_images=${agent_condenser_max_images} \
    +rllm.workflow.workflow_args.condenser_min_images=${agent_condenser_min_images} \
    rllm.workflow.n_parallel_tasks=${n_parallel_tasks} \
    rllm.workflow.n_parallel_tools=${n_parallel_tools} \
    rllm.compact_filtering.enable=True \
    rllm.compact_filtering.mask_unknown=True \
    rllm.compact_filtering.mask_error=True \
    rllm.rejection_sample.enable=False \
    rllm.rejection_sample.multiplier=1.0 \
    rllm.stepwise_advantage.enable=${stepwise_advantage_enable} \
    rllm.stepwise_advantage.mode=${stepwise_advantage_mode} \
    rllm.stepwise_advantage.normalize_by_steps=${stepwise_advantage_normalize_by_steps} \
    trainer.critic_warmup=0 \
    trainer.logger="${trainer_logger}" \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.log_episodes=${log_episodes} \
    trainer.episode_log_dir="${episode_log_dir}" \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE} \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq="${SAVE_FREQ:-1}" \
    trainer.test_freq="${TEST_FREQ:-100}" \
    trainer.total_epochs="${TOTAL_EPOCHS:-5}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    "$@"
