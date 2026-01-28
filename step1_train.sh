#!/usr/bin/env bash
set -euo pipefail

# Root directory of this repo
ROOT_DIR="/path/to/WSDM-ToolCure/verl"
cd "$ROOT_DIR"

TRAIN_DATA_PATH="$ROOT_DIR/your_train_data_path.parquet"
VAL_DATA_PATH="$ROOT_DIR/your_val_data_path.parquet"
MODEL_PATH="$ROOT_DIR/your_base_or_merged_model_path"
CKPT_OUTPUT_DIR="$ROOT_DIR/your_ckpt_output_dir"
REWARD_SUM_LOG_DIR="$ROOT_DIR/your_reward_summary_dir"
REWARD_SUM_LOG_FILENAME="your_reward_summary_filename.jsonl"
TRAIN_LOG_PATH="$ROOT_DIR/your_train_log_filename.log"
TENSORBOARD_DIR="$ROOT_DIR/your_tensorboard_file_directory"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_DATA_PATH" \
    data.val_files="$VAL_DATA_PATH" \
    data.train_batch_size=512 \
    data.max_prompt_length=3000 \
    data.max_response_length=1000 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
    actor_rollout_ref.rollout.max_model_len=4000 \
    actor_rollout_ref.rollout.max_num_batched_tokens=196608 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    trainer.critic_warmup=0 \
    trainer.log_val_generations=5 \
    trainer.logger=['console','tensorboard'] \
    trainer.val_before_train=False \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.total_epochs=5 \
    trainer.default_local_dir="$CKPT_OUTPUT_DIR" \
    trainer.reward_sum_log_dir="$REWARD_SUM_LOG_DIR" \
    trainer.reward_sum_log_filename="$REWARD_SUM_LOG_FILENAME" \
    trainer.reward_sum_threshold=-1 \
    reward_model.reward_manager=custom 2>&1 | tee "$TRAIN_LOG_PATH"
