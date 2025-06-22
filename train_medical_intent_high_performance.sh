#!/bin/bash
cd /Users/zhangjie/codespace/test
export PYTHONPATH=/Users/zhangjie/codespace/test:$PYTHONPATH
export TENSORBOARD_DIR=/Users/zhangjie/codespace/test/logs/tensorboard

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
 data.train_files=/Users/zhangjie/codespace/test/verl/data/intention/train.parquet \
 data.val_files=/Users/zhangjie/codespace/test/verl/data/intention/test.parquet \
 data.train_batch_size=512 \
 data.max_prompt_length=3000 \
 data.max_response_length=128 \
 actor_rollout_ref.rollout.max_model_len=8000 \
 actor_rollout_ref.rollout.max_num_batched_tokens=81920 \
 actor_rollout_ref.rollout.enable_chunked_prefill=True \
 actor_rollout_ref.model.path=/ossfs/workspace/Qwen2.5-0.5B-Instruct \
 actor_rollout_ref.actor.optim.lr=1e-6 \
 actor_rollout_ref.actor.ppo_mini_batch_size=128 \
 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=32 \
 actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
 actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
 actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
 critic.optim.lr=1e-5 \
 critic.model.path=/ossfs/workspace/Qwen2.5-0.5B-Instruct \
 critic.ppo_micro_batch_size_per_gpu=32 \
 reward_model.reward_manager="custom" \
 algorithm.kl_ctrl.kl_coef=0.001 \
 trainer.logger=['console','tensorboard'] \
 trainer.project_name=medical_intent \
 trainer.experiment_name=medical_intent_high_performance_4a100 \
 trainer.val_before_train=False \
 trainer.default_hdfs_dir=null \
 trainer.n_gpus_per_node=4 \
 trainer.nnodes=1 \
 trainer.save_freq=50 \
 trainer.test_freq=10 \
 trainer.total_epochs=15 \
 trainer.default_local_dir=/Users/zhangjie/codespace/test/checkpoints/medical_intent_high_performance_4a100 2>&1 | tee verl_medical_intent_high_performance_4a100.log 