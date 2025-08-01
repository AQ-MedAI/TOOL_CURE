#!/bin/bash
set -x

cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

data_path=/ossfs/workspace/verl/data/medical_intent/all.parquet
save_path=/ossfs/workspace/verl/data/medical_intent/all_train.parquet
model_path=/mnt/mednas/common_base_model/Qwen__Qwen3-8B

python3 -m verl.trainer.main_generation \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=8 \
    data.path=$data_path \
    data.prompt_key=prompt \
    data.n_samples=5 \
    data.output_path=$save_path \
    model.path=$model_path \
    rollout.temperature=0.1 \
    rollout.top_k=50 \
    rollout.top_p=0.7 \
    rollout.prompt_length=3000 \
    rollout.response_length=3000 \
    rollout.max_model_len=6000 \
    rollout.max_num_batched_tokens=262144 \
    rollout.enable_chunked_prefill=True \
    rollout.tensor_model_parallel_size=4 \
    rollout.gpu_memory_utilization=0.85