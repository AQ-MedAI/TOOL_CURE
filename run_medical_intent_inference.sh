#!/bin/bash
set -x

cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

data_path=/ossfs/workspace/verl/data/intention/test.parquet
save_path=/ossfs/workspace/verl/data/intention/infer_result.parquet
model_path=/mnt/mednas/wenji.zj/my_model/checkpoints/medical_intent_conservative_4a100/actor/global_step_1590

python3 -m verl.trainer.main_generation \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=4 \
    data.path=$data_path \
    data.prompt_key=prompt \
    data.n_samples=5 \
    data.batch_size=32 \
    data.output_path=$save_path \
    model.path=$model_path \
    rollout.temperature=1.0 \
    rollout.top_k=50 \
    rollout.top_p=0.7 \
    rollout.prompt_length=10000 \
    rollout.response_length=128 \
    rollout.max_model_len=12000 \
    rollout.max_num_batched_tokens=24000 \
    rollout.enable_chunked_prefill=True \
    rollout.tensor_model_parallel_size=2 \
    rollout.gpu_memory_utilization=0.8