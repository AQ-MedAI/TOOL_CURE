#!/bin/bash

# 设置工作目录和Python路径
cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

# 执行模型合并
python /ossfs/workspace/verl/scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir /mnt/mednas/wenji.zj/my_model/checkpoints/medical_intent_conservative_4a100/actor/global_step_1590 \
    --target_dir /mnt/mednas/wenji.zj/my_model/merged_hf_model