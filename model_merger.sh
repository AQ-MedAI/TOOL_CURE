# 设置工作目录和Python路径
cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

python /ossfs/workspace/verl/scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir /mnt/mednas/wenji.zj/my_model/checkpoints/rlla_corrupted/rlla_intent_grpo_qwen25_15b_wo_Guard_3rd/global_step_30/actor \
    --target_dir /mnt/mednas/wenji.zj/my_model/merged_hf_model/rlla_corrupted/rlla_intent_grpo_qwen25_15b_wo_Guard_15epoch
