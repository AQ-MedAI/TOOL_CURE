# 设置工作目录和Python路径
cd /ossfs/workspace/verl
export PYTHONPATH=/ossfs/workspace/verl:$PYTHONPATH

python /ossfs/workspace/verl/scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir /mnt/mednas/wenji.zj/my_model/checkpoints/metatool/meta_intent_grpo_qwen3_8b_8h20_filtered_easy_norm/global_step_16/actor\
    --target_dir /mnt/mednas/wenji.zj/my_model/merged_hf_model/metatool/meta_intent_grpo_qwen3_8b_8h20_filtered_easy_norm_2epoch