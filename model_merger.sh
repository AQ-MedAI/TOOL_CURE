python scripts/model_merger.py merge \
    --backend fsdp \
    --local_dir /mnt/mednas/wenji.zj/my_model/checkpoints/medical_intent_conservative_4a100/actor/global_step_1590 \
    --target_dir /mnt/mednas/wenji.zj/my_model/merged_hf_model