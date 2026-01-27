# Root directory of this repo
ROOT_DIR="/path/to/WSDM-ToolCure/workspace/verl"
cd "$ROOT_DIR"

PYTHONUNBUFFERED=1 python3 "$ROOT_DIR/scripts/model_merger.py" merge \
    --backend fsdp \
    --local_dir "$ROOT_DIR/your_ckpt_output_dir/global_step_xx/actor" \
    --target_dir "$ROOT_DIR/your_merged_model_output_dir"

