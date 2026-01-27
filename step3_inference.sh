

# Root directory of this repo
ROOT_DIR="/path/to/WSDM-ToolCure/workspace/verl"
cd "$ROOT_DIR"

DATA_PATH="$ROOT_DIR/your_eval_input_data.parquet"
SAVE_PATH="$ROOT_DIR/your_eval_output_data.parquet"
MODEL_PATH="$ROOT_DIR/your_merged_HF_model_output_dir"

PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_generation \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    data.path="$DATA_PATH" \
    data.prompt_key=prompt \
    data.n_samples=3 \
    data.output_path="$SAVE_PATH" \
    model.path="$MODEL_PATH" \
    rollout.temperature=1 \
    rollout.top_k=50 \
    rollout.top_p=0.7 \
    rollout.prompt_length=3000 \
    rollout.response_length=3000 \
    rollout.max_model_len=6000 \
    rollout.max_num_batched_tokens=262144 \
    rollout.enable_chunked_prefill=True \
    rollout.tensor_model_parallel_size=1 \
    rollout.gpu_memory_utilization=0.85

