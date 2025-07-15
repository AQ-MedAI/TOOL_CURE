import pandas as pd
import json
import os

# 1. 读取 action_prompt 列表
json_path = "/ossfs/workspace/verl/data/metatool/answer_correct/Task2-Subtask3.json"
with open(json_path, "r", encoding="utf-8") as f:
    action_prompts = [item["action_prompt"] for item in json.load(f)]

# 2. 批量处理文件夹下所有 .parquet 文件
parquet_dir = "/ossfs/workspace/verl/data/metatool/answer_correct"
parquet_files = [f for f in os.listdir(parquet_dir) if f.endswith(".parquet")]

for parquet_file in parquet_files:
    parquet_path = os.path.join(parquet_dir, parquet_file)
    df = pd.read_parquet(parquet_path)

    def match_action_prompt(content):
        for ap in action_prompts:
            if content in ap or ap in content:
                return True
        return False

    def update_row(row):
        prompt_content = row["prompt"][0]["content"]
        if match_action_prompt(prompt_content):
            # 修改 reward_model.ground_truth_intent 和 extra_info.answer
            ground_truth = json.loads(row["reward_model"]["ground_truth"])
            ground_truth["ground_truth_intent"] = "NONE"
            row["reward_model"]["ground_truth"] = json.dumps(ground_truth, ensure_ascii=False)
            row["extra_info"]["answer"] = "<answer>NONE</answer>"
            return True  # 标记为已修改
        return False

    # 统计替换数量
    modified_mask = df.apply(lambda row: update_row(row), axis=1)
    num_modified = modified_mask.sum()

    # 保存
    df.to_parquet(parquet_path)
    print(f"{parquet_file}: 替换了 {num_modified} 条数据")

print("全部处理完成！")