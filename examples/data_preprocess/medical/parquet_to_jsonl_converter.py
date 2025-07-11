#!/usr/bin/env python3
"""
Parquet to JSONL Converter for Medical Intent Classification (v2)

将parquet格式的医疗意图分类数据转换为jsonl格式，用于奖励模型评估
改进版本：添加更好的错误处理和调试信息
"""

import pandas as pd
import json
import ast
import re
from typing import List, Dict, Any
import os

def extract_intent_from_response(response: str) -> str:
    """从回答中提取意图标签"""
    # 查找<answer>标签中的内容
    answer_match = re.search(r'<answer>\s*(.*?)\s*</answer>', response, re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()
    return ""

def check_response_format(response: str) -> bool:
    """检查回答格式是否正确（包含<answer>标签）"""
    return '<answer>' in response and '</answer>' in response

def compute_score(solution_str: str, ground_truth: str) -> float:
    """计算单个回答的得分"""
    # 解析ground_truth
    if isinstance(ground_truth, str):
        try:
            gt_data = json.loads(ground_truth)
            if isinstance(gt_data, dict) and "ground_truth_intent" in gt_data:
                ground_truth_intent = gt_data["ground_truth_intent"]
            else:
                ground_truth_intent = ground_truth
        except json.JSONDecodeError:
            ground_truth_intent = ground_truth
    else:
        ground_truth_intent = ground_truth

    # 检查格式和提取预测意图
    has_correct_format = check_response_format(solution_str)
    predicted_intent = extract_intent_from_response(solution_str)

    # 计算得分
    if has_correct_format:
        if predicted_intent == ground_truth_intent:
            return 1.0
        else:
            return -0.5
    else:
        return -1.0

def parse_prompt_field(prompt_str: str) -> str:
    """解析prompt字段，提取用户内容"""
    try:
        # 尝试解析为列表格式
        if isinstance(prompt_str, str):
            prompt_list = ast.literal_eval(prompt_str)
        else:
            prompt_list = prompt_str
        
        # 提取用户内容
        for item in prompt_list:
            if isinstance(item, dict) and item.get('role') == 'user':
                return item.get('content', '')
        
        # 如果没有找到用户角色，返回整个内容
        if isinstance(prompt_list, list) and len(prompt_list) > 0:
            return prompt_list[0].get('content', '') if isinstance(prompt_list[0], dict) else str(prompt_list[0])
        
        return str(prompt_str)
    except Exception as e:
        print(f"解析prompt字段失败: {e}")
        # 如果解析失败，直接返回字符串
        return str(prompt_str)

def parse_responses_field(responses_str: str) -> List[str]:
    """解析responses字段，提取回答列表"""
    try:
        if isinstance(responses_str, str):
            # 尝试解析为列表格式
            responses_list = ast.literal_eval(responses_str)
        else:
            responses_list = responses_str
        
        # 确保返回字符串列表
        if isinstance(responses_list, list):
            return [str(response) for response in responses_list]
        else:
            return [str(responses_str)]
    except Exception as e:
        print(f"解析responses字段失败: {e}")
        # 如果解析失败，尝试按换行符分割
        if isinstance(responses_str, str):
            return [response.strip() for response in responses_str.split('\n') if response.strip()]
        else:
            return [str(responses_str)]

def extract_ground_truth_from_reward_model(reward_model) -> str:
    """从reward_model字段中提取ground_truth"""
    try:
        if isinstance(reward_model, str):
            try:
                reward_model_dict = json.loads(reward_model)
                if isinstance(reward_model_dict, dict):
                    # 尝试从ground_truth字段获取
                    if 'ground_truth' in reward_model_dict:
                        ground_truth_str = reward_model_dict['ground_truth']
                        # 进一步解析ground_truth字符串
                        try:
                            gt_data = json.loads(ground_truth_str)
                            if isinstance(gt_data, dict) and "ground_truth_intent" in gt_data:
                                return gt_data["ground_truth_intent"]
                            else:
                                return ground_truth_str
                        except json.JSONDecodeError:
                            return ground_truth_str
                    else:
                        return str(reward_model_dict)
                else:
                    return reward_model
            except json.JSONDecodeError:
                return reward_model
        elif isinstance(reward_model, dict):
            if 'ground_truth' in reward_model:
                ground_truth_str = reward_model['ground_truth']
                try:
                    gt_data = json.loads(ground_truth_str)
                    if isinstance(gt_data, dict) and "ground_truth_intent" in gt_data:
                        return gt_data["ground_truth_intent"]
                    else:
                        return ground_truth_str
                except json.JSONDecodeError:
                    return ground_truth_str
            else:
                return str(reward_model)
        else:
            return str(reward_model)
    except Exception as e:
        print(f"提取ground_truth失败: {e}")
        return str(reward_model)

def convert_parquet_to_jsonl(input_file: str, output_file: str, max_samples: int = None):
    """将parquet文件转换为jsonl格式"""
    print(f"开始转换: {input_file} -> {output_file}")
    
    # 读取parquet文件
    try:
        df = pd.read_parquet(input_file)
        print(f"成功读取parquet文件，共 {len(df)} 条数据")
        print(f"列名: {list(df.columns)}")
        
        # 限制处理的数据量（用于测试）
        if max_samples and max_samples < len(df):
            df = df.head(max_samples)
            print(f"限制处理前 {max_samples} 条数据用于测试")
            
    except Exception as e:
        print(f"读取parquet文件失败: {e}")
        return
    
    # 检查必要的列
    required_columns = ['prompt', 'reward_model', 'responses']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"错误: 缺少必要的列: {missing_columns}")
        print(f"当前列名: {list(df.columns)}")
        return
    
    # 转换数据
    jsonl_data = []
    processed_count = 0
    error_count = 0
    
    for idx, row in df.iterrows():
        try:
            # 解析prompt字段
            prompt_content = parse_prompt_field(row['prompt'])
            
            # 解析ground_truth
            ground_truth = extract_ground_truth_from_reward_model(row['reward_model'])
            
            # 解析responses字段
            responses = parse_responses_field(row['responses'])
            
            # 验证responses数量
            if len(responses) != 5:
                print(f"警告: 第 {idx} 行的responses数量不是5个，实际数量: {len(responses)}")
            
            # 计算reward_sum
            reward_sum = 0.0
            for i, response in enumerate(responses):
                score = compute_score(response, ground_truth)
                reward_sum += score
                # 打印前几条数据的详细得分信息（用于调试）
                if processed_count < 3:
                    predicted_intent = extract_intent_from_response(response)
                    print(f"  回答 {i+1}: 预测={predicted_intent}, 真实={ground_truth}, 得分={score}")
            
            # 创建jsonl记录
            jsonl_record = {
                "prompt": prompt_content,
                "ground_truth": ground_truth,
                "responses": responses,
                "reward_sum": reward_sum,
                "step": 0
            }
            
            jsonl_data.append(jsonl_record)
            processed_count += 1
            
            # 打印前几条数据的详细信息（用于调试）
            if processed_count <= 3:
                print(f"\n=== 第 {processed_count} 条数据示例 ===")
                print(f"Ground Truth: {ground_truth}")
                print(f"Reward Sum: {reward_sum}")
                print(f"Responses数量: {len(responses)}")
                print("=" * 50)
            
            # 打印进度
            if processed_count % 100 == 0:
                print(f"已处理 {processed_count} 条数据...")
                
        except Exception as e:
            print(f"处理第 {idx} 行数据时出错: {e}")
            error_count += 1
            continue
    
    # 保存为jsonl文件
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in jsonl_data:
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
        
        print(f"\n转换完成！")
        print(f"输入文件: {input_file}")
        print(f"输出文件: {output_file}")
        print(f"成功处理: {processed_count} 条数据")
        print(f"处理失败: {error_count} 条数据")
        print(f"总数据量: {len(df)} 条")
        
        # 统计reward_sum分布
        if jsonl_data:
            reward_sums = [record['reward_sum'] for record in jsonl_data]
            print(f"\nReward Sum 统计:")
            print(f"  最大值: {max(reward_sums):.2f}")
            print(f"  最小值: {min(reward_sums):.2f}")
            print(f"  均值: {sum(reward_sums)/len(reward_sums):.2f}")
            
            # 统计得分分布
            score_distribution = {}
            for score in reward_sums:
                score_rounded = round(score, 1)
                score_distribution[score_rounded] = score_distribution.get(score_rounded, 0) + 1
            
            print(f"\n得分分布:")
            for score in sorted(score_distribution.keys()):
                print(f"  {score}: {score_distribution[score]} 条")
        
    except Exception as e:
        print(f"保存jsonl文件失败: {e}")

def main():
    """主函数"""
    # 配置路径
    input_file = "/Users/zhangjie/codespace/test/verl/data/intention/train_for_infer.parquet"
    output_file = "/Users/zhangjie/codespace/test/verl/data/intention/medical_intent_reward_sum_infer.jsonl"
    
    # 检查输入文件
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        return
    
    # 执行转换（处理全部数据）
    convert_parquet_to_jsonl(input_file, output_file, max_samples=None)

if __name__ == "__main__":
    main() 