#!/usr/bin/env python3
"""
医疗意图分类数据Ground Truth匹配和修正脚本

根据JSON文件中的用户问题，在Excel表格中找到对应的query，
然后提取正确的service_intent作为ground_truth来替换JSON中错误的内容。
"""

import json
import pandas as pd
import re
from typing import Dict, List, Any, Optional
import os

def load_excel_data(file_path: str) -> pd.DataFrame:
    """加载Excel数据"""
    try:
        df = pd.read_excel(file_path)
        print(f"成功加载Excel数据，共 {len(df)} 行")
        print(f"列名: {df.columns.tolist()}")
        return df
    except Exception as e:
        print(f"加载Excel数据失败: {e}")
        return pd.DataFrame()

def extract_user_question(prompt: str) -> Optional[str]:
    """从prompt中提取用户问题"""
    # 匹配 "用户问题：xxx" 的模式
    pattern = r'用户问题：(.+?)(?:\n|$)'
    match = re.search(pattern, prompt)
    if match:
        return match.group(1).strip()
    return None

def find_matching_intent(user_question: str, df: pd.DataFrame) -> Optional[str]:
    """在Excel表格中查找匹配的意图"""
    # 精确匹配
    exact_match = df[df['query'] == user_question]
    if not exact_match.empty:
        return exact_match.iloc[0]['service_intent']
    
    # 模糊匹配（如果精确匹配失败）
    # 移除标点符号和空格进行匹配
    clean_question = re.sub(r'[^\w\u4e00-\u9fff]', '', user_question)
    
    for _, row in df.iterrows():
        clean_query = re.sub(r'[^\w\u4e00-\u9fff]', '', str(row['query']))
        if clean_question == clean_query:
            return row['service_intent']
    
    return None

def process_jsonl_file(input_file: str, output_file: str, df: pd.DataFrame) -> Dict[str, int]:
    """处理JSONL文件，匹配并替换ground_truth"""
    stats = {
        'total_samples': 0,
        'matched_samples': 0,
        'unmatched_samples': 0,
        'updated_samples': 0,
        'unchanged_samples': 0
    }
    
    updated_data = []
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                stats['total_samples'] += 1
                sample = json.loads(line)
                
                # 提取用户问题
                user_question = extract_user_question(sample.get('prompt', ''))
                
                if user_question:
                    # 查找匹配的意图
                    matched_intent = find_matching_intent(user_question, df)
                    
                    if matched_intent:
                        stats['matched_samples'] += 1
                        original_ground_truth = sample.get('ground_truth', '')
                        
                        if original_ground_truth != matched_intent:
                            sample['ground_truth'] = matched_intent
                            stats['updated_samples'] += 1
                            print(f"行 {line_num}: 更新 '{original_ground_truth}' -> '{matched_intent}' (问题: {user_question})")
                        else:
                            stats['unchanged_samples'] += 1
                    else:
                        stats['unmatched_samples'] += 1
                        print(f"行 {line_num}: 未找到匹配 (问题: {user_question})")
                else:
                    stats['unmatched_samples'] += 1
                    print(f"行 {line_num}: 无法提取用户问题")
                
                updated_data.append(sample)
        
        # 保存更新后的数据
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in updated_data:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"\n已保存更新后的数据到: {output_file}")
        
    except Exception as e:
        print(f"处理文件时出错: {e}")
    
    return stats

def print_statistics(stats: Dict[str, int]):
    """打印统计信息"""
    print("\n" + "=" * 60)
    print("Ground Truth匹配和更新统计")
    print("=" * 60)
    print(f"总样本数: {stats['total_samples']}")
    print(f"成功匹配: {stats['matched_samples']} ({stats['matched_samples']/stats['total_samples']*100:.1f}%)")
    print(f"未匹配: {stats['unmatched_samples']} ({stats['unmatched_samples']/stats['total_samples']*100:.1f}%)")
    print(f"已更新: {stats['updated_samples']} ({stats['updated_samples']/stats['total_samples']*100:.1f}%)")
    print(f"未变化: {stats['unchanged_samples']} ({stats['unchanged_samples']/stats['total_samples']*100:.1f}%)")

def analyze_unmatched_samples(input_file: str, df: pd.DataFrame, max_samples: int = 10):
    """分析未匹配的样本"""
    print(f"\n分析前 {max_samples} 个未匹配的样本:")
    print("-" * 50)
    
    unmatched_count = 0
    
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if unmatched_count >= max_samples:
                    break
                    
                line = line.strip()
                if not line:
                    continue
                
                sample = json.loads(line)
                user_question = extract_user_question(sample.get('prompt', ''))
                
                if user_question:
                    matched_intent = find_matching_intent(user_question, df)
                    if not matched_intent:
                        unmatched_count += 1
                        print(f"样本 {unmatched_count}:")
                        print(f"  用户问题: {user_question}")
                        print(f"  当前ground_truth: {sample.get('ground_truth', 'N/A')}")
                        
                        # 查找相似的问题
                        similar_queries = df[df['query'].str.contains(user_question[:10], na=False, regex=False)]
                        if not similar_queries.empty:
                            print(f"  相似查询 (前3个):")
                            for i, (_, row) in enumerate(similar_queries.head(3).iterrows()):
                                print(f"    - {row['query']} -> {row['service_intent']}")
                        print()
    
    except Exception as e:
        print(f"分析未匹配样本时出错: {e}")

def main():
    """主函数"""
    # 配置路径
    excel_file = "/Users/zhangjie/codespace/test/verl/data/intention/merged_intent_query_answer_all.xlsx"
    input_jsonl = "/Users/zhangjie/codespace/test/verl/data/intention/medical_intent_reward_sum_infer.jsonl"
    output_jsonl = "/Users/zhangjie/codespace/test/verl/data/intention/medical_intent_reward_sum_v3_corrected.jsonl"
    
    print("开始处理医疗意图分类数据Ground Truth匹配...")
    print(f"Excel文件: {excel_file}")
    print(f"输入JSONL: {input_jsonl}")
    print(f"输出JSONL: {output_jsonl}")
    
    # 检查文件是否存在
    if not os.path.exists(excel_file):
        print(f"错误: Excel文件 {excel_file} 不存在")
        return
    
    if not os.path.exists(input_jsonl):
        print(f"错误: 输入JSONL文件 {input_jsonl} 不存在")
        return
    
    # 加载Excel数据
    print("\n加载Excel数据...")
    df = load_excel_data(excel_file)
    if df.empty:
        print("Excel数据加载失败")
        return
    
    # 显示Excel数据的基本信息
    print(f"\nExcel数据信息:")
    print(f"- 总行数: {len(df)}")
    print(f"- 唯一query数量: {df['query'].nunique()}")
    print(f"- 唯一service_intent数量: {df['service_intent'].nunique()}")
    print(f"- service_intent分布:")
    intent_counts = df['service_intent'].value_counts().head(10)
    for intent, count in intent_counts.items():
        print(f"  {intent}: {count}")
    
    # 处理JSONL文件
    print("\n开始处理JSONL文件...")
    stats = process_jsonl_file(input_jsonl, output_jsonl, df)
    
    # 打印统计信息
    print_statistics(stats)
    
    # 分析未匹配的样本
    if stats['unmatched_samples'] > 0:
        analyze_unmatched_samples(input_jsonl, df, max_samples=5)
    
    print("\n处理完成！")
    print(f"更新后的文件已保存到: {output_jsonl}")

if __name__ == "__main__":
    main()
