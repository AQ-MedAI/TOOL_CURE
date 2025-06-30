import pandas as pd
import json
import ast
import re
from tqdm import tqdm
import traceback

def extract_intent_from_response(response):
    """
    从模型响应中提取意图名称
    策略：找到第一个格式正确的<answer>标签内容
    """
    # 正则匹配<answer>标签内容（考虑标签可能有空格）
    matches = re.findall(r'<answer\s*>(.*?)</answer\s*>', response, re.DOTALL)
    if matches:
        # 取第一个匹配项，并清理空白字符
        result = matches[0].strip()
        return result
    
    # 如果没有找到，尝试其他可能的格式
    # 尝试不带空格的标签
    matches = re.findall(r'<answer>(.*?)</answer>', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    
    # 尝试带引号的格式
    matches = re.findall(r'<answer\s*["\'](.*?)["\']\s*>', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    
    return None

def extract_thinking_from_response(response):
    """
    从模型响应中提取thinking过程
    策略：找到<thinking>标签内容
    """
    # 正则匹配<thinking>标签内容（考虑标签可能有空格）
    matches = re.findall(r'<thinking\s*>(.*?)</thinking\s*>', response, re.DOTALL)
    if matches:
        # 取第一个匹配项，并清理空白字符
        result = matches[0].strip()
        return result
    
    # 如果没有找到，尝试其他可能的格式
    # 尝试不带空格的标签
    matches = re.findall(r'<thinking>(.*?)</thinking>', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    
    # 尝试带引号的格式
    matches = re.findall(r'<thinking\s*["\'](.*?)["\']\s*>', response, re.DOTALL)
    if matches:
        return matches[0].strip()
    
    return None

def extract_ground_truth(row):
    """
    根据数据结构提取真实意图标签
    """
    # 尝试从reward_model字段提取
    if 'reward_model' in row and isinstance(row['reward_model'], dict):
        if 'ground_truth' in row['reward_model']:
            try:
                # 处理JSON字符串
                gt_data = json.loads(row['reward_model']['ground_truth'])
                if 'ground_truth_intent' in gt_data:
                    return gt_data['ground_truth_intent']
            except (TypeError, json.JSONDecodeError):
                # 如果已经是字典而不是字符串
                if isinstance(row['reward_model']['ground_truth'], dict):
                    if 'ground_truth_intent' in row['reward_model']['ground_truth']:
                        return row['reward_model']['ground_truth']['ground_truth_intent']
    
    # 尝试从extra_info字段提取
    if 'extra_info' in row:
        extra_info = row['extra_info']
        
        # 处理不同格式的extra_info
        if isinstance(extra_info, str):
            try:
                extra_info = json.loads(extra_info)
            except json.JSONDecodeError:
                pass
        
        if isinstance(extra_info, dict):
            if 'ground_truth' in extra_info:
                if isinstance(extra_info['ground_truth'], str):
                    try:
                        gt_data = json.loads(extra_info['ground_truth'])
                        if 'ground_truth_intent' in gt_data:
                            return gt_data['ground_truth_intent']
                    except (TypeError, json.JSONDecodeError):
                        pass
                elif isinstance(extra_info['ground_truth'], dict):
                    if 'ground_truth_intent' in extra_info['ground_truth']:
                        return extra_info['ground_truth']['ground_truth_intent']
            
            # 尝试从answer字段提取
            if 'answer' in extra_info:
                match = re.search(r'<answer>(.*?)</answer>', extra_info['answer'])
                if match:
                    return match.group(1).strip()
    
    return None

def evaluate_accuracy(parquet_path):
    # 读取Parquet文件
    print(f"Loading Parquet file: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} rows")
    
    # 存储评估结果
    total_samples = 0
    correct_samples = 0
    results = []
    error_results = []  # 存储错误结果
    correct_results = []  # 存储正确结果
    error_count = 0
    
    # 遍历每一行数据
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating"):
        try:
            # 提取真实意图标签
            ground_truth = extract_ground_truth(row)
            if ground_truth is None:
                raise ValueError("Could not extract ground truth intent")
            
            # 处理responses字段 - 它可能是字符串、列表或numpy数组
            responses = row['responses']
            
            if isinstance(responses, str):
                # 如果是字符串，则解析为列表
                responses = ast.literal_eval(responses)
            elif isinstance(responses, list):
                # 如果已经是列表，直接使用
                pass
            elif hasattr(responses, 'tolist'):  # 处理numpy数组
                # 如果是numpy数组，转换为列表
                responses = responses.tolist()
            else:
                # 如果不是支持的类型，则跳过
                raise ValueError(f"Unexpected responses type: {type(responses)}")
            
            total_samples += 1
            sample_correct = False
            sample_responses = []
            
            # 评估每个响应
            for i, resp in enumerate(responses):
                predicted = extract_intent_from_response(resp)
                thinking = extract_thinking_from_response(resp)
                
                # 调试信息：打印前几个响应的内容
                if idx < 3 and i < 2:  # 只打印前3行数据的前2个响应
                    print(f"\n=== Debug Row {idx}, Response {i} ===")
                    print(f"Response content (first 500 chars): {repr(resp[:500])}")
                    print(f"Response length: {len(resp)}")
                    
                    # 检查是否包含标签
                    has_thinking = '<thinking' in resp and '</thinking>' in resp
                    has_answer = '<answer' in resp and '</answer>' in resp
                    print(f"Contains <thinking> tags: {has_thinking}")
                    print(f"Contains <answer> tags: {has_answer}")
                    
                    # 尝试不同的正则表达式
                    thinking_matches = re.findall(r'<thinking\s*>(.*?)</thinking\s*>', resp, re.DOTALL)
                    answer_matches = re.findall(r'<answer\s*>(.*?)</answer\s*>', resp, re.DOTALL)
                    print(f"Thinking matches found: {len(thinking_matches)}")
                    print(f"Answer matches found: {len(answer_matches)}")
                    
                    print(f"Extracted thinking: {repr(thinking)}")
                    print(f"Extracted answer: {repr(predicted)}")
                    print("="*50)
                
                # 检查这个响应是否正确
                is_correct = (predicted == ground_truth) if predicted is not None else False
                
                # 记录这个响应的详细信息
                sample_responses.append({
                    'response_index': i,
                    'predicted': predicted,
                    'thinking': thinking,
                    'is_correct': is_correct,
                    'raw_response': resp[:200] + '...' if len(resp) > 200 else resp
                })
                
                # 如果这个响应正确，整个样本就算正确
                if is_correct:
                    sample_correct = True
            
            # 根据样本级别的正确性来统计
            if sample_correct:
                correct_samples += 1
                # 保存正确结果（只保存第一个正确的响应）
                for resp_info in sample_responses:
                    if resp_info['is_correct']:
                        correct_results.append({
                            'row_index': idx,
                            'data_source': row['data_source'],
                            'ability': row['ability'],
                            'ground_truth': ground_truth,
                            'predicted': resp_info['predicted'],
                            'thinking': resp_info['thinking'],
                            'response_index': resp_info['response_index']
                        })
                        break  # 只保存第一个正确的响应
            else:
                # 保存错误结果（保存所有错误的响应）
                for resp_info in sample_responses:
                    error_results.append({
                        'row_index': idx,
                        'data_source': row['data_source'],
                        'ability': row['ability'],
                        'ground_truth': ground_truth,
                        'predicted': resp_info['predicted'],
                        'thinking': resp_info['thinking'],
                        'response_index': resp_info['response_index']
                    })
            
            # 记录样本级别的结果
            results.append({
                'row_index': idx,
                'data_source': row['data_source'],
                'ability': row['ability'],
                'ground_truth': ground_truth,
                'is_correct': sample_correct,
                'total_responses': len(responses),
                'correct_responses': sum(1 for r in sample_responses if r['is_correct']),
                'sample_responses': sample_responses
            })
        
        except Exception as e:
            error_count += 1
            print(f"\nError processing row {idx}: {str(e)}")
            traceback.print_exc()
            continue
    
    # 计算准确率（按样本计算）
    accuracy = correct_samples / total_samples if total_samples > 0 else 0
    
    # 创建结果DataFrame
    results_df = pd.DataFrame(results)
    
    return accuracy, results_df, error_results, correct_results, error_count

if __name__ == "__main__":
    # 配置输入文件路径
    input_parquet = "/ossfs/workspace/verl/data/intention/infer_result.parquet"
    
    # 执行评估
    accuracy, detailed_results, error_results, correct_results, error_count = evaluate_accuracy(input_parquet)
    
    # 打印总体结果
    print(f"\n{'='*50}")
    print(f"Evaluation Complete")
    print(f"Total Rows Processed: {len(df) if 'df' in locals() else 0}")
    print(f"Total Samples Evaluated: {len(detailed_results) if not detailed_results.empty else 0}")
    print(f"Rows with Errors: {error_count}")
    
    if not detailed_results.empty:
        print(f"Correct Samples: {detailed_results['is_correct'].sum()}")
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # 额外的统计信息
        total_responses = detailed_results['total_responses'].sum()
        total_correct_responses = detailed_results['correct_responses'].sum()
        print(f"Total Responses: {total_responses}")
        print(f"Total Correct Responses: {total_correct_responses}")
        print(f"Response-level Accuracy: {total_correct_responses/total_responses:.4f} ({total_correct_responses/total_responses*100:.2f}%)")
    else:
        print("No valid samples evaluated.")
    
    print(f"{'='*50}\n")
    
    # 保存详细结果到CSV
    if not detailed_results.empty:
        output_csv = "/ossfs/workspace/verl/data/intention/intent_classification_results.csv"
        detailed_results.to_csv(output_csv, index=False)
        print(f"Detailed results saved to: {output_csv}")
    else:
        print("No results to save.")
    
    # 保存错误结果到JSON文件
    if error_results:
        error_json = "/ossfs/workspace/verl/data/intention/error_results.json"
        with open(error_json, 'w', encoding='utf-8') as f:
            json.dump(error_results, f, ensure_ascii=False, indent=2)
        print(f"Error results saved to: {error_json}")
        print(f"Total error cases: {len(error_results)}")
    else:
        print("No error results to save.")
    
    # 保存正确结果到JSON文件
    if correct_results:
        correct_json = "/ossfs/workspace/verl/data/intention/correct_results.json"
        with open(correct_json, 'w', encoding='utf-8') as f:
            json.dump(correct_results, f, ensure_ascii=False, indent=2)
        print(f"Correct results saved to: {correct_json}")
        print(f"Total correct cases: {len(correct_results)}")
    else:
        print("No correct results to save.")
    
    # 打印一些错误分析的样本
    if error_results:
        print(f"\nFound {len(error_results)} incorrect predictions. Sample errors:")
        sample_errors = error_results[:3]  # 取前3个错误样本
        for i, error in enumerate(sample_errors):
            print(f"\nError Sample {i+1}:")
            print(f"Row {error['row_index']}, Response #{error['response_index']}")
            print(f"Data Source: {error['data_source']}")
            print(f"Ability: {error['ability']}")
            print(f"Ground Truth: {error['ground_truth']}")
            print(f"Predicted:    {error['predicted']}")
            print(f"Thinking:     {error['thinking'][:200] + '...' if error['thinking'] and len(error['thinking']) > 200 else error['thinking']}")
            print("-"*50)
    else:
        print("\nAll predictions were correct!")