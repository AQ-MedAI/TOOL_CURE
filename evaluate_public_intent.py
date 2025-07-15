import pandas as pd
import json
import ast
import re
from tqdm import tqdm
import traceback
from collections import defaultdict
import os
import numpy as np

# 复制自 multiwoz_intent.py

def check_response_format(response_str):
    if not response_str or not isinstance(response_str, str):
        return False
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    filtered = []
    in_think = False
    for line in lines:
        if line.startswith("<think>"):
            in_think = True
            continue
        if line.endswith("</think>"):
            in_think = False
            continue
        if not in_think:
            filtered.append(line)
    if len(filtered) < 2:
        return False
    return filtered[-2].startswith("Thought:") and filtered[-1].startswith("Action:")

def extract_action_from_response(response_str):
    if not response_str or not isinstance(response_str, str):
        return None
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    filtered = []
    in_think = False
    for line in lines:
        if line.startswith("<think>"):
            in_think = True
            continue
        if line.endswith("</think>"):
            in_think = False
            continue
        if not in_think:
            filtered.append(line)
    for line in reversed(filtered):
        if line.startswith("Action:"):
            return line[len("Action:"):].strip()
    return None

def extract_ground_truth(row):
    if 'reward_model' in row and isinstance(row['reward_model'], dict):
        if 'ground_truth' in row['reward_model']:
            try:
                gt_data = json.loads(row['reward_model']['ground_truth'])
                if 'ground_truth_intent' in gt_data:
                    return gt_data['ground_truth_intent']
            except (TypeError, json.JSONDecodeError):
                if isinstance(row['reward_model']['ground_truth'], dict):
                    if 'ground_truth_intent' in row['reward_model']['ground_truth']:
                        return row['reward_model']['ground_truth']['ground_truth_intent']
    if 'extra_info' in row:
        extra_info = row['extra_info']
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
            if 'answer' in extra_info:
                match = re.search(r'<answer>(.*?)</answer>', extra_info['answer'])
                if match:
                    return match.group(1).strip()
    return None

def convert_numpy_types(obj):
    """
    递归转换numpy类型为Python原生类型，确保JSON可序列化
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def calculate_metrics(y_true, y_pred):
    """
    计算精确率、召回率、F1分数
    """
    from sklearn.metrics import precision_recall_fscore_support, classification_report, confusion_matrix
    
    # 计算每个类别的指标
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    
    # 计算宏平均和微平均
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
    
    # 获取所有类别
    unique_labels = sorted(set(y_true + y_pred))
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
    
    # 计算每个类别的TP、FP、FN
    per_class_details = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    for i, label in enumerate(unique_labels):
        if i < len(cm):
            tp = cm[i][i]  # 对角线元素
            fp = cm[:, i].sum() - tp  # 该列总和减去TP
            fn = cm[i, :].sum() - tp  # 该行总和减去TP
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
            per_class_details[label] = {
                'tp': int(tp),
                'fp': int(fp),
                'fn': int(fn),
                'precision': float(precision[i]) if i < len(precision) else 0.0,
                'recall': float(recall[i]) if i < len(recall) else 0.0,
                'f1': float(f1[i]) if i < len(f1) else 0.0,
                'support': int(support[i]) if i < len(support) else 0
            }
    
    # 构建每个类别的指标字典
    per_class_metrics = {}
    for i, label in enumerate(unique_labels):
        if i < len(precision):
            per_class_metrics[label] = {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1': float(f1[i]),
                'support': int(support[i]) if i < len(support) else 0
            }
    
    metrics = {
        'per_class': per_class_metrics,
        'per_class_details': per_class_details,
        'macro': {
            'precision': float(macro_precision),
            'recall': float(macro_recall),
            'f1': float(macro_f1)
        },
        'micro': {
            'precision': float(micro_precision),
            'recall': float(micro_recall),
            'f1': float(micro_f1)
        },
        'total_counts': {
            'tp': total_tp,
            'fp': total_fp,
            'fn': total_fn
        },
        'classification_report': classification_report(y_true, y_pred, zero_division=0)
    }
    
    # 确保所有数值都是JSON可序列化的
    return convert_numpy_types(metrics)

def get_output_paths(parquet_path):
    """
    基于输入文件路径生成输出文件路径
    """
    # 获取文件名（不含扩展名）
    base_name = os.path.splitext(os.path.basename(parquet_path))[0]
    
    # 创建输出目录
    output_dir = os.path.join(os.path.dirname(parquet_path), f"eval_results_{base_name}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成各种输出文件路径
    output_paths = {
        'csv': os.path.join(output_dir, "sample_level_results.csv"),
        'error_json': os.path.join(output_dir, "error_samples.json"),
        'correct_json': os.path.join(output_dir, "correct_samples.json"),
        'format_error_json': os.path.join(output_dir, "format_error_samples.json"),
        'metrics_json': os.path.join(output_dir, "recall_metrics.json")
    }
    
    return output_paths

def evaluate_accuracy(parquet_path):
    print(f"Loading Parquet file: {parquet_path}")
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df)} rows (samples)")
    total_samples = 0
    correct_samples = 0
    sample_results = []
    error_samples = []
    correct_samples_list = []
    format_error_samples = []
    error_count = 0
    total_responses_processed = 0
    
    # 用于计算召回率的数据
    all_true_labels = []
    all_predicted_labels = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating samples"):
        try:
            ground_truth = extract_ground_truth(row)
            if ground_truth is None:
                raise ValueError("Could not extract ground truth intent")
            responses = row['responses']
            if isinstance(responses, str):
                responses = ast.literal_eval(responses)
            elif isinstance(responses, list):
                pass
            elif hasattr(responses, 'tolist'):
                responses = responses.tolist()
            else:
                raise ValueError(f"Unexpected responses type: {type(responses)}")
            total_samples += 1
            total_responses_processed += len(responses)
            sample_correct = False
            sample_predictions = []
            sample_formats = []
            
            # 选择最佳预测（第一个正确的，或者第一个预测）
            best_prediction = None
            for i, resp in enumerate(responses):
                predicted = extract_action_from_response(resp)
                has_format = check_response_format(resp)
                sample_predictions.append(predicted)
                sample_formats.append(has_format)
                if not has_format:
                    format_error_samples.append({
                        'sample_index': idx,
                        'data_source': row.get('data_source', None),
                        'ability': row.get('ability', None),
                        'ground_truth': ground_truth,
                        'response': resp,
                        'predicted': predicted
                    })
                if predicted is not None and predicted == ground_truth:
                    sample_correct = True
                    if best_prediction is None:
                        best_prediction = predicted
                elif best_prediction is None and predicted is not None:
                    best_prediction = predicted
            
            # 记录用于召回率计算的标签
            all_true_labels.append(ground_truth)
            all_predicted_labels.append(best_prediction if best_prediction else "unknown")
            
            if sample_correct:
                correct_samples += 1
                correct_samples_list.append({
                    'sample_index': idx,
                    'data_source': row.get('data_source', None),
                    'ability': row.get('ability', None),
                    'ground_truth': ground_truth,
                    'predictions': sample_predictions,
                    'formats': sample_formats,
                    'num_responses': len(responses),
                    'correct_predictions': [pred for pred in sample_predictions if pred == ground_truth]
                })
            else:
                error_samples.append({
                    'sample_index': idx,
                    'data_source': row.get('data_source', None),
                    'ability': row.get('ability', None),
                    'ground_truth': ground_truth,
                    'predictions': sample_predictions,
                    'formats': sample_formats,
                    'num_responses': len(responses),
                    'correct_predictions': [pred for pred in sample_predictions if pred == ground_truth]
                })
            sample_results.append({
                'sample_index': idx,
                'data_source': row.get('data_source', None),
                'ability': row.get('ability', None),
                'ground_truth': ground_truth,
                'best_prediction': best_prediction,
                'is_correct': sample_correct,
                'num_responses': len(responses),
                'num_correct_responses': sum(1 for pred in sample_predictions if pred == ground_truth),
                'num_format_errors': sum(1 for f in sample_formats if not f)
            })
        except Exception as e:
            error_count += 1
            print(f"\nError processing sample {idx}: {str(e)}")
            traceback.print_exc()
            continue
    
    # 计算召回率相关指标
    metrics = calculate_metrics(all_true_labels, all_predicted_labels)
    
    # 计算样本级别准确率
    sample_accuracy = correct_samples / total_samples if total_samples > 0 else 0
    
    # 将样本级别准确率添加到metrics中
    metrics['accuracy'] = sample_accuracy
    
    results_df = pd.DataFrame(sample_results)
    return sample_accuracy, results_df, error_samples, correct_samples_list, format_error_samples, error_count, total_samples, total_responses_processed, metrics

if __name__ == "__main__":
    input_parquet = "/ossfs/workspace/verl/data/metatool/infer_test_for_test_qwen3_8b_nothought_filtered_easy_norm_2epoch.parquet"
    sample_accuracy, detailed_results, error_samples, correct_samples_list, format_error_samples, error_count, total_samples, total_responses, metrics = evaluate_accuracy(input_parquet)
    
    # 获取输出文件路径
    output_paths = get_output_paths(input_parquet)
    
    print(f"\n{'='*50}")
    print(f"Sample-Level Evaluation Complete")
    print(f"Total Samples Processed: {total_samples}")
    print(f"Total Responses Processed: {total_responses}")
    print(f"Samples with Processing Errors: {error_count}")
    if not detailed_results.empty:
        print(f"Correct Samples: {detailed_results['is_correct'].sum()}")
        print(f"Sample-Level Accuracy: {sample_accuracy:.4f} ({sample_accuracy*100:.2f}%)")
        total_correct_responses = detailed_results['num_correct_responses'].sum()
        total_all_responses = detailed_results['num_responses'].sum()
        response_accuracy = total_correct_responses / total_all_responses if total_all_responses > 0 else 0
        print(f"Response-Level Accuracy: {response_accuracy:.4f} ({response_accuracy*100:.2f}%)")
        print(f"Format Error Responses: {detailed_results['num_format_errors'].sum()}")
        
        # 打印整体指标
        print(f"\n{'='*50}")
        print(f"OVERALL METRICS")
        print(f"{'='*50}")
        print(f"Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Overall Precision: {metrics['micro']['precision']:.4f} ({metrics['micro']['precision']*100:.2f}%)")
        print(f"Overall Recall: {metrics['micro']['recall']:.4f} ({metrics['micro']['recall']*100:.2f}%)")
        print(f"Overall F1-Score: {metrics['micro']['f1']:.4f} ({metrics['micro']['f1']*100:.2f}%)")
        
        # 打印调试信息
        print(f"\n{'='*50}")
        print(f"DEBUG INFORMATION")
        print(f"{'='*50}")
        print(f"Total TP: {metrics['total_counts']['tp']}")
        print(f"Total FP: {metrics['total_counts']['fp']}")
        print(f"Total FN: {metrics['total_counts']['fn']}")
        print(f"Total Samples: {total_samples}")
        
        print(f"\nPer-Class Details:")
        for label, details in metrics['per_class_details'].items():
            print(f"  {label}:")
            print(f"    TP: {details['tp']}, FP: {details['fp']}, FN: {details['fn']}")
            print(f"    Precision: {details['precision']:.4f}")
            print(f"    Recall: {details['recall']:.4f}")
            print(f"    F1: {details['f1']:.4f}")
            print(f"    Support: {details['support']}")
        
        # 打印召回率相关指标
        print(f"\n{'='*50}")
        print(f"RECALL METRICS")
        print(f"{'='*50}")
        print(f"Macro Average:")
        print(f"  Precision: {metrics['macro']['precision']:.4f}")
        print(f"  Recall: {metrics['macro']['recall']:.4f}")
        print(f"  F1-Score: {metrics['macro']['f1']:.4f}")
        print(f"\nMicro Average:")
        print(f"  Precision: {metrics['micro']['precision']:.4f}")
        print(f"  Recall: {metrics['micro']['recall']:.4f}")
        print(f"  F1-Score: {metrics['micro']['f1']:.4f}")
        
        print(f"\nPer-Class Metrics:")
        for label, class_metrics in metrics['per_class'].items():
            print(f"  {label}:")
            print(f"    Precision: {class_metrics['precision']:.4f}")
            print(f"    Recall: {class_metrics['recall']:.4f}")
            print(f"    F1-Score: {class_metrics['f1']:.4f}")
            print(f"    Support: {class_metrics['support']}")
        
        print(f"\nDetailed Classification Report:")
        print(metrics['classification_report'])
        
        if 'data_source' in detailed_results.columns:
            print(f"\nAccuracy by Data Source:")
            source_accuracy = detailed_results.groupby('data_source')['is_correct'].agg(['count', 'sum', 'mean'])
            source_accuracy.columns = ['Total_Samples', 'Correct_Samples', 'Accuracy']
            print(source_accuracy)
        if 'ability' in detailed_results.columns:
            print(f"\nAccuracy by Ability:")
            ability_accuracy = detailed_results.groupby('ability')['is_correct'].agg(['count', 'sum', 'mean'])
            ability_accuracy.columns = ['Total_Samples', 'Correct_Samples', 'Accuracy']
            print(ability_accuracy)
    else:
        print("No valid samples evaluated.")
    print(f"{'='*50}\n")
    
    # 保存结果到文件
    if not detailed_results.empty:
        detailed_results.to_csv(output_paths['csv'], index=False)
        print(f"Sample-level results saved to: {output_paths['csv']}")
    else:
        print("No results to save.")
    
    if error_samples:
        with open(output_paths['error_json'], 'w', encoding='utf-8') as f:
            json.dump(error_samples, f, ensure_ascii=False, indent=2)
        print(f"Error samples saved to: {output_paths['error_json']}")
        print(f"Total error samples: {len(error_samples)}")
    else:
        print("No error samples to save.")
    
    if correct_samples_list:
        with open(output_paths['correct_json'], 'w', encoding='utf-8') as f:
            json.dump(correct_samples_list, f, ensure_ascii=False, indent=2)
        print(f"Correct samples saved to: {output_paths['correct_json']}")
        print(f"Total correct samples: {len(correct_samples_list)}")
    else:
        print("No correct samples to save.")
    
    if format_error_samples:
        with open(output_paths['format_error_json'], 'w', encoding='utf-8') as f:
            json.dump(format_error_samples, f, ensure_ascii=False, indent=2)
        print(f"Format error samples saved to: {output_paths['format_error_json']}")
        print(f"Total format error samples: {len(format_error_samples)}")
    else:
        print("No format error samples to save.")
    
    # 保存召回率指标到JSON
    with open(output_paths['metrics_json'], 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Recall metrics saved to: {output_paths['metrics_json']}")
    
    if error_samples:
        print(f"\nFound {len(error_samples)} incorrect samples. Sample errors:")
        sample_errors = error_samples[:3]
        for i, error in enumerate(sample_errors):
            print(f"\nError Sample {i+1}:")
            print(f"Sample Index: {error['sample_index']}")
            print(f"Data Source: {error['data_source']}")
            print(f"Ability: {error['ability']}")
            print(f"Ground Truth: {error['ground_truth']}")
            print(f"All Predictions: {error['predictions']}")
            print(f"Correct Predictions: {error['correct_predictions']}")
            print(f"Number of Responses: {error['num_responses']}")
            print("-"*50)
    else:
        print("\nAll samples were predicted correctly!") 