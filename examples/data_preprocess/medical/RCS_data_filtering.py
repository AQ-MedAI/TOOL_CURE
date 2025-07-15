#!/usr/bin/env python3
"""
医疗意图分类数据筛选和统计脚本

根据reward_sum字段将样本分为三类：
1. 全错的：reward_sum = -5
2. 全对的：reward_sum = 5  
3. 中间的：reward_sum在-5到5之间

统计维度：
1. 三类样本各自的ground_truth字段对应类别的占比
2. 三类样本各自的step字段对应的占比
"""

import json
import pandas as pd
from collections import Counter, defaultdict
from typing import Dict, List, Any
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib import rcParams

# 设置英文字体，确保图表标签正确显示
plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False

# 设置图表样式
sns.set_style("whitegrid")
try:
    plt.style.use('seaborn-v0_8')
except:
    plt.style.use('seaborn')

def load_jsonl_data(file_path: str) -> List[Dict[str, Any]]:
    """加载JSONL格式的数据"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        print(f"成功加载数据，共 {len(data)} 条")
        return data
    except Exception as e:
        print(f"加载数据失败: {e}")
        return []

def categorize_samples(data: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """根据reward_sum将样本分为三类"""
    categories = {
        "全错的": [],    # reward_sum = -5
        "全对的": [],    # reward_sum = 5
        "中间的": []     # reward_sum在-5到5之间
    }
    
    for sample in data:
        reward_sum = sample.get('reward_sum', 0)
        # reward_sum = int(reward_sum) * 5 # 确保reward_sum是整数
        
        if reward_sum == -5:
            categories["全错的"].append(sample)
        elif reward_sum == 5:
            categories["全对的"].append(sample)
        elif -5 < reward_sum < 5:
            categories["中间的"].append(sample)
        else:
            print(f"警告: 发现异常的reward_sum值: {reward_sum}")
    
    return categories

def analyze_ground_truth_distribution(categories: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, int]]:
    """分析三类样本的ground_truth分布"""
    results = {}
    
    for category_name, samples in categories.items():
        ground_truth_counts = Counter()
        for sample in samples:
            ground_truth = sample.get('ground_truth', '未知')
            ground_truth_counts[ground_truth] += 1
        
        results[category_name] = dict(ground_truth_counts)
    
    return results

def analyze_all_samples_ground_truth(data: List[Dict[str, Any]]) -> Dict[str, int]:
    """分析所有样本的ground_truth分布（未分类前）"""
    ground_truth_counts = Counter()
    for sample in data:
        ground_truth = sample.get('ground_truth', '未知')
        ground_truth_counts[ground_truth] += 1
    
    return dict(ground_truth_counts)

def analyze_step_distribution(categories: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[int, int]]:
    """分析三类样本的step分布"""
    results = {}
    
    for category_name, samples in categories.items():
        step_counts = Counter()
        for sample in samples:
            step = sample.get('step', 0)
            step_counts[step] += 1
        
        results[category_name] = dict(step_counts)
    
    return results

def calculate_percentages(distribution: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    """计算百分比分布"""
    percentages = {}
    
    for category_name, counts in distribution.items():
        total = sum(counts.values())
        if total == 0:
            percentages[category_name] = {}
            continue
        
        percentages[category_name] = {
            key: (value / total) * 100 
            for key, value in counts.items()
        }
    
    return percentages

def print_statistics(categories: Dict[str, List[Dict[str, Any]]], 
                    ground_truth_dist: Dict[str, Dict[str, int]],
                    step_dist: Dict[str, Dict[int, int]],
                    all_samples_ground_truth: Dict[str, int]):
    """打印统计结果"""
    print("=" * 60)
    print("医疗意图分类数据筛选统计结果")
    print("=" * 60)
    
    # 1. 样本数量统计
    print("\n1. 样本数量统计:")
    print("-" * 30)
    total_samples = sum(len(samples) for samples in categories.values())
    for category_name, samples in categories.items():
        count = len(samples)
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        print(f"{category_name}: {count} 条 ({percentage:.1f}%)")
    print(f"总计: {total_samples} 条")
    
    # 2. 所有样本的ground_truth分布统计（未分类前）
    print("\n2. 所有样本Ground Truth分布统计（未分类前）:")
    print("-" * 50)
    all_samples_total = sum(all_samples_ground_truth.values())
    if all_samples_total > 0:
        # 按数量排序
        sorted_all_items = sorted(all_samples_ground_truth.items(), key=lambda x: x[1], reverse=True)
        for intent, count in sorted_all_items:  # 显示所有意图类型
            percentage = (count / all_samples_total) * 100
            print(f"  {intent}: {count} 条 ({percentage:.1f}%)")
    print(f"总计: {all_samples_total} 条")
    
    # 3. 分类后各样本的ground_truth分布统计
    print("\n3. 分类后各样本Ground Truth分布统计:")
    print("-" * 40)
    ground_truth_percentages = calculate_percentages(ground_truth_dist)
    
    for category_name, counts in ground_truth_dist.items():
        print(f"\n{category_name} ({len(categories[category_name])} 条):")
        percentages = ground_truth_percentages[category_name]
        
        # 按数量排序
        sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        for intent, count in sorted_items:  # 显示所有意图类型
            percentage = percentages[intent]
            print(f"  {intent}: {count} 条 ({percentage:.1f}%)")
    
    # 4. step分布统计
    print("\n4. Step分布统计:")
    print("-" * 30)
    step_percentages = calculate_percentages(step_dist)
    
    for category_name, counts in step_dist.items():
        print(f"\n{category_name} ({len(categories[category_name])} 条):")
        percentages = step_percentages[category_name]
        
        # 按step排序
        sorted_items = sorted(counts.items(), key=lambda x: x[0])
        for step, count in sorted_items:
            percentage = percentages[step]
            print(f"  Step {step}: {count} 条 ({percentage:.1f}%)")

def save_categorized_data(categories: Dict[str, List[Dict[str, Any]]], output_dir: str):
    """保存分类后的数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    for category_name, samples in categories.items():
        if not samples:
            continue
            
        # 保存为JSONL格式
        output_file = os.path.join(output_dir, f"{category_name}_samples.jsonl")
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')
        
        print(f"已保存 {category_name} 样本到: {output_file} ({len(samples)} 条)")

def save_statistics_report(categories: Dict[str, List[Dict[str, Any]]], 
                          ground_truth_dist: Dict[str, Dict[str, int]],
                          step_dist: Dict[str, Dict[int, int]], 
                          all_samples_ground_truth: Dict[str, int],
                          output_dir: str):
    """保存统计报告"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建统计报告
    report_data = {
        "样本数量统计": {
            category: len(samples) 
            for category, samples in categories.items()
        },
        "ground_truth分布": ground_truth_dist,
        "step分布": step_dist,
        "所有样本ground_truth分布": all_samples_ground_truth
    }
    
    # 保存为JSON格式
    report_file = os.path.join(output_dir, "statistics_report.json")
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)
    
    print(f"已保存JSON统计报告到: {report_file}")
    
    # 生成Markdown报告
    md_report_file = os.path.join(output_dir, "statistics_report.md")
    generate_markdown_report(categories, ground_truth_dist, step_dist, all_samples_ground_truth, md_report_file)
    
    print(f"已保存Markdown统计报告到: {md_report_file}")

def generate_markdown_report(categories: Dict[str, List[Dict[str, Any]]], 
                           ground_truth_dist: Dict[str, Dict[str, int]],
                           step_dist: Dict[str, Dict[int, int]], 
                           all_samples_ground_truth: Dict[str, int],
                           output_file: str):
    """生成Markdown格式的统计报告"""
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入标题
        f.write("# 医疗意图分类数据筛选统计报告\n\n")
        f.write("---\n\n")
        
        # 1. 样本数量统计
        f.write("## 1. 样本数量统计\n\n")
        total_samples = sum(len(samples) for samples in categories.values())
        for category_name, samples in categories.items():
            count = len(samples)
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            f.write(f"- **{category_name}**: {count} 条 ({percentage:.1f}%)\n")
        f.write(f"\n**总计**: {total_samples} 条\n\n")
        
        # 添加样本数量分布饼图
        f.write("### 样本数量分布\n\n")
        f.write("![样本数量分布](sample_count_distribution.png)\n\n")
        
        # 2. 所有样本的ground_truth分布统计（未分类前）
        f.write("## 2. 所有样本Ground Truth分布统计（未分类前）\n\n")
        all_samples_total = sum(all_samples_ground_truth.values())
        if all_samples_total > 0:
            # 按数量排序
            sorted_all_items = sorted(all_samples_ground_truth.items(), key=lambda x: x[1], reverse=True)
            f.write("### 所有意图类型分布\n\n")
            f.write("| 排名 | 意图类型 | 样本数量 | 百分比 |\n")
            f.write("|------|----------|----------|--------|\n")
            for i, (intent, count) in enumerate(sorted_all_items, 1):
                percentage = (count / all_samples_total) * 100
                f.write(f"| {i} | {intent} | {count} | {percentage:.1f}% |\n")
        f.write(f"\n**总计**: {all_samples_total} 条\n\n")
        
        # 添加所有样本Ground Truth分布图
        f.write("### 所有样本Ground Truth分布图\n\n")
        f.write("![所有样本Ground Truth分布](all_samples_ground_truth_distribution.png)\n\n")
        
        # 3. 分类后各样本的ground_truth分布统计
        f.write("## 3. 分类后各样本Ground Truth分布统计\n\n")
        ground_truth_percentages = calculate_percentages(ground_truth_dist)
        
        for category_name, counts in ground_truth_dist.items():
            f.write(f"### {category_name} ({len(categories[category_name])} 条)\n\n")
            percentages = ground_truth_percentages[category_name]
            
            # 按数量排序
            sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
            f.write("| 排名 | 意图类型 | 样本数量 | 百分比 |\n")
            f.write("|------|----------|----------|--------|\n")
            for i, (intent, count) in enumerate(sorted_items, 1):
                percentage = percentages[intent]
                f.write(f"| {i} | {intent} | {count} | {percentage:.1f}% |\n")
            f.write("\n")
        
        # 添加分类后Ground Truth分布对比图
        f.write("### 分类后Ground Truth分布对比图\n\n")
        f.write("![分类后Ground Truth分布对比](categorized_ground_truth_comparison.png)\n\n")
        
        # 4. step分布统计
        f.write("## 4. Step分布统计\n\n")
        step_percentages = calculate_percentages(step_dist)
        
        for category_name, counts in step_dist.items():
            f.write(f"### {category_name} ({len(categories[category_name])} 条)\n\n")
            percentages = step_percentages[category_name]
            
            # 按step排序
            sorted_items = sorted(counts.items(), key=lambda x: x[0])
            f.write("| Step | 样本数量 | 百分比 |\n")
            f.write("|------|----------|--------|\n")
            for step, count in sorted_items:
                percentage = percentages[step]
                f.write(f"| {step} | {count} | {percentage:.1f}% |\n")
            f.write("\n")
        
        # 添加Step分布图
        f.write("### Step分布图\n\n")
        f.write("![Step分布](step_distribution.png)\n\n")
        
        # 5. Reward_sum分布统计
        f.write("## 5. Reward_sum分布统计\n\n")
        
        for category_name, samples in categories.items():
            f.write(f"### {category_name} ({len(samples)} 条)\n\n")
            if samples:
                reward_sums = [sample.get('reward_sum', 0) for sample in samples]
                mean_val = np.mean(reward_sums)
                std_val = np.std(reward_sums)
                min_val = np.min(reward_sums)
                max_val = np.max(reward_sums)
                
                f.write("| 统计指标 | 数值 |\n")
                f.write("|----------|------|\n")
                f.write(f"| 均值 | {mean_val:.2f} |\n")
                f.write(f"| 标准差 | {std_val:.2f} |\n")
                f.write(f"| 最小值 | {min_val} |\n")
                f.write(f"| 最大值 | {max_val} |\n")
                f.write("\n")
        
        # 添加Reward_sum分布图
        f.write("### Reward_sum分布图（所有样本）\n\n")
        f.write("![Reward_sum分布](reward_sum_distribution.png)\n\n")
        
        # 6. 详细统计信息
        f.write("## 6. 详细统计信息\n\n")
        
        # 全错的样本详细信息
        f.write("### 全错样本详细信息\n\n")
        wrong_samples = categories["全错的"]
        if wrong_samples:
            f.write(f"**总数量**: {len(wrong_samples)} 条\n\n")
            
            # 统计reward_sum分布
            reward_counts = Counter(sample.get('reward_sum', 0) for sample in wrong_samples)
            f.write("**Reward_sum分布**:\n\n")
            f.write("| Reward_sum | 样本数量 | 百分比 |\n")
            f.write("|------------|----------|--------|\n")
            for reward, count in sorted(reward_counts.items()):
                percentage = (count / len(wrong_samples)) * 100
                f.write(f"| {reward} | {count} | {percentage:.1f}% |\n")
            f.write("\n")
        
        # 全对的样本详细信息
        f.write("### 全对样本详细信息\n\n")
        correct_samples = categories["全对的"]
        if correct_samples:
            f.write(f"**总数量**: {len(correct_samples)} 条\n\n")
            
            # 统计reward_sum分布
            reward_counts = Counter(sample.get('reward_sum', 0) for sample in correct_samples)
            f.write("**Reward_sum分布**:\n\n")
            f.write("| Reward_sum | 样本数量 | 百分比 |\n")
            f.write("|------------|----------|--------|\n")
            for reward, count in sorted(reward_counts.items()):
                percentage = (count / len(correct_samples)) * 100
                f.write(f"| {reward} | {count} | {percentage:.1f}% |\n")
            f.write("\n")
        
        # 中间样本详细信息
        f.write("### 中间样本详细信息\n\n")
        middle_samples = categories["中间的"]
        if middle_samples:
            f.write(f"**总数量**: {len(middle_samples)} 条\n\n")
            
            # 统计reward_sum分布
            reward_counts = Counter(sample.get('reward_sum', 0) for sample in middle_samples)
            f.write("**Reward_sum分布**:\n\n")
            f.write("| Reward_sum | 样本数量 | 百分比 |\n")
            f.write("|------------|----------|--------|\n")
            for reward, count in sorted(reward_counts.items()):
                percentage = (count / len(middle_samples)) * 100
                f.write(f"| {reward} | {count} | {percentage:.1f}% |\n")
            f.write("\n")
        
        # 7. 总结和建议
        f.write("## 7. 总结和建议\n\n")
        f.write("### 数据质量分析\n\n")
        
        # 计算准确率
        correct_count = len(categories["全对的"])
        total_count = sum(len(samples) for samples in categories.values())
        accuracy = (correct_count / total_count) * 100 if total_count > 0 else 0
        
        f.write(f"- **整体准确率**: {accuracy:.1f}% ({correct_count}/{total_count})\n")
        f.write(f"- **全错样本比例**: {(len(categories['全错的']) / total_count) * 100:.1f}%\n")
        f.write(f"- **中间样本比例**: {(len(categories['中间的']) / total_count) * 100:.1f}%\n\n")
        
        f.write("### 改进建议\n\n")
        f.write("1. **重点关注全错样本**：分析这些样本的特征，找出模型容易出错的模式\n")
        f.write("2. **优化中间样本**：这些样本有改进空间，可以通过调整训练策略提升\n")
        f.write("3. **数据平衡**：检查各意图类型的分布是否均衡，必要时进行数据增强\n")
        f.write("4. **模型调优**：根据Step分布分析，优化训练轮次和参数设置\n\n")
        
        f.write("---\n\n")
        f.write("*报告生成时间: " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + "*\n")

def create_statistics_plots(categories: Dict[str, List[Dict[str, Any]]], 
                           ground_truth_dist: Dict[str, Dict[str, int]],
                           step_dist: Dict[str, Dict[int, int]], 
                           all_samples_ground_truth: Dict[str, int],
                           data: List[Dict[str, Any]],
                           output_dir: str):
    """创建统计图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置图表大小和DPI
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['figure.dpi'] = 300
    
    # 1. 样本数量分布饼图
    create_sample_count_pie_chart(categories, output_dir)
    
    # 2. 所有样本Ground Truth分布柱状图
    create_all_samples_ground_truth_bar_chart(all_samples_ground_truth, output_dir)
    
    # 3. 分类后各样本Ground Truth分布对比图
    create_categorized_ground_truth_comparison(categories, ground_truth_dist, output_dir)
    
    # 4. Step分布柱状图
    create_step_distribution_chart(categories, step_dist, output_dir)
    
    # 5. Reward_sum分布直方图（所有样本）
    create_reward_sum_distribution_chart(data, output_dir)
    
    print("统计图表已生成完成！")

def create_sample_count_pie_chart(categories: Dict[str, List[Dict[str, Any]]], output_dir: str):
    """创建样本数量分布饼图"""
    # 将中文标签映射为英文
    label_mapping = {
        "全错的": "All Wrong",
        "全对的": "All Correct", 
        "中间的": "Partial"
    }
    
    labels = [label_mapping.get(cat, cat) for cat in categories.keys()]
    sizes = [len(samples) for samples in categories.values()]
    colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']
    
    plt.figure(figsize=(10, 8))
    plt.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
    plt.title('Sample Count Distribution', fontsize=16, fontweight='bold', pad=20)
    plt.axis('equal')
    
    # 添加图例
    plt.legend(labels, loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sample_count_distribution.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()

def create_all_samples_ground_truth_bar_chart(all_samples_ground_truth: Dict[str, int], output_dir: str):
    """创建所有样本Ground Truth分布柱状图"""
    # 按数量排序，显示所有意图类型
    sorted_items = sorted(all_samples_ground_truth.items(), key=lambda x: x[1], reverse=True)
    intents, counts = zip(*sorted_items)
    
    # 根据意图类型数量调整图表大小
    fig_width = max(14, len(intents) * 0.4)  # 每个意图类型0.4英寸宽度
    plt.figure(figsize=(fig_width, 8))
    bars = plt.bar(range(len(intents)), counts, color='skyblue', alpha=0.7)
    
    # 添加数值标签
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01, 
                str(count), ha='center', va='bottom', fontsize=8)
    
    plt.title('All Samples Ground Truth Distribution (All Intent Types)', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Intent Types (Ranked by Count)', fontsize=12)
    plt.ylabel('Sample Count', fontsize=12)
    
    # 使用数字标签避免中文字体问题
    plt.xticks(range(len(intents)), [f'#{i+1}' for i in range(len(intents))], rotation=45, ha='right', fontsize=8)
    plt.grid(axis='y', alpha=0.3)
    
    # 添加图例说明
    plt.figtext(0.02, 0.02, f'Total Intent Types: {len(intents)}\nTop 5: {", ".join(intents[:5])}', 
                fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_samples_ground_truth_distribution.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()

def create_categorized_ground_truth_comparison(categories: Dict[str, List[Dict[str, Any]]], 
                                              ground_truth_dist: Dict[str, Dict[str, int]], 
                                              output_dir: str):
    """创建分类后各样本Ground Truth分布对比图"""
    # 选择所有意图类型
    all_intents = set()
    for counts in ground_truth_dist.values():
        all_intents.update(counts.keys())
    
    # 统计每个意图类型在各分类中的数量，按总数排序
    all_intents_sorted = sorted(all_intents, key=lambda x: sum(counts.get(x, 0) for counts in ground_truth_dist.values()), reverse=True)
    
    # 准备数据
    category_names = list(categories.keys())
    x = np.arange(len(all_intents_sorted))
    width = 0.25
    
    # 根据意图类型数量调整图表大小
    fig_width = max(16, len(all_intents_sorted) * 0.3)  # 每个意图类型0.3英寸宽度
    fig, ax = plt.subplots(figsize=(fig_width, 8))
    
    # 将中文标签映射为英文
    label_mapping = {
        "全错的": "All Wrong",
        "全对的": "All Correct", 
        "中间的": "Partial"
    }
    
    for i, category in enumerate(category_names):
        counts = [ground_truth_dist[category].get(intent, 0) for intent in all_intents_sorted]
        ax.bar(x + i*width, counts, width, label=label_mapping.get(category, category), alpha=0.8)
    
    ax.set_title('Categorized Ground Truth Distribution Comparison (All Intent Types)', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Intent Types (Ranked by Total Count)', fontsize=12)
    ax.set_ylabel('Sample Count', fontsize=12)
    ax.set_xticks(x + width)
    
    # 使用数字标签避免中文字体问题
    ax.set_xticklabels([f'#{i+1}' for i in range(len(all_intents_sorted))], rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 添加图例说明
    fig.text(0.02, 0.02, f'Total Intent Types: {len(all_intents_sorted)}\nTop 5: {", ".join(all_intents_sorted[:5])}', 
             fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'categorized_ground_truth_comparison.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()

def create_step_distribution_chart(categories: Dict[str, List[Dict[str, Any]]], 
                                  step_dist: Dict[str, Dict[int, int]], 
                                  output_dir: str):
    """创建Step分布柱状图"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    category_names = list(categories.keys())
    colors = ['#ff6b6b', '#4ecdc4', '#45b7d1']
    
    # 将中文标签映射为英文
    label_mapping = {
        "全错的": "All Wrong",
        "全对的": "All Correct", 
        "中间的": "Partial"
    }
    
    for i, (category, color) in enumerate(zip(category_names, colors)):
        if category in step_dist and step_dist[category]:
            steps = sorted(step_dist[category].keys())
            counts = [step_dist[category][step] for step in steps]
            
            axes[i].bar(steps, counts, color=color, alpha=0.7)
            axes[i].set_title(f'{label_mapping.get(category, category)} Step Distribution', fontsize=14, fontweight='bold')
            axes[i].set_xlabel('Step', fontsize=12)
            axes[i].set_ylabel('Sample Count', fontsize=12)
            axes[i].grid(axis='y', alpha=0.3)
            
            # 添加数值标签
            for step, count in zip(steps, counts):
                axes[i].text(step, count + max(counts)*0.01, str(count), 
                           ha='center', va='bottom', fontsize=10)
        else:
            axes[i].text(0.5, 0.5, 'No Data', ha='center', va='center', 
                        transform=axes[i].transAxes, fontsize=14)
            axes[i].set_title(f'{label_mapping.get(category, category)} Step Distribution', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'step_distribution.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()

def create_reward_sum_distribution_chart(data: List[Dict[str, Any]], output_dir: str):
    """创建Reward_sum分布直方图（所有样本）"""
    # 提取所有样本的reward_sum
    reward_sums = [sample.get('reward_sum', 0) for sample in data]
    
    plt.figure(figsize=(12, 8))
    plt.hist(reward_sums, bins=50, color='skyblue', alpha=0.7, edgecolor='black')
    plt.title('All Samples Reward_sum Distribution', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Reward_sum', fontsize=12)
    plt.ylabel('Sample Count', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    # 添加统计信息
    mean_val = np.mean(reward_sums)
    std_val = np.std(reward_sums)
    min_val = np.min(reward_sums)
    max_val = np.max(reward_sums)
    
    stats_text = f'Mean: {mean_val:.2f}\nStd: {std_val:.2f}\nMin: {min_val}\nMax: {max_val}'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'reward_sum_distribution.png'), 
                bbox_inches='tight', dpi=300)
    plt.close()

def main():
    """主函数"""
    # 配置路径
    input_file = "/Users/zhangjie/codespace/test/verl/data/intention/medical_intent_reward_sum_v3_corrected.jsonl"
    output_dir = "/Users/zhangjie/codespace/test/verl/data/intention/filtered_data_v3"
    
    print("开始处理医疗意图分类数据筛选...")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    
    # 检查输入文件
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        return
    
    # 加载数据
    data = load_jsonl_data(input_file)
    if not data:
        print("没有数据被加载")
        return
    
    # 分类样本
    print("\n开始分类样本...")
    categories = categorize_samples(data)
    
    # 分析分布
    print("分析所有样本ground_truth分布...")
    all_samples_ground_truth = analyze_all_samples_ground_truth(data)
    
    print("分析分类后ground_truth分布...")
    ground_truth_dist = analyze_ground_truth_distribution(categories)
    
    print("分析step分布...")
    step_dist = analyze_step_distribution(categories)
    
    # 打印统计结果
    print_statistics(categories, ground_truth_dist, step_dist, all_samples_ground_truth)
    
    # 保存分类后的数据
    print("\n保存分类后的数据...")
    save_categorized_data(categories, output_dir)
    
    # 保存统计报告
    print("保存统计报告...")
    save_statistics_report(categories, ground_truth_dist, step_dist, all_samples_ground_truth, output_dir)
    
    # 生成统计图表
    print("生成统计图表...")
    create_statistics_plots(categories, ground_truth_dist, step_dist, all_samples_ground_truth, data, output_dir)
    
    print("\n数据处理完成！")
    print(f"所有文件已保存到: {output_dir}")
    print("生成的文件包括:")
    print("  - 全错的_samples.jsonl: 全错样本数据")
    print("  - 全对的_samples.jsonl: 全对样本数据") 
    print("  - 中间的_samples.jsonl: 中间样本数据")
    print("  - statistics_report.json: JSON格式统计报告")
    print("  - statistics_report.md: Markdown格式统计报告（包含图表）")
    print("  - sample_count_distribution.png: 样本数量分布饼图")
    print("  - all_samples_ground_truth_distribution.png: 所有样本Ground Truth分布柱状图")
    print("  - categorized_ground_truth_comparison.png: 分类后Ground Truth分布对比图")
    print("  - step_distribution.png: Step分布柱状图")
    print("  - reward_sum_distribution.png: Reward_sum分布直方图")
    print("\n推荐查看: statistics_report.md - 包含完整统计结果和可视化图表")

if __name__ == "__main__":
    main()
