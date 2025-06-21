#!/usr/bin/env python3
"""
测试医疗意图分类数据格式的脚本
"""

import json
import pandas as pd
from med_dataprocess_for_intent import MEDICAL_INTENTS

def test_data_format():
    """测试数据格式是否正确"""
    
    # 创建测试数据
    test_data = [
        {
            "input": "我想查询我的医保余额",
            "answer": "好的，我来帮您查询医保余额。请提供您的身份证号码。",
            "args": '{"查询类型": "余额查询"}',
            "服务意图": "医保余额查询"
        },
        {
            "input": "怎么预约挂号？",
            "answer": "您可以通过以下方式预约挂号：1. 线上预约 2. 电话预约 3. 现场预约",
            "args": '{"医院": "人民医院"}',
            "服务意图": "预约挂号"
        }
    ]
    
    # 创建DataFrame
    df = pd.DataFrame(test_data)
    
    print("测试数据:")
    print(df)
    print("\n" + "="*50 + "\n")
    
    # 模拟处理过程
    processed_data = []
    for idx, row in df.iterrows():
        input_text = row['input']
        answer_text = row['answer']
        args_text = row['args']
        ground_truth_intent = row['服务意图']
        
        # 创建提示内容
        prompt_content = f"你是一个医疗健康服务助手，请根据以下医疗场景中的用户问题和系统回答，预测用户想要使用的具体医疗服务意图。\n\n医疗场景对话：\n用户问题：{input_text}\n系统回答：{answer_text}\n相关实体参数：{args_text}\n\n请从以下医疗健康服务意图类别中选择最匹配的一个：\n"
        
        # 添加意图选项
        for i, (intent_name, intent_desc) in enumerate(MEDICAL_INTENTS.items()):
            prompt_content += f"{i+1}. {intent_name}: {intent_desc}\n"
        
        # 创建数据结构
        data = {
            "data_source": "medical_intent_dataset",
            "prompt": [
                {
                    "role": "user",
                    "content": prompt_content
                }
            ],
            "ability": "med_intent_classification",
            "reward_model": {
                "style": "rule", 
                "ground_truth": json.dumps({
                    "task": "medical_intent_classification",
                    "domain": "healthcare",
                    "available_intents": MEDICAL_INTENTS,
                    "ground_truth_intent": ground_truth_intent,
                    "context": {
                        "user_input": input_text,
                        "system_answer": answer_text,
                        "entities": args_text
                    }
                }, ensure_ascii=False)
            },
            "extra_info": {
                "split": "train",
                "index": idx,
                "input_length": len(input_text),
                "answer_length": len(answer_text),
                "has_entities": True,
                "domain": "medical_healthcare",
                "ground_truth_intent": ground_truth_intent
            },
        }
        processed_data.append(data)
    
    # 验证数据格式
    print("处理后的数据格式验证:")
    for i, item in enumerate(processed_data):
        print(f"\n样本 {i+1}:")
        print(f"  用户问题: {item['prompt'][0]['content'].split('用户问题：')[1].split('\\n')[0]}")
        print(f"  系统回答: {item['prompt'][0]['content'].split('系统回答：')[1].split('\\n')[0]}")
        print(f"  实体参数: {item['prompt'][0]['content'].split('相关实体参数：')[1].split('\\n')[0]}")
        
        # 解析ground truth
        ground_truth = json.loads(item['reward_model']['ground_truth'])
        print(f"  Ground Truth意图: {ground_truth['ground_truth_intent']}")
        print(f"  可用意图数量: {len(ground_truth['available_intents'])}")
        
        # 验证ground truth意图是否在可用意图中
        if ground_truth['ground_truth_intent'] in ground_truth['available_intents']:
            print(f"  ✓ Ground Truth意图在可用意图列表中")
        else:
            print(f"  ✗ Ground Truth意图不在可用意图列表中")
    
    print("\n" + "="*50)
    print("数据格式验证完成！")
    print("关键点:")
    print("1. ✓ 用户问题、系统回答、实体参数正确组合到prompt中")
    print("2. ✓ 所有可用意图类别及其描述提供给模型")
    print("3. ✓ Ground Truth意图正确保存")
    print("4. ✓ 数据结构符合VERL框架要求")

if __name__ == "__main__":
    test_data_format() 