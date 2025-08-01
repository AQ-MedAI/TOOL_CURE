import json
import re

def check_response_format_v2(response_str):
    # 允许多行，只要有一行是 Action: [...] 格式即可
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    action_lines = [line for line in lines if re.match(r'^Action:\s*(\[.*\])$', line)]
    if len(action_lines) == 1:
        # 只要有且仅有一行 Action: [...]，就判为格式正确
        return True
    return False

def extract_action_from_response_v2(response_str):
    # 提取所有 Action: [...] 行，返回第一个或最后一个
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    for line in lines[::-1]:  # 从后往前找
        match = re.match(r'^Action:\s*(\[.*\])$', line)
        if match:
            try:
                parsed = json.loads(match.group(1))
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                return None
    return None

def compute_score(solution_str, ground_truth):
    """
    评分逻辑：
    - 格式分：只有严格一行且为Action: [...]才为1，否则为0
    - 准确分：使用F1-score平衡精确度和召回率，避免过度预测
    - 总分：格式正确且预测全对为1，格式正确但部分/全部错误为accuracy_score，格式错误为-1
    """
    # Parse ground truth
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

    has_correct_format = check_response_format_v2(solution_str)
    predicted_intent = extract_action_from_response_v2(solution_str)

    format_score = 1.0 if has_correct_format else 0.0

    # 新的 accuracy_score 逻辑 - 使用F1-score避免过度预测
    if has_correct_format and isinstance(predicted_intent, list) and isinstance(ground_truth_intent, list) and len(ground_truth_intent) > 0:
        # 计算精确度和召回率
        correct = sum([1 for tool in predicted_intent if tool in ground_truth_intent])
        
        # 召回率 = 正确预测数 / 真实标签总数
        recall = correct / len(ground_truth_intent) if len(ground_truth_intent) > 0 else 0.0
        
        # 精确度 = 正确预测数 / 预测标签总数
        precision = correct / len(predicted_intent) if len(predicted_intent) > 0 else 0.0
        
        # 使用F1-score平衡精确度和召回率
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
            
        # 添加过度预测惩罚：如果预测数量远大于真实数量，给予额外惩罚
        prediction_ratio = len(predicted_intent) / len(ground_truth_intent) if len(ground_truth_intent) > 0 else float('inf')
        if prediction_ratio > 2.0:  # 预测数量超过真实数量的2倍
            penalty = min(0.3, (prediction_ratio - 2.0) * 0.1)  # 最多惩罚0.3分
            f1_score = max(0.0, f1_score - penalty)
            
        accuracy_score = f1_score
    else:
        accuracy_score = 0.0

    # 总分逻辑
    if has_correct_format:
        if accuracy_score == 1.0:
            final_score = 1.0
        elif accuracy_score > 0:
            final_score = accuracy_score
        else:
            final_score = -0.5
    else:
        final_score = -1.0

    return {
        "score": final_score,
        "format_score": format_score,
        "accuracy_score": accuracy_score,
    }

def analyze_score_meaning():
    """
    分析新F1-score评分逻辑下各个分数段的含义
    """
    print("=== F1-Score评分逻辑分析 ===")
    print()
    
    print("📊 分数段分析：")
    print()
    
    print("🎯 1.0分 - 完美预测")
    print("   - 格式正确 + F1-score = 1.0")
    print("   - 含义：预测的工具列表与真实标签完全匹配")
    print("   - 示例：真实标签[A,B]，预测[A,B]")
    print()
    
    print("📈 0.8-0.99分 - 优秀预测")
    print("   - 格式正确 + 高F1-score")
    print("   - 含义：预测基本准确，可能有轻微过度预测")
    print("   - 示例：真实标签[A,B]，预测[A,B,C] (F1=0.8)")
    print()
    
    print("📊 0.6-0.79分 - 良好预测")
    print("   - 格式正确 + 中等F1-score")
    print("   - 含义：预测部分正确，存在一定偏差")
    print("   - 示例：真实标签[A,B]，预测[A] (F1=0.67)")
    print("   - 示例：真实标签[A,B]，预测[A,C] (F1=0.5)")
    print()
    
    print("⚠️ 0.4-0.59分 - 问题预测")
    print("   - 格式正确 + 较低F1-score")
    print("   - 含义：存在明显问题，可能是过度预测或预测不足")
    print("   - 示例：真实标签[A,B]，预测[A,B,C,D,E] (F1=0.52)")
    print("   - 示例：真实标签[A,B,C]，预测[A] (F1=0.4)")
    print()
    
    print("❌ 0.1-0.39分 - 严重问题")
    print("   - 格式正确 + 很低F1-score")
    print("   - 含义：预测质量很差，可能是随机预测或严重过度预测")
    print("   - 示例：真实标签[A,B]，预测[C,D,E,F] (F1=0.0)")
    print()
    
    print("🚫 0分 - 完全错误")
    print("   - 格式正确 + F1-score = 0")
    print("   - 含义：预测的工具与真实标签完全不匹配")
    print("   - 示例：真实标签[A,B]，预测[C,D]")
    print()
    
    print("💥 -0.5分 - 格式正确但预测全错")
    print("   - 格式正确 + 预测完全错误")
    print("   - 含义：模型理解了任务格式，但预测内容完全错误")
    print("   - 示例：真实标签[A,B]，预测[C,D]")
    print()
    
    print("💣 -1.0分 - 格式错误")
    print("   - 格式错误")
    print("   - 含义：模型没有理解任务要求，输出格式不正确")
    print("   - 示例：多个Action行、缺少Action前缀、空响应等")
    print()
    
    print("🔍 F1-Score计算示例：")
    print()
    
    examples = [
        {
            "name": "完美预测",
            "predicted": ["A", "B"],
            "ground_truth": ["A", "B"],
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0
        },
        {
            "name": "过度预测",
            "predicted": ["A", "B", "C", "D", "E"],
            "ground_truth": ["A", "B"],
            "precision": 0.4,
            "recall": 1.0,
            "f1": 0.57
        },
        {
            "name": "预测不足",
            "predicted": ["A"],
            "ground_truth": ["A", "B"],
            "precision": 1.0,
            "recall": 0.5,
            "f1": 0.67
        },
        {
            "name": "部分正确",
            "predicted": ["A", "C"],
            "ground_truth": ["A", "B"],
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5
        },
        {
            "name": "完全错误",
            "predicted": ["C", "D"],
            "ground_truth": ["A", "B"],
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0
        }
    ]
    
    for example in examples:
        print(f"📋 {example['name']}:")
        print(f"   预测: {example['predicted']}")
        print(f"   真实: {example['ground_truth']}")
        print(f"   精确度: {example['precision']:.2f}")
        print(f"   召回率: {example['recall']:.2f}")
        print(f"   F1-Score: {example['f1']:.2f}")
        print()

def test_reward_calculation():
    print("=== Testing MetaTool Tool-Selection Action-only Reward Calculation Logic ===")
    test_cases = [
        {
            "name": "Correct format and correct answer",
            "response": "Action: [\"timeport\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["timeport"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Correct format but wrong answer",
            "response": "Action: [\"Chess\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["timeport"]}),
            "expected_reward": {
                "score": -0.5,
                "format_score": 1.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (extra line)",
            "response": "Action: [\"timeport\"]\nAction: [\"Chess\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["timeport"]}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (missing Action)",
            "response": "[\"timeport\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["timeport"]}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Empty response",
            "response": "",
            "ground_truth": json.dumps({"ground_truth_intent": ["timeport"]}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Correct format and answer is NONE",
            "response": "Action: [\"NONE\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["NONE"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Multiple tools, all correct",
            "response": "Action: [\"A\", \"B\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Multiple tools, partial correct",
            "response": "Action: [\"A\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.6666666666666666,
                "format_score": 1.0,
                "accuracy_score": 0.6666666666666666,
            }
        },
        {
            "name": "Multiple tools, all wrong",
            "response": "Action: [\"C\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": -0.5,
                "format_score": 1.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Multiple tools, one correct, one wrong",
            "response": "Action: [\"A\", \"C\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.5,
                "format_score": 1.0,
                "accuracy_score": 0.5,
            }
        },
        {
            "name": "思考内容+Action",
            "response": "<think>\n思考内容\n</think>\nAction: [\"A\", \"B\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "多行无关内容+Action",
            "response": "无关内容\nAction: [\"A\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "多个Action行",
            "response": "<think>xxx</think>\nAction: [\"A\"]\nAction: [\"B\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A"]}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "只有思考内容无Action",
            "response": "<think>xxx</think>",
            "ground_truth": json.dumps({"ground_truth_intent": ["A"]}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "过度预测测试 - 预测所有可能标签",
            "response": "Action: [\"A\", \"B\", \"C\", \"D\", \"E\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.5214285714285715,
                "format_score": 1.0,
                "accuracy_score": 0.5214285714285715,
            }
        },
        {
            "name": "精确度测试 - 预测正确但过多",
            "response": "Action: [\"A\", \"B\", \"C\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.8,
                "format_score": 1.0,
                "accuracy_score": 0.8,
            }
        },
        {
            "name": "召回率测试 - 预测不足",
            "response": "Action: [\"A\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.6666666666666666,
                "format_score": 1.0,
                "accuracy_score": 0.6666666666666666,
            }
        },
        {
            "name": "完美预测",
            "response": "Action: [\"A\", \"B\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
    ]
    for i, case in enumerate(test_cases, 1):
        result = compute_score(case["response"], case["ground_truth"])
        print(f"Test {i}: {case['name']}")
        print(f"  Response: {repr(case['response'])}")
        print(f"  Ground truth: {case['ground_truth']}")
        print(f"  Score: {result['score']} (expected {case['expected_reward']['score']})")
        print(f"  Format score: {result['format_score']} (expected {case['expected_reward']['format_score']})")
        print(f"  Accuracy score: {result['accuracy_score']} (expected {case['expected_reward']['accuracy_score']})")
        print("  PASS" if result == case["expected_reward"] else "  FAIL")
        print()
    print("=== MetaTool Tool-Selection Action-only Reward Calculation Test Complete ===")

if __name__ == "__main__":
    analyze_score_meaning()
    print("\n" + "="*80 + "\n")
    test_reward_calculation() 