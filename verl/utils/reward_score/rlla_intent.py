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
    - 格式分：只有严格一行且为Action: [...]且无重复tool才为1，否则为0
    - 准确分：ground_truth_intent为list，预测正确一个得1/n分，依次累加，预测错误不得分
    - 总分：格式正确且预测全对为1，格式正确但部分/全部错误为accuracy_score，格式错误时final_score=-1.0+accuracy_score*0.5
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

    # 检查是否有重复tool
    if has_correct_format and isinstance(predicted_intent, list):
        if len(predicted_intent) != len(set(predicted_intent)):
            has_correct_format = False  # 有重复，视为格式错误

    format_score = 1.0 if has_correct_format else 0.0

    # 新的 accuracy_score 逻辑 - 使用F1-score避免过度预测
    if has_correct_format or (isinstance(predicted_intent, list) and isinstance(ground_truth_intent, list) and len(ground_truth_intent) > 0):
        # 计算精确度和召回率
        correct = sum([1 for tool in predicted_intent if tool in ground_truth_intent]) if isinstance(predicted_intent, list) else 0
        recall = correct / len(ground_truth_intent) if len(ground_truth_intent) > 0 else 0.0
        precision = correct / len(predicted_intent) if isinstance(predicted_intent, list) and len(predicted_intent) > 0 else 0.0
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        prediction_ratio = len(predicted_intent) / len(ground_truth_intent) if isinstance(predicted_intent, list) and len(ground_truth_intent) > 0 else float('inf')
        if prediction_ratio > 2.0:
            penalty = min(0.3, (prediction_ratio - 2.0) * 0.1)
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
        if accuracy_score == 0:
            final_score = -1.0
        else:
            final_score = -1.0 + accuracy_score * 0.5  # 最高-0.5，最低-1.0

    return {
        "score": final_score,
        "format_score": format_score,
        "accuracy_score": accuracy_score,
    }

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
                "score": 0.6666666666666666,  # F1-score = 2*(0.5*1.0)/(0.5+1.0) = 0.67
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
                "score": 0.5,  # F1-score = 2*(0.5*0.5)/(0.5+0.5) = 0.5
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
                "score": 0.5214285714285715,  # F1-score约为0.52，有过度预测惩罚
                "format_score": 1.0,
                "accuracy_score": 0.5214285714285715,
            }
        },
        {
            "name": "精确度测试 - 预测正确但过多",
            "response": "Action: [\"A\", \"B\", \"C\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.8,  # F1-score约为0.8
                "format_score": 1.0,
                "accuracy_score": 0.8,
            }
        },
        {
            "name": "召回率测试 - 预测不足",
            "response": "Action: [\"A\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 0.6666666666666666,  # F1-score为0.67
                "format_score": 1.0,
                "accuracy_score": 0.6666666666666666,
            }
        },
        {
            "name": "完美预测",
            "response": "Action: [\"A\", \"B\"]",
            "ground_truth": json.dumps({"ground_truth_intent": ["A", "B"]}),
            "expected_reward": {
                "score": 1.0,  # F1-score为1.0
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
    test_reward_calculation()