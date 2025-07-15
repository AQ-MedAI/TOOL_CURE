import re
import json

def check_response_format(response_str):
    """只检查最后两行是否为Thought:和Action:，忽略<think>标签内容"""
    if not response_str or not isinstance(response_str, str):
        return False
    # 去除<think>...</think>内容
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    # 过滤掉<think>...</think>块
    filtered = []
    in_think = False
    for line in lines:
        if "<think>" in line:
            in_think = True
            # 如果同一行有</think>，立即结束think块
            if "</think>" in line:
                in_think = False
            continue
        if "</think>" in line:
            in_think = False
            continue
        if not in_think:
            filtered.append(line)
    # 只看最后两行
    if len(filtered) < 2:
        return False
    return filtered[-2].startswith("Thought:") and filtered[-1].startswith("Action:")

def extract_action_from_response(response_str):
    """
    提取Action: ...行内容，忽略<think>标签
    """
    if not response_str or not isinstance(response_str, str):
        return None
    # 去除<think>...</think>内容
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    # 过滤掉<think>...</think>块
    filtered = []
    in_think = False
    for line in lines:
        if "<think>" in line:
            in_think = True
            # 如果同一行有</think>，立即结束think块
            if "</think>" in line:
                in_think = False
            continue
        if "</think>" in line:
            in_think = False
            continue
        if not in_think:
            filtered.append(line)
    # 从后往前找Action行
    for line in reversed(filtered):
        if line.startswith("Action:"):
            return line[len("Action:"):].strip()
    return None

def compute_score(solution_str, ground_truth):
    """
    评分逻辑：
    - 格式分：最后两行为Thought:和Action:才为1，否则为0
    - 准确分：格式正确且Action与ground_truth一致为1，否则为0
    - 总分：格式正确且预测正确为1，格式正确但预测错误为-0.5，格式错误为-1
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

    has_correct_format = check_response_format(solution_str)
    predicted_intent = extract_action_from_response(solution_str)

    format_score = 1.0 if has_correct_format else 0.0
    accuracy_score = 1.0 if (has_correct_format and predicted_intent == ground_truth_intent) else 0.0

    if has_correct_format:
        if predicted_intent == ground_truth_intent:
            final_score = 1.0
        else:
            final_score = -0.5
    else:
        final_score = -1.0

    return {
        "score": final_score,
        "format_score": format_score,
        "accuracy_score": accuracy_score,
    }

def test_reward_calculation():
    print("=== Testing MetaTool Tool-Selection MultiWOZ-style Reward Calculation Logic ===")
    test_cases = [
        {
            "name": "Correct format and correct answer",
            "response": "Thought: I need to find the timeport tool\nAction: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Correct format with think tags",
            "response": "<think>I need to analyze this request</think>\nThought: I need to find the timeport tool\nAction: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Correct format but wrong answer",
            "response": "Thought: I need to find a tool\nAction: Chess",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -0.5,
                "format_score": 1.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (missing Thought)",
            "response": "Action: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (missing Action)",
            "response": "Thought: I need to find the timeport tool",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (extra lines)",
            "response": "Thought: I need to find the timeport tool\nAction: timeport\nExtra line",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Empty response",
            "response": "",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Correct format and answer is NONE",
            "response": "Thought: No tool needed\nAction: NONE",
            "ground_truth": json.dumps({"ground_truth_intent": "NONE"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Complex think tags on same line",
            "response": "<think>Analysis</think>\nThought: I need to find the timeport tool\nAction: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Multiple think blocks",
            "response": "<think>First analysis</think>\nThought: I need to find the timeport tool\n<think>Second analysis</think>\nAction: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Think tags with content on same line",
            "response": "<think>I need to analyze this request carefully</think>\nThought: I need to find the timeport tool\nAction: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        }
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
    print("=== MetaTool Tool-Selection MultiWOZ-style Reward Calculation Test Complete ===")

if __name__ == "__main__":
    test_reward_calculation() 