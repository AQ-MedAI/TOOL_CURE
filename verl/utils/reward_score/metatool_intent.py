import re
import json

def check_response_format(response_str):
    """
    只检查是否严格只有一行，且为Action: xxx格式
    """
    if not response_str or not isinstance(response_str, str):
        return False
    lines = [line.strip() for line in response_str.strip().splitlines() if line.strip()]
    if len(lines) != 1:
        return False
    return bool(re.match(r'^Action:\s*[\w\-]+$', lines[0], re.IGNORECASE))

def extract_action_from_response(response_str):
    """
    只提取Action: ...行内容
    """
    if not response_str or not isinstance(response_str, str):
        return None
    match = re.match(r'^Action:\s*([\w\-]+)$', response_str.strip(), re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None

def compute_score(solution_str, ground_truth):
    """
    评分逻辑：
    - 格式分：只有严格一行且为Action: xxx才为1，否则为0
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
    print("=== Testing MetaTool Tool-Selection Action-only Reward Calculation Logic ===")
    test_cases = [
        {
            "name": "Correct format and correct answer",
            "response": "Action: timeport",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Correct format but wrong answer",
            "response": "Action: Chess",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -0.5,
                "format_score": 1.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (extra line)",
            "response": "Action: timeport\nAction: Chess",
            "ground_truth": json.dumps({"ground_truth_intent": "timeport"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format (missing Action)",
            "response": "timeport",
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
            "response": "Action: NONE",
            "ground_truth": json.dumps({"ground_truth_intent": "NONE"}),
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
    print("=== MetaTool Tool-Selection Action-only Reward Calculation Test Complete ===")

if __name__ == "__main__":
    test_reward_calculation()