# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
        if line.startswith("<think>"):
            in_think = True
            continue
        if line.endswith("</think>"):
            in_think = False
            continue
        if not in_think:
            filtered.append(line)
    # 只看最后两行
    if len(filtered) < 2:
        return False
    return filtered[-2].startswith("Thought:") and filtered[-1].startswith("Action:")

def extract_action_from_response(response_str):
    """只提取最后的Action:行内容，忽略<think>标签内容"""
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
    # 找最后一个Action:行
    for line in reversed(filtered):
        if line.startswith("Action:"):
            return line[len("Action:"):].strip()
    return None

def compute_score(solution_str, ground_truth):
    """评分逻辑与medical_intent.py一致，但格式和提取方式适配Thought/Action格式"""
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
    print("=== Testing MultiWOZ Intent Classification Reward Calculation Logic ===")
    test_cases = [
        {
            "name": "Correct format and correct answer",
            "response": "Thought: book_restaurant\nAction: book_restaurant",
            "ground_truth": json.dumps({"ground_truth_intent": "book_restaurant"}),
            "expected_reward": {
                "score": 1.0,
                "format_score": 1.0,
                "accuracy_score": 1.0,
            }
        },
        {
            "name": "Correct format but wrong answer",
            "response": "Thought: find_hotel\nAction: book_restaurant",
            "ground_truth": json.dumps({"ground_truth_intent": "book_restaurant"}),
            "expected_reward": {
                "score": -0.5,
                "format_score": 1.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Wrong format",
            "response": "book_restaurant",
            "ground_truth": json.dumps({"ground_truth_intent": "book_restaurant"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        },
        {
            "name": "Empty response",
            "response": "",
            "ground_truth": json.dumps({"ground_truth_intent": "book_restaurant"}),
            "expected_reward": {
                "score": -1.0,
                "format_score": 0.0,
                "accuracy_score": 0.0,
            }
        }
    ]
    for i, case in enumerate(test_cases, 1):
        result = compute_score(case["response"], case["ground_truth"])
        print(f"Test {i}: {case['name']}")
        print(f"  Response: {case['response']}")
        print(f"  Ground truth: {case['ground_truth']}")
        print(f"  Score: {result['score']} (expected {case['expected_reward']['score']})")
        print(f"  Format score: {result['format_score']} (expected {case['expected_reward']['format_score']})")
        print(f"  Accuracy score: {result['accuracy_score']} (expected {case['expected_reward']['accuracy_score']})")
        print("  PASS" if result == case["expected_reward"] else "  FAIL")
        print()
    print("=== MultiWOZ Intent Classification Reward Calculation Test Complete ===")

if __name__ == "__main__":
    test_reward_calculation() 