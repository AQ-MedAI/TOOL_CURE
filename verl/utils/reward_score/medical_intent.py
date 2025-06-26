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

import json
import re

# 医疗意图分类的选项定义
MEDICAL_INTENTS = {
    "医保码": "医保码和医保电子凭证的激活、绑定、使用（如通过手机APP、小程序使用医保码进行支付）。注意，医保绑定的银行卡号、手机号、医保卡号以及医保的挂失、解挂、冻结、医保发票不属于此类别，为未知意图",
    "医保参保办理": "职工和城乡居民等人群的参保登记、参保办理、参保缴费、信息变更登记。注意，医保停保、退保、断缴、退缴、挂失、注销、停办、终止、关闭、封存、锁住、缴费标准不属于此类别，为未知意图",
    "医保缴费记录": "查询自己医保账户缴纳费用的历史记录、金额等详情。注意，医保缴费标准、时间、医保退费、医保发票不属于此类别，为未知意图",
    "医保使用记录": "查看自己医保账户的资金支出情况、变动情况、消费明细记录，如查询医保在医院的消费记录",
    "医保亲情账户使用记录": "查询医保亲情账户，也就是家庭成员医保账户的资金支出情况、消费明细记录",
    "医保余额查询": "查看自己医保个人账户中的资金余额",
    "医保报销": "医疗就医费用的报销流程、报销比例、可报销范围、报销所需材料",
    "医保亲情账户办理": "开设家庭账户、建立管理医保亲情账户，添加或移除家庭成员，为他人开通医保码，代家人展码支付",
    "定点零售药店查询": "查找附近的医保定点药店，某药店是否可刷医保，是否为医保定点单位",
    "定点医疗机构查询": "查询可报销医院、医保定点医院或诊所信息、定点医疗明细、确认某医院的医疗服务是否属于医保覆盖范围注意",
    "医保参保信息查询": "查询个人医保和账户的参保状态、险种、参保日期等参保信息状态",
    "参保信息变更": "包括参保信息中的联系信息和银行信息变更两类",
    "医保异地就医备案": "在非户籍地或长期居住地就医前，需要进行的医保备案手续，如跨地区刷医保、异地就医申请、备案流程、异地或跨省是否可以医保报销等问题",
    "异地就医报销": "在异地备案或就医后，报销异地就医时的门诊费用、住院费用",
    "医保家庭共济办理": "家庭成员之间医保资金的共享安排，如何设置或使用家庭共济账户；如家庭医保共享、共济账户开通、医保余额给家人用、医保个账共济",
    "慢特病备案": "慢性病、特病、特殊疾病患者在医保系统中登记、备案和取消备案，如慢性病登记、特病医保申请、门诊慢特病备案",
    "医保个人缴费证明": "获取个人医保缴费的官方证明文件，如缴费凭证打印、个人缴费证明打印、查询个人缴费证明",
    "医保转移接续办理": "医保参保人员需要将在原参保地缴纳的医保关系转移到新的参保地、医保关系跨地区转移的过程和手续办理、如医保转出转入、接续办理、转移接续一件事、医疗保险转移办理",
    "医保取现办理": "提取医保个人账户余额的流程和条件、如医保提现、账户注销取现",
    "预约挂号": "在医院或通过线上平台进行挂号，如某某医院、科室、医生的预约挂号办理，如只询问医院名称也为预约挂号的意图",
    "在线取号": "在挂号后进行在线取号",
    "取消挂号": "在挂号后取消挂号、或挂号退费退款",
    "智能导诊": "根据症状和需求，推导应至什么科室就诊",
    "挂号记录": "查看挂号记录、挂号历史",
    "候诊状态": "查看当前候诊状态，如当前叫号情况、前面还有多少人等待",
    "院内处方查询": "查看用户在医院就诊时医生开具的处方、单子、药品",
    "就医缴费": "在医院就诊后进行缴费、支付就诊账单等费用",
    "缴费记录": "查看自己就医的缴费记录、缴费历史",
    "预约检验检查": "预约某项检验检查，如预约B超、CT、血常规检查等流程、操作",
    "报告查询": "查看检验检查报告，如查B超报告、CT报告、医生开具的检查结果",
    "健康档案": "查看健康档案、病历、病例、病案、手术史等病史",
    "在线问诊": "通过线上平台找医生进行问诊,如患病之后咨询医生",
    "问诊记录": "查看用户的在线问诊记录、历史、医生给的建议",
    "处方查询": "查看在线问诊时医生开具的处方单子",
    "复诊配药": "线上复诊或配药或续方的具体操作指导",
    "在线购药": "线上购买药品或医保买药",
    "买药记录": "用户查看自己的在线购药记录",
    "药品验真": "查询或验证所购药品的真伪",
    "住院办理": "办理医院的住院手续等操作意图",
    "购买体检套餐": "通过线上平台购买体检套餐",
    "体检报告查询": "查看自己的体检报告或体检结果等内容",
    "健康证办理": "办理健康证的具体操作指导",
    "疫苗接种": "提及接种疫苗的需求",
    "疫苗接种记录查询": "查看疫苗接种记录或历史",
    "疫苗验真": "验证所接种疫苗真伪",
    "护理服务": "涉及用户查询和办理各类护理服务的具体操作指导，如上门护理",
    "出生证办理": "出生证的办理和申请、以及宝宝、新生儿、婴幼儿相关的医保开通、社保开通、出生医学证明、出生户口登记等服务",
    "出生证查询": "查看新生儿和宝宝的出生证明或记录或相关信息、",
    "代查缴存明细": "查询家人医保账户缴纳费用的历史记录、金额等详情",
    "代查医保余额": "帮其他人查询医保余额，注意，代查医保消费记录和缴存明细不属于此类别",
    "境外带药备案": "个人在出国（境）时携带一定数量的药品用于自用或治疗，需要办理境外带药备案",
    "报告解读": "对医院医生提供的检查报告进行专业分析和解释，帮助用户理解医疗报告中的数据、结论和相关信息",
    "药盒识别": "对药盒上的信息进行识别和提取，如药品信息识别、药名查询、功效查询",
    "今日步数查询": "帮助用户获取当天行走或运动的步数记录等数据",
    "步数排行榜": "与其他用户相比的步数排名情况，如步数排名、好友步数排行",
    "药品目录": "查询医保药品目录指查询医保报销所覆盖的药品种类类目等信息，包括了纳入医保报销的药品名称等信息",
    "生育医保报销": "参保人员在生育期间所产生的医疗费用，可以通过生育保险进行报销",
    "统筹医保": "医保统筹账户、统筹基金账户和余额等内容",
    "未知": "用户提问不清晰或无明确意图的意图都是未知、非医保和非医疗场景的提问都是未知、胡说八道、语句不通的提问、问候语、答谢语、身份认知类提问也属于此类意图与健康无关的无行业属性的提问属于未知，如天气、政务、汽车、电子、教育、体育、政治、经济、法律、游戏、娱乐、金融理财等与健康无关的具有行业属性的提问属于未知，如公积金、失业保险、住房、电影、天气、机票、出行、外卖、体育、政治、经济、法律、游戏、汽车、娱乐、金融理财等"
}


def extract_intent_from_response(response_str):
    """Extract the predicted intent from the model's response.
    
    Args:
        response_str (str): The model's response text
        
    Returns:
        str: The extracted intent name, or None if not found
    """
    # Handle None or empty response
    if response_str is None or not isinstance(response_str, str):
        return None
    
    # Remove leading/trailing whitespace
    response_str = response_str.strip()
    
    # First, try to extract from <answer> tag pattern (new format)
    answer_pattern = r'<answer>\s*(.*?)\s*</answer>'
    match = re.search(answer_pattern, response_str, re.DOTALL)
    if match:
        intent_content = match.group(1).strip()
        
        # If it's a direct intent name, return it
        if intent_content in MEDICAL_INTENTS:
            return intent_content
        
        # If it's a partial match, try to find the best match
        for intent_name in MEDICAL_INTENTS.keys():
            if intent_name in intent_content or intent_content in intent_name:
                return intent_name
    
    # Second, try to extract from #### pattern (old format)
    intent_pattern = r'####\s*(.*?)(?:\n|$)'
    match = re.search(intent_pattern, response_str)
    if match:
        intent_content = match.group(1).strip()
        
        # If it's a direct intent name, return it
        if intent_content in MEDICAL_INTENTS:
            return intent_content
        
        # If it's a partial match, try to find the best match
        for intent_name in MEDICAL_INTENTS.keys():
            if intent_name in intent_content or intent_content in intent_name:
                return intent_name
    
    # Fallback: Try to find intent by number pattern (e.g., "1. 医保码", "选择1", "答案是1")
    number_pattern = r'(?:选择|答案是?|推荐|预测|意图是?|应该是?|我认为是?|建议是?)\s*[：:]\s*(\d+)'
    match = re.search(number_pattern, response_str)
    if match:
        try:
            intent_number = int(match.group(1))
            intent_names = list(MEDICAL_INTENTS.keys())
            if 1 <= intent_number <= len(intent_names):
                return intent_names[intent_number - 1]
        except (ValueError, IndexError):
            pass
    
    # Fallback: Try to find intent by direct name matching
    # Common medical intent names
    intent_names = [
        "医保码", "医保参保办理", "医保缴费记录", "医保使用记录", "医保亲情账户使用记录",
        "医保余额查询", "医保报销", "医保亲情账户办理", "定点零售药店查询", "定点医疗机构查询",
        "医保参保信息查询", "参保信息变更", "医保异地就医备案", "异地就医报销", "医保家庭共济办理",
        "慢特病备案", "医保个人缴费证明", "医保转移接续办理", "医保取现办理", "预约挂号",
        "在线取号", "取消挂号", "智能导诊", "挂号记录", "候诊状态", "院内处方查询",
        "就医缴费", "缴费记录", "预约检验检查", "报告查询", "健康档案", "在线问诊",
        "问诊记录", "处方查询", "复诊配药", "在线购药", "买药记录", "药品验真",
        "住院办理", "购买体检套餐", "体检报告查询", "健康证办理", "疫苗接种",
        "疫苗接种记录查询", "疫苗验真", "护理服务", "出生证办理", "出生证查询",
        "代查缴存明细", "代查医保余额", "境外带药备案", "报告解读", "药盒识别",
        "今日步数查询", "步数排行榜", "药品目录", "生育医保报销", "统筹医保", "未知"
    ]
    
    for intent_name in intent_names:
        if intent_name in response_str:
            return intent_name
    
    return None


def compute_score(solution_str, ground_truth, method="exact_match"):
    """Compute the score for medical intent classification.
    
    Args:
        solution_str (str): The model's response text
        ground_truth (str): The ground truth intent (either as JSON string or direct intent name)
        method (str): The scoring method, choices are 'exact_match' and 'flexible'
        
    Returns:
        float: 1.1 if correct format and answer, 0.1 if correct format but wrong answer, 0.0 if wrong format
    """
    # Parse ground truth
    if isinstance(ground_truth, str):
        try:
            # Try to parse as JSON first
            gt_data = json.loads(ground_truth)
            if isinstance(gt_data, dict) and "ground_truth_intent" in gt_data:
                ground_truth_intent = gt_data["ground_truth_intent"]
            else:
                ground_truth_intent = ground_truth
        except json.JSONDecodeError:
            # If not JSON, treat as direct intent name
            ground_truth_intent = ground_truth
    else:
        ground_truth_intent = ground_truth
    
    # Check if response has correct format
    has_correct_format = check_response_format(solution_str)
    
    if not has_correct_format:
        return 0.0  # Format is wrong, reward = 0
    
    # Extract predicted intent from model response
    predicted_intent = extract_intent_from_response(solution_str)
    
    if predicted_intent is None:
        return 0.1  # Correct format but no valid intent extracted
    
    # Compare predicted intent with ground truth
    if method == "exact_match":
        is_correct = predicted_intent == ground_truth_intent
    elif method == "flexible":
        # For flexible matching, we could add fuzzy matching logic here
        # For now, just do exact match
        is_correct = predicted_intent == ground_truth_intent
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Return reward based on correctness
    if is_correct:
        return 1.1  # Correct format and correct answer
    else:
        return 0.1  # Correct format but wrong answer


def check_response_format(response_str):
    """Check if the response has the correct format with <think> and <answer> tags.
    
    Args:
        response_str (str): The model's response text
        
    Returns:
        bool: True if format is correct, False otherwise
    """
    if not response_str or not isinstance(response_str, str):
        return False
    
    response_str = response_str.strip()
    
    # Check for <think> and <answer> tags format
    think_pattern = r'<think>.*?</think>'
    answer_pattern = r'<answer>.*?</answer>'
    
    has_think = re.search(think_pattern, response_str, re.DOTALL)
    has_answer = re.search(answer_pattern, response_str, re.DOTALL)
    
    if has_think and has_answer:
        return True
    
    # Also accept the old #### format for backward compatibility
    old_format_pattern = r'####\s*.*?(?:\n|$)'
    if re.search(old_format_pattern, response_str):
        return True
    
    return False


def test_reward_calculation():
    """Test the new reward calculation logic"""
    print("=== Testing New Reward Calculation Logic ===")
    
    # Test cases
    test_cases = [
        {
            "name": "Correct format and correct answer",
            "response": "<think>用户询问医保余额查询，这是典型的医保余额查询意图。</think><answer>医保余额查询</answer>",
            "ground_truth": "医保余额查询",
            "expected_reward": 1.1
        },
        {
            "name": "Correct format but wrong answer",
            "response": "<think>用户询问医保余额查询，这是典型的医保余额查询意图。</think><answer>医保报销</answer>",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.1
        },
        {
            "name": "Wrong format - missing tags",
            "response": "用户询问医保余额查询，这是典型的医保余额查询意图。答案是医保余额查询。",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.0
        },
        {
            "name": "Wrong format - only think tag",
            "response": "<think>用户询问医保余额查询，这是典型的医保余额查询意图。</think>",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.0
        },
        {
            "name": "Wrong format - only answer tag",
            "response": "<answer>医保余额查询</answer>",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.0
        },
        {
            "name": "Old format - correct answer",
            "response": "####医保余额查询",
            "ground_truth": "医保余额查询",
            "expected_reward": 1.1
        },
        {
            "name": "Old format - wrong answer",
            "response": "####医保报销",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.1
        },
        {
            "name": "Empty response",
            "response": "",
            "ground_truth": "医保余额查询",
            "expected_reward": 0.0
        },
        {
            "name": "None response",
            "response": None,
            "ground_truth": "医保余额查询",
            "expected_reward": 0.0
        }
    ]
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest {i}: {test_case['name']}")
        print(f"Response: {test_case['response']}")
        print(f"Ground truth: {test_case['ground_truth']}")
        
        # Test format check
        format_correct = check_response_format(test_case['response'])
        print(f"Format correct: {format_correct}")
        
        # Test intent extraction
        extracted_intent = extract_intent_from_response(test_case['response'])
        print(f"Extracted intent: {extracted_intent}")
        
        # Test reward calculation
        reward = compute_score(test_case['response'], test_case['ground_truth'])
        print(f"Calculated reward: {reward}")
        print(f"Expected reward: {test_case['expected_reward']}")
        print(f"Test {'PASSED' if reward == test_case['expected_reward'] else 'FAILED'}")
    
    print("\n=== Reward Calculation Test Complete ===")


if __name__ == "__main__":
    test_reward_calculation() 