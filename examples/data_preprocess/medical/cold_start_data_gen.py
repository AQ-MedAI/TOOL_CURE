import json
import re
import pandas as pd
from tqdm import tqdm
from examples.data_preprocess.medical.call_remote_model_ds import call_any_model_with_timer

# 59种医疗意图定义（详细描述版本，用于ground truth）
INTENT_DICT = {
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

# intent_list直接从INTENT_DICT.keys()获取
intent_list = ', '.join(INTENT_DICT.keys())

def generate_thinking_process(input_text, rewrite_query, answer_text, intent_list, label):
    """
    使用大模型生成思考过程(thinking process)
    
    参数:
    input_text: 用户原始问题
    rewrite_query: 改写后的问题
    answer_text: 系统回答
    intent_list: 可选意图列表
    label: 正确的意图标签
    
    返回:
    包含<think>和<answer>的完整输出
    """
    # 构建提示词
    prompt = f"""
您是一个专业的医疗意图分类专家，请根据以下信息生成一个逻辑推理的思考过程，并以指定格式输出结果：

## 任务说明
基于以下三个输入要素：
1. 用户原始问题
2. 改写后的问题
3. 系统回答
分析用户意图并从给定的意图列表中选择最匹配的类型。

## 可选意图类型
[{intent_list}]

## 分析对象
用户问题：{input_text}
改写后的问题：{rewrite_query}
系统回答：{answer_text}

## 已知正确意图
{label} (这是正确的意图分类结果)

## 要求
1. 生成一个200-300字的思考过程，详细分析三个输入要素如何指向最终意图
2. 思考过程必须包含以下要素：
   - 用户原始问题的关键信息提取
   - 改写后问题与原始问题的差异分析
   - 系统回答中反映的用户意图线索
   - 排除其他可能意图的理由
3. 最终输出格式必须严格遵循：
```xml
<think>您的思考过程</think>
<answer>{label}</answer>
```
"""
    try:
        model_code = "DeepSeek-V3"  # 可根据需要更换模型
        thinking_content, _ = call_any_model_with_timer(prompt, model_code=model_code, retry=2)
        thinking_content = thinking_content.strip()
        # 确保输出格式正确
        if not thinking_content.startswith("<think>") or f"<answer>{label}</answer>" not in thinking_content:
            # 尝试修复格式
            think_match = re.search(r'<think>(.*?)</think>', thinking_content, re.DOTALL)
            think_text = think_match.group(1).strip() if think_match else thinking_content
            thinking_content = f"<think>{think_text}</think>\n<answer>{label}</answer>"
        return thinking_content
    except Exception as e:
        print(f"生成思考过程时出错: {e}")
        # 返回默认格式作为后备
        return f"<think>用户问题'{input_text}'的主要意图是{label}。根据改写后的问题'{rewrite_query}'和系统回答内容，确认此意图分类正确。</think>\n<answer>{label}</answer>"

def construct_sft_data_from_excel(input_excel, output_path):
    """
    从Excel文件读取数据，构建SFT训练数据集
    input_text, rewrite_query, answer_text, label从表格读取
    intent_list从本文件常量获取
    """
    df = pd.read_excel(input_excel)
    # 检查必要字段
    required_columns = ['input_text', 'rewrite_query', 'answer_text', 'label']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"缺少必要字段: {col}")
    results = []
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        thinking_output = generate_thinking_process(
            input_text=row['input_text'],
            rewrite_query=row['rewrite_query'],
            answer_text=row['answer_text'],
            intent_list=intent_list,
            label=row['label']
        )
        prompt_template = f"""# 医疗意图分类任务\n\n## 任务说明\n基于以下三个输入要素：\n1. 用户原始问题\n2. 改写后的问题\n3. 系统回答（用户问题解答）\n请分析用户意图并从给定的意图列表中选择最匹配的类型。\n\n## 可选意图类型\n[{intent_list}]\n\n## 分析对象\n用户问题：{row['input_text']}\n改写后的问题：{row['rewrite_query']}\n系统回答：{row['answer_text']}\n\n## 输出格式要求\n**必须严格使用以下XML标签输出结果**：\n```xml\n<answer>意图名称</answer>\n```"""
        sft_item = {
            "input": prompt_template,
            "output": thinking_output
        }
        results.append(sft_item)
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"成功生成 {len(results)} 条SFT训练数据，已保存至: {output_path}")

def validate_thinking_process(thinking_output, label):
    """
    验证生成的思考过程格式是否正确
    
    参数:
    thinking_output: 生成的思考过程字符串
    label: 正确的意图标签
    
    返回:
    bool: 格式是否有效
    """
    # 检查是否包含必要的XML标签
    if "<think>" not in thinking_output or "</think>" not in thinking_output:
        return False
    
    # 检查答案标签是否正确
    if f"<answer>{label}</answer>" not in thinking_output:
        return False
    
    # 检查思考过程长度是否合理
    think_content = re.search(r'<think>(.*?)</think>', thinking_output, re.DOTALL)
    if think_content:
        content = think_content.group(1).strip()
        if len(content) < 50 or len(content) > 1000:
            return False
    
    return True

# 示例用法
if __name__ == "__main__":
    # 配置输入输出路径
    input_excel = "your_input_excel.xlsx"  # TODO: 替换为实际路径
    output_path = "medical_intent_sft_data.jsonl"
    construct_sft_data_from_excel(input_excel, output_path)

