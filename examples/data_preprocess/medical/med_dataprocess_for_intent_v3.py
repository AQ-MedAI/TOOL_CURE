#!/usr/bin/env python3
"""
医疗意图分类数据预处理脚本

将Excel格式的医疗对话数据转换为VERL框架训练所需的parquet格式
支持59种医疗意图分类（简化版本，只包含意图名称）
"""

import pandas as pd
import numpy as np
import json
import re
from typing import List, Dict, Any
import os
from sklearn.model_selection import train_test_split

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

def load_excel_data(file_path: str) -> pd.DataFrame:
    """加载Excel数据"""
    try:
        df = pd.read_excel(file_path)
        print(f"成功加载数据，共 {len(df)} 行")
        print(f"列名: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"加载Excel文件失败: {e}")
        return None

def clean_text(text: str) -> str:
    """清理文本"""
    if pd.isna(text):
        return ""
    
    text = str(text).strip()
    # 移除多余的空白字符
    text = re.sub(r'\s+', ' ', text)
    return text

def parse_args(args_text: str) -> Dict[str, Any]:
    """解析args字段的JSON格式"""
    if pd.isna(args_text) or args_text == "":
        return {}
    
    try:
        if isinstance(args_text, str):
            return json.loads(args_text)
        elif isinstance(args_text, dict):
            return args_text
        else:
            return {}
    except json.JSONDecodeError:
        print(f"警告: 无法解析args字段: {args_text}")
        return {}

def extract_intent_label(intent_text: str) -> str:
    """从意图文本中提取标签"""
    if pd.isna(intent_text):
        return "未知"
    
    intent_text = str(intent_text).strip()
    
    # 直接匹配意图名称
    for intent_name in INTENT_DICT.keys():
        if intent_name in intent_text:
            return intent_name
    
    return "未知"

# def create_prompt_with_intent_options() -> str:
#     """创建包含所有意图选项的prompt模板（使用<think>和<answer>标签格式，包含改写后的用户问题）"""
#     intent_options = []
#     for intent_name in INTENT_DICT.keys():
#         intent_options.append(intent_name)
    
#     intent_list = "\n".join(intent_options)
    
#     prompt_template = f"""用户和助手之间的对话。用户询问医疗相关问题，助手通过分析对话内容来判断用户的意图类型。助手首先在脑海中思考推理过程，然后给出答案。推理过程和答案分别用<think> </think>和<answer> </answer>标签包围，即<think> 推理过程 </think> <answer> 意图名称 </answer>。

# 可选的意图类型：
# {intent_list}

# 对话内容：
# 用户问题：{{input_text}}
# 改写后的用户问题：{{rewrite_query}}
# 系统回答：{{answer_text}}

# 助手：让我仔细分析这段对话内容。

# <think>"""
    
#     return prompt_template

def create_prompt_with_intent_options() -> str:
    """创建极简风格的prompt模板，仅<answer>标签，医学领域从业者视角。"""
    intent_options = []
    for intent_name in INTENT_DICT.keys():
        intent_options.append(intent_name)
    intent_list = "、".join(intent_options)
    prompt_template = (
    f"你是一个熟悉医学知识的医学领域从业者，请根据用户在对话中的query、上下文改写的query以及模型的回答answer，进行意图识别，可选的意图类型：{intent_list}。\n"
    "请进行问答QA的意图识别，问题是：\n"
    "用户问题是：{input_text}\n"
    "上下文改写后的query是：{rewrite_query}\n"
    "模型回答是：{answer_text}\n"
    "请输出意图识别结果。\n"
    "<answer>"
)
    return prompt_template

def process_data(df: pd.DataFrame, output_dir: str = None) -> List[Dict[str, Any]]:
    """处理数据并转换为VERL格式，过滤answer_text长度超过2000的样本，并单独保存"""
    processed_data = []
    filtered_long_answers = []
    prompt_template = create_prompt_with_intent_options()
    
    # 统计意图分布
    intent_counts = {}
    # 统计query和answer长度
    query_lengths = []
    answer_lengths = []
    prompt_lengths = []
    
    for idx, row in df.iterrows():
        try:
            # 清理输入数据
            input_text = clean_text(row.get('query', ''))
            rewrite_query = clean_text(row.get('rewrite_query', ''))
            answer_text = clean_text(row.get('answer', ''))
            args_text = clean_text(row.get('args', ''))
            
            if not input_text:
                continue
            
            # 过滤answer_text过长的样本
            if len(answer_text) > 2000:
                filtered_long_answers.append({
                    'index': idx,
                    'query': input_text,
                    'rewrite_query': rewrite_query,
                    'answer': answer_text,
                    'args': args_text,
                    'service_intent': row.get('service_intent', '')
                })
                continue
            
            # 统计长度
            query_lengths.append(len(input_text))
            answer_lengths.append(len(answer_text))
            
            # 解析args字段
            args_dict = parse_args(args_text)
            args_text_formatted = json.dumps(args_dict, ensure_ascii=False) if args_dict else "无"
            
            # 提取意图标签（这里需要根据你的数据实际情况调整）
            # 使用"service_intent"列
            intent_text = row.get('service_intent', '')  # 使用"service_intent"列
            intent_label = extract_intent_label(intent_text)
            
            # 统计意图分布
            intent_counts[intent_label] = intent_counts.get(intent_label, 0) + 1
            
            # 创建prompt
            prompt = prompt_template.format(
                input_text=input_text,
                rewrite_query=rewrite_query,
                answer_text=answer_text,
                args_text=args_text_formatted
            )
            prompt_lengths.append(len(prompt))
            
            # 创建训练样本（按照test_data_format.py的格式）
            sample = {
                "data_source": "medical_intent_dataset",
                "prompt": [{"role": "user", "content": prompt}],
                "ability": "med_intent_classification",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": json.dumps({
                        "task": "medical_intent_classification",
                        "domain": "healthcare",
                        "available_intents": INTENT_DICT,
                        "ground_truth_intent": intent_label,
                        "context": {
                            "user_input": input_text,
                            "rewrite_query": rewrite_query,
                            "system_answer": answer_text,
                            "entities": args_dict
                        }
                    }, ensure_ascii=False)
                },
                "extra_info": {
                    "answer": f"<answer>{intent_label}</answer>",
                    "index": idx,
                    "question": prompt,
                    "split": "train"
                }
            }
            
            processed_data.append(sample)
            
        except Exception as e:
            print(f"处理第 {idx} 行数据时出错: {e}")
            continue
    
    # 打印意图分布统计
    print("\n意图分布统计:")
    for intent_name in sorted(intent_counts.keys()):
        count = intent_counts[intent_name]
        print(f"  {intent_name}: {count} 条")
    
    # 保存被过滤掉的长answer_text样本
    if filtered_long_answers and output_dir is not None:
        filtered_df = pd.DataFrame(filtered_long_answers)
        filtered_path = os.path.join(output_dir, "filtered_long_answers.xlsx")
        filtered_df.to_excel(filtered_path, index=False)
        print(f"\n被过滤掉的answer_text长度超过2000的样本数: {len(filtered_long_answers)} 条")
        print(f"已单独保存到: {filtered_path}")
    elif filtered_long_answers:
        print(f"\n被过滤掉的answer_text长度超过2000的样本数: {len(filtered_long_answers)} 条 (未保存，因未指定output_dir)")
    
    # 打印query和answer长度统计
    if query_lengths and answer_lengths:
        print("\n保留样本的query长度统计:")
        print(f"  最大值: {np.max(query_lengths)}")
        print(f"  最小值: {np.min(query_lengths)}")
        print(f"  均值: {np.mean(query_lengths):.2f}")
        print("保留样本的answer长度统计:")
        print(f"  最大值: {np.max(answer_lengths)}")
        print(f"  最小值: {np.min(answer_lengths)}")
        print(f"  均值: {np.mean(answer_lengths):.2f}")
        if prompt_lengths:
            print("保留样本的prompt长度统计:")
            print(f"  最大值: {np.max(prompt_lengths)}")
            print(f"  最小值: {np.min(prompt_lengths)}")
            print(f"  均值: {np.mean(prompt_lengths):.2f}")
    
    return processed_data

def save_data(data: List[Dict[str, Any]], output_dir: str):
    """保存数据为parquet和Excel格式（五列，两个sheet，json格式）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 转换为DataFrame
    df_data = []
    for sample in data:
        df_data.append({
            "data_source": sample["data_source"],
            "prompt": sample["prompt"],
            "ability": sample["ability"],
            "reward_model": sample["reward_model"],
            "extra_info": sample["extra_info"]
        })
    
    df = pd.DataFrame(df_data)
    
    # 随机分割训练集和测试集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=None, shuffle=True)
    
    # 保存为parquet格式
    train_parquet_path = os.path.join(output_dir, "train.parquet")
    test_parquet_path = os.path.join(output_dir, "test.parquet")
    train_df.to_parquet(train_parquet_path, index=False)
    test_df.to_parquet(test_parquet_path, index=False)
    
    print(f"\n数据保存完成:")
    print(f"训练集: {train_parquet_path} ({len(train_df)} 条)")
    print(f"测试集: {test_parquet_path} ({len(test_df)} 条)")
    
    # 保存为Excel格式（训练集和测试集放在同一个文件的不同sheet中，五列，json格式）
    excel_path = os.path.join(output_dir, "medical_intent_data.xlsx")
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        train_df.to_excel(writer, sheet_name='train', index=False)
        test_df.to_excel(writer, sheet_name='test', index=False)
    
    print(f"Excel文件: {excel_path}")
    print(f"  - train sheet: {len(train_df)} 条")
    print(f"  - test sheet: {len(test_df)} 条")
    print(f"  - 包含列: data_source, prompt, ability, reward_model, extra_info")

def main():
    """主函数"""
    # 配置路径
    input_file = "/Users/zhangjie/codespace/test/verl/data/intention/merged_intent_query_answer_all.xlsx"
    output_dir = "/Users/zhangjie/codespace/test/verl/data/intention"
    
    print("开始处理医疗意图分类数据...")
    print(f"输入文件: {input_file}")
    print(f"输出目录: {output_dir}")
    print("注意: 使用新的<think>和<answer>标签格式")
    
    # 检查输入文件
    if not os.path.exists(input_file):
        print(f"错误: 输入文件 {input_file} 不存在")
        print("请确保Excel文件路径正确")
        return
    
    # 加载数据
    df = load_excel_data(input_file)
    if df is None:
        return
    
    # 检查必要的列
    required_columns = ['query', 'answer', 'args']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"错误: 缺少必要的列: {missing_columns}")
        print(f"当前列名: {list(df.columns)}")
        return
    
    # 处理数据
    processed_data = process_data(df, output_dir=output_dir)
    if not processed_data:
        print("没有有效数据被处理")
        return
    
    print(f"\n成功处理 {len(processed_data)} 条数据")
    
    # 保存数据
    save_data(processed_data, output_dir)
    
    print("\n数据预处理完成！")
    print("数据已保存为VERL框架可用的格式")
    print("新格式特点:")
    print("  - 使用<think>和<answer>标签格式")
    print("  - 支持推理过程和答案分离")
    print("  - 保持中文版本，适合医疗意图分类")
    print("  - 使用input、answer、args三个字段")
    print("  - 支持实体参数解析")
    print("  - 按照test_data_format.py的格式输出")
    print("可以使用以下训练脚本开始训练:")
    print("  - train_medical_intent_extreme.sh (最保守配置)")
    print("  - train_medical_intent_conservative.sh (保守配置)")
    print("  - train_intent.sh (标准配置)")

def show_prompt_example():
    """展示新的prompt格式示例"""
    print("=== 新的Prompt格式示例 ===")
    prompt_template = create_prompt_with_intent_options()
    
    # 示例数据
    example_input = "我想查询一下我的医保余额"
    example_rewrite = "请帮我查医保账户里的余额"
    example_answer = "您可以通过以下方式查询医保余额：1. 登录医保APP 2. 拨打医保服务热线 3. 前往医保服务大厅"
    
    # 生成示例prompt
    example_prompt = prompt_template.format(
        input_text=example_input,
        rewrite_query=example_rewrite,
        answer_text=example_answer
    )
    
    print(example_prompt)
    print("\n=== 期望的输出格式 ===")
    print("<think>")
    print("用户询问如何查询医保余额，这是一个典型的医保余额查询意图。")
    print("系统回答提供了多种查询方式，包括APP、电话和现场查询。")
    print("根据可选意图类型列表，最匹配的意图是'医保余额查询'。")
    print("</think>")
    print("<answer>医保余额查询</answer>")

if __name__ == "__main__":
    # 展示prompt示例
    show_prompt_example()
    print("\n" + "="*50 + "\n")
    
    # 运行主程序
    main() 