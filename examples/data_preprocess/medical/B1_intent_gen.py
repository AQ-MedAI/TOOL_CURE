import pandas as pd
import json
import re
import os
import traceback
from call_remote_model_ds_nothink import call_any_model_with_timer, call_any_model_with_timer_enable_thinking
from B0_intent_prompts_v2 import get_service_intent_selection_prompt, ENTITY_MAPPING  # 导入提示词模板和实体映射
import concurrent.futures
from tqdm import tqdm
from datetime import datetime

def clean_model_output_for_json(model_output):
    """
    清理模型输出，提取有效的JSON内容
    """
    if not model_output:
        return ""
    
    cleaned = model_output.strip()
    
    # 1. 去除<think>标签及其内容
    while '<think>' in cleaned:
        think_start = cleaned.find('<think>')
        think_end = cleaned.find('</think>', think_start)
        if think_end != -1:
            # 去除完整的<think>...</think>块
            cleaned = cleaned[:think_start] + cleaned[think_end + 8:]
        else:
            # 如果只有开始标签，去除开始标签及之后的内容
            cleaned = cleaned[:think_start]
        cleaned = cleaned.strip()
    
    # 2. 查找```json标记
    json_marker = "```json"
    if json_marker in cleaned:
        json_start = cleaned.find(json_marker) + len(json_marker)
        cleaned = cleaned[json_start:].strip()
    
    # 3. 查找第一个{的位置
    brace_pos = cleaned.find('{')
    if brace_pos != -1:
        cleaned = cleaned[brace_pos:]
    
    # 4. 去除结尾的```标记
    if cleaned.endswith('```'):
        cleaned = cleaned[:-3].strip()
    
    # 5. 去除多余的空行和换行符
    cleaned = re.sub(r'\n+', '\n', cleaned)
    cleaned = cleaned.strip()
    
    return cleaned

# 1、tqdm 并没有显示具体进度 # 3、耗时统计+模型并行

# 2、把输入调用模型的最终prompt、以及最初的模型输出保存下来，核验提取效果
# 2、删除多模型的投票的相关代码
#  apply_special_rules 这样的规则有些太硬了： if has_negative:   1. 明确无疾病/健康/正常
#  check_and_fix_gaps 检查间隔问题：如果T0和T2都有，但T1没有，则需要修复--模型提示词优化吧
# 定义单模型推理函数
def run_model(model_code, prompt, idx):
    model_output = ""
    json_match = None
    time_cost = 0
    try:
        model_output, time_cost = call_any_model_with_timer_enable_thinking(prompt, model_code=model_code, retry=2,enable_thinking=True)
        json_match = None
        
        # 尝试多种JSON解析方式
        if model_output:
            # 使用专门的清理函数处理模型输出
            cleaned_output = clean_model_output_for_json(model_output)
            
            # 优先使用正则表达式提取JSON，避免"Extra data"错误
            try:
                # 方式1: 从清理后的输出中提取第一个完整的JSON对象
                mobj = re.search(r'\{[\s\S]*\}', cleaned_output)
                if mobj:
                    json_match = json.loads(mobj.group())
                else:
                    # 方式2: 如果清理后没有找到，尝试从原始输出中提取
                    mobj = re.search(r'\{[\s\S]*\}', model_output)
                    if mobj:
                        json_match = json.loads(mobj.group())
                    else:
                        json_match = None
            except Exception as e:
                print(f"111111第{idx}行数据，模型{model_code}JSON解析失败: {e}")
                print(f"222222原始输出: {model_output}")
                print(f"333333清理后输出: {cleaned_output}")
                # 尝试显示被解析的具体内容
                try:
                    mobj = re.search(r'\{[\s\S]*\}', cleaned_output)
                    if mobj:
                        print(f"***********尝试解析的内容: {mobj.group()[:300]}...")
                except:
                    pass
                json_match = None
    except Exception as e:
        print(f"第{idx}行数据，模型{model_code}调用失败: {e}")
        model_output = ""
        json_match = None
    return model_code, prompt, model_output, json_match, time_cost

def remove_online_drug_if_prescription(answer, model_json):
    """
    如果answer中包含"处方单"，则去除模型结果中的"在线购药"工具
    """
    # 1. 判断answer是否包含"处方单"
    if "处方单" in answer or "处方记录" in answer:
        # 2. 遍历T0/T1/T2，去除"在线购药"
        for t_key in ["T0", "T1", "T2"]:
            v = model_json.get(t_key, {})
            if isinstance(v, dict) and v.get("工具", "") == "在线购药":
                v["工具"] = ""
                v["参数"] = {}
                model_json[t_key] = v
    return model_json

def process_multi_sheet_intent(input_excel, sheet_names, output_excel, model_codes, max_workers=4):
    # 确保model_codes是列表
    if isinstance(model_codes, str):
        model_codes = [model_codes]
    
    xls = pd.ExcelFile(input_excel)
    # sheet_names = xls.sheet_names
    print(f"检测到sheet: {sheet_names}")
    print(f"使用模型: {model_codes}")
    writer = pd.ExcelWriter(output_excel, engine='openpyxl')
    # 实时json存储文件
    json_path = os.path.splitext(output_excel)[0] + '.json'
    # 存储所有处理结果的列表
    all_processed_data = []
    
    with open(json_path, 'w', encoding='utf-8') as jf:
        for sheet in sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)#.head(2) # .iloc[252:]# .head(4)
            # 限制处理前1000条数据
            # df = df.head(1000)
            
            for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"{sheet}"):
                query = str(row.get('query', ''))
                # query_type = str(row.get('query_type', ''))
                answer = str(row.get('answer', ''))
                
                # 提取实体参数
                entities = {}
                for entity_type, col_name in ENTITY_MAPPING.items():
                    value = row.get(col_name, '空')
                    if value and value != '空' and str(value).strip():
                        entities[entity_type] = str(value)
                
                # 将原始行数据转换为字典，保留所有原始列 # 添加sheet和row_index信息
                row_json_record = row.to_dict()
                row_json_record['sheet'] = sheet 
                row_json_record['row_index'] = int(idx)
                
                prompt = get_service_intent_selection_prompt(query, answer, entities)
                # print("prompt: ", prompt)
                row_json_record["prompt"] = prompt
                
                # 多线程并发推理 - 并行计算原理说明：
                # 1. ThreadPoolExecutor创建线程池，max_workers控制最大并发线程数
                # 2. executor.submit()异步提交任务，立即返回Future对象，不阻塞主线程
                # 3. as_completed()按完成顺序处理结果，先完成的先处理，提高整体效率
                # 4. 相比串行执行，多个模型可以同时调用，大幅减少总耗时
                model_results = {}  # 临时存储当前行的所有模型结果
                
                # 创建线程池并提交所有任务
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(model_codes)) as executor:
                    # 为每个模型创建异步任务
                    future_to_model = {}
                    for model_code in model_codes:
                        future = executor.submit(run_model, model_code, prompt, idx)
                        future_to_model[future] = model_code
                    
                    # 等待所有任务完成并收集结果
                    for future in concurrent.futures.as_completed(future_to_model):
                        try:
                            model_code, prompt, model_output, json_match, time_cost = future.result()
                            model_results[model_code] = (prompt, model_output, json_match, time_cost)
                            # print(f"模型 {model_code} 完成，耗时: {time_cost:.2f}ms")
                        except Exception as e:
                            model_code = future_to_model[future]
                            print(f"模型 {model_code} 执行失败: {e}")
                            model_results[model_code] = ("", "", None, 0)
                
                # 按模型顺序处理结果，确保顺序一致
                for model_code in model_codes:
                    if model_code in model_results:
                        prompt, model_output, json_match, time_cost = model_results[model_code]
                    else:
                        prompt, model_output, json_match, time_cost = "", "", None
                    
                    # 保存到JSON记录
                    row_json_record[f"{model_code}_raw_output"] = model_output
                    row_json_record[f"{model_code}_time_cost"] = time_cost
                    # print(f"模型名称：{model_code} 模型输出: {model_output}")

                    if json_match:
                        # 规则后处理
                        processed_json = remove_online_drug_if_prescription(answer, json_match)
                        row_json_record[f"{model_code}_result"] = json.dumps(processed_json, ensure_ascii=False)
                        if 'reason' in processed_json:
                            row_json_record[f"{model_code}_reason"] = str(processed_json['reason'])
                        else:
                            import re
                            r_match = re.search(r'"reason"\s*:\s*"([^"]+)"', model_output)
                            if r_match:
                                row_json_record[f"{model_code}_reason"] = r_match.group(1)
                            else:
                                row_json_record[f"{model_code}_reason"] = ''
                    else:
                        row_json_record[f"{model_code}_result"] = ''
                        row_json_record[f"{model_code}_reason"] = ''
                    
                # 实时写入json 每行一个独立json对象，不加逗号、不加方括号
                jf.write(json.dumps(row_json_record, ensure_ascii=False) + '\n')
                # 将处理后的数据添加到列表中
                all_processed_data.append(row_json_record)
            print(f"已处理sheet: {sheet}")
    
    # 将所有处理后的数据转换为DataFrame并写入Excel
    result_df = pd.DataFrame(all_processed_data)
    result_df.to_excel(writer, index=False)
    writer.close()
    print(f"全部处理完成，结果保存至: {output_excel}，\njson见: {json_path}")

# 示例用法
if __name__ == "__main__":
    input_excel = '/Users/zhangjie/codespace/Skin_MCP/data/标签验证/皮肤病_v4/sampled_data_intent_report&skin0702V4_皮肤_报告.xlsx'  # 修改为您的输入文件路径
    output_excel = '/Users/zhangjie/codespace/Skin_MCP/data/标签验证/皮肤病_v7/sampled_data_intent_skin0703.xlsx'  # 修改为您的输出文件路径
    sheet_names = ['皮肤病标注']
    # 处理多个模型
    process_multi_sheet_intent(input_excel, sheet_names, output_excel, 
                               model_codes=["Qwen3-30B-A3B","DeepSeek-V3","DeepSeek-R1-0528", "Qwen3-235B-A22B","Qwen2.5-32B-Instruct", "Qwen2.5-7B-Instruct"],
                            #    model_codes=["Qwen3-30B-A3B"],
                               max_workers=4)
    # 可选模型:  DeepSeek-R1-0528
    # 高保key：未授权： 'Qwen3-32B',Qwen2.5-7B-Instruct，因此还是默认使用低保key，通过代码对多个模型进行并发操作
    




# Next0701
# 1、修改提示词，看下对各自前10条case的改正情况
# 2、看下大模型直接进行科室、药品抽槽的效果
# 指标做一些后处理指标？

# 结论：
# 1、有健康问题，回答里有科室走科室抽槽，回答里没科室走科室导诊
# 2、有健康问题，需要进一步就医，问诊和挂号都推，无先后顺序
# 3、无健康问题，问诊和挂号可以都作为兜底服务推荐，优先问诊
# 4、处方单不出购药服务，只出问诊
# 5、中药、处方药、一类药物（如抗组胺类药物）、OTC药都需要抽槽出来



# 运行完一个子表之后，请把它存储为对应的 Excel 文件

# 2、# 如果指定了enable_thinking参数，添加到请求中
#             # if not enable_thinking:
#             #     request_params["enable_thinking"] = False。


# 目前还是串行一个一个运行的；
# 解析模型回答返回的内容：# 1、去除深度思考think的部分，只提起后面的json内容
# 统计每个模型的运行耗时并且记录到结果中


# 行1模型Qwen3-30B-A3BJSON解析失败: Expecting value: line 1 column 1 (char 0)
# 行0模型Qwen3-235B-A22BJSON解析失败: Expecting value: line 1 column 1 (char 0)

# Qwen3-32B调用失败: Call Agent Error
# qwen2.5-7B-Instruct调用失败: Call Agent Error
# Qwen3-235B-A22B调用失败: Extra data: line 2 column 1 (char 3)
# DeepSeek-R1-0528调用失败: Expecting property name enclosed in double quotes: line 1 column 29 (char 28)
