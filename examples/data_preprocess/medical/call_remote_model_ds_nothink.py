#!/usr/bin/env python
# -*- coding=utf-8 -*-
# https://yuque.antfin.com/fw0l97/vaeae8/yq3mqoz9uigzhoo1#


"""
@Author: 万毅
@Date: 2025/3/24 20:34
@Description: 调用Agent平台服务
"""

import time
import json
from openai import OpenAI

client = OpenAI(
    # api_key="kztXcDxH2eEft6z13nvhqibPSt6EOjUw",  # high_key 高保
    api_key="YusLs8y7cQp85Afqpi2T7LzZjoddMppk", # default
    base_url="https://antchat.alipay.com/v1"
)

def generate(prompt, model_code="DeepSeek-V3", retry=0):
    cnt = 0
    try:
        while cnt <= retry:
            completion = client.chat.completions.create(
                model=model_code,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                stream=False,
                temperature=0
            )
            return completion.choices[0].message.content

    except Exception as e:
        # print(f"Exception {e} retry {cnt} / {retry}\nPrompt:{prompt}")
        cnt += 1
    raise Exception("Call Agent Error")


def generate_noThinking(prompt, model_code="DeepSeek-V3", retry=0, enable_thinking=False):
    cnt = 0
    while cnt <= retry:
        try:
            # 构建请求参数
            request_params = {
                "model": model_code,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False,
                "temperature": 0
            }
            
            # 注意：当前API不支持enable_thinking参数，暂时注释掉
            # if not enable_thinking:
            #     request_params["enable_thinking"] = False
            
            completion = client.chat.completions.create(**request_params)
            return completion.choices[0].message.content

        except Exception as e:
            print(f"模型{model_code}调用失败 (重试{cnt+1}/{retry+1}): {str(e)}")
            cnt += 1
            if cnt > retry:
                raise Exception(f"Call Agent Error: {str(e)}")
            time.sleep(1)  # 重试前等待1秒


def call_model_with_timer(prompt, model_code="DeepSeek-V3", retry=3):
    """
    调用模型并计时
    
    参数:
        prompt (str): 提示词
        model_code (str): 模型代码，默认为"DeepSeek-V3"
        retry (int): 重试次数，默认为3
        
    返回:
        tuple: (响应结果, 耗时毫秒)
    """
    start_time = time.time()
    res = generate(prompt=prompt, model_code=model_code, retry=retry)
    end_time = time.time()
    time_cost = (end_time - start_time) * 1000
    print(f"程序耗时: {time_cost} ms")
    return res, time_cost


def call_deepseek(prompt, retry=3):
    """
    调用DeepSeek-V3模型
    
    参数:
        prompt (str): 提示词
        retry (int): 重试次数，默认为3
        
    返回:
        tuple: (响应结果, 耗时毫秒)
    """
    return call_model_with_timer(prompt, model_code="DeepSeek-V3", retry=retry)


def call_qwen(prompt, retry=3):
    """
    调用Qwen2.5-72B-Instruct模型
    
    参数:
        prompt (str): 提示词
        retry (int): 重试次数，默认为3
        
    返回:
        tuple: (响应结果, 耗时毫秒)
    """
    return call_model_with_timer(prompt, model_code="Qwen2.5-72B-Instruct", retry=retry)


def compare_models(prompt, retry=3):
    """
    比较两个模型的性能和结果
    
    参数:
        prompt (str): 提示词
        retry (int): 重试次数，默认为3
        
    返回:
        dict: 包含两个模型的结果和耗时
    """
    res_deepseek, time_deepseek = call_deepseek(prompt, retry)
    res_qwen, time_qwen = call_qwen(prompt, retry)
    
    return {
        "deepseek": {
            "result": res_deepseek,
            "time_cost": time_deepseek
        },
        "qwen": {
            "result": res_qwen,
            "time_cost": time_qwen
        }
    }


def module2_qwen25_72B(query):
    url = "https://paiplusinferencepre.alipay.com/inference/b509d77596549e63_medagent_qwen2_5_72b_vllm/v1" # 72B预发
    # url = "https://paiplusinference.alipay.com/inference/b509d77596549e63_medagent_qwen2_5_72b_vllm/v1" # 72B线上
    # url = "https://paiplusinferencepre.alipay.com/inference/393bd2a796ed7ff9_qwen2_7B_QArecom/v1"  # 7B预发
    # url = "https://paiplusinference.alipay.com/inference/393bd2a796ed7ff9_qwen2_7B_QArecom/v1"   # 7B线上
    
    # 构建请求体，将 query 动态传入
    qwenQueryStruct = {
        "__entry_point__": "openai.chat.completion",
        "model": "auto",
        "temperature": 0,
        "top_p": 1,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant."
            },
            {
                "role": "user",
                "content": query
            }
        ],
        "stream": False
    }
    
    body = {
        "features": {},
        "tensorFeatures": {
            "data": {
                "shapes": [1],
                "stringValues": [json.dumps(qwenQueryStruct, ensure_ascii=False)]
            }
        }
    }
    
    headers = {
        "Content-Type": "application/json;charset=utf-8",
        "MPS-app-name": "your-app-name",
        "MPS-http-version": "1.0",
        "MPS-trace-id": "your-trace-id"
    }
    
    try:
        # logger.info(f"发送请求到URL: {url}")
        # logger.info(f"请求体: {json.dumps(body, ensure_ascii=False, indent=2)}")
        
        r = requests.post(url=url, json=body, headers=headers, timeout=30)
        r.raise_for_status()  # 检查请求是否成功
        
        res = r.json()
        print('res==',res)
        # logger.info(f"收到响应: {json.dumps(res, ensure_ascii=False, indent=2)}")
        
        if res.get('success'):
            # 从 resultMap 的 result 字段中获取 JSON 字符串并解析
            result_json = json.loads(res.get('resultMap', {}).get('result', '{}'))
            print('result_json==',result_json)
            print('result_json==',type(result_json))
            ans = result_json.get('choices', [{}])[0].get('message', {}).get('content', '')
            return ans
        else:
            print(f"请求失败: {res.get('errorMessage', '未知错误')}")
            return None
            
    except Exception as e:
        print(f"请求出错: {str(e)}")
        return None
        
        
def call_any_model_with_timer(prompt, model_code, retry=3, enable_thinking=False):
    """
    通用大模型调用函数，输入prompt、model_code、retry，返回(响应结果, 耗时毫秒)
    """
    start_time = time.time()
    res = generate(prompt=prompt, model_code=model_code, retry=retry)
    # res = generate_noThinking(prompt=prompt, model_code=model_code, retry=retry, enable_thinking=enable_thinking)
    end_time = time.time()
    time_cost = (end_time - start_time) * 1000
    print(f"模型名称：{model_code} 程序耗时: {time_cost} ms")
    return res, time_cost


def get_model_params(model_code):
    """
    根据模型名称返回对应的参数名和列名
    """
    params = {
        "DeepSeek-V3": {
            "param_prefix": "deepseek",
            "column_prefix": "deepseek"
        },
        "Qwen2.5-72B-Instruct": {
            "param_prefix": "qwen",
            "column_prefix": "qwen"
        },
        "Qwen2.5-7B-Instruct": {
            "param_prefix": "qwen7b",
            "column_prefix": "qwen7b"
        }
    }
    return params.get(model_code, {
        "param_prefix": model_code.lower().replace("-", "_"),
        "column_prefix": model_code.lower().replace("-", "_")
    })



def call_any_model_with_timer_enable_thinking(prompt, model_code, retry=3, enable_thinking=False, temperature=0, top_p=1, top_k=1):
    """
    通用大模型调用函数，支持enable_thinking参数和采样参数
    
    Args:
        prompt: 输入提示词
        model_code: 模型代码
        retry: 重试次数
        enable_thinking: 是否启用思考模式
        temperature: 温度参数，控制随机性
        top_p: nucleus采样参数
        top_k: top-k采样参数
        
    Returns:
        tuple: (响应结果, 耗时毫秒)
    """
    # https://yuque.antfin.com/hegpb4/tmyamb/tpwne93gu6a8uu64 参数说明
    start_time = time.time()
    
    try:
        completion = client.chat.completions.create(
            model=model_code,
            messages=[
                {"role": "user", "content": prompt}
            ],
            stream=False,
            temperature=temperature,
            top_p=top_p,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
                "top_k": top_k
            }
        )
        res = completion.choices[0].message.content
        
        end_time = time.time()
        time_cost = (end_time - start_time) * 1000
        print(f"模型名称：{model_code} 程序耗时: {time_cost} ms")
        return res, time_cost
        
    except Exception as e:
        end_time = time.time()
        time_cost = (end_time - start_time) * 1000
        print(f"模型{model_code}调用失败: {str(e)}")
        raise Exception(f"Call Agent Error: {str(e)}")



# 示例用法
if __name__ == "__main__":
#     prompt = """请作为一个专业的问答质量评估专家，评估以下继续问的质量。

# 原始问题query：怎么查宫颈癌疫苗接种记录呢
# 原始回答answer：要查询宫颈癌疫苗接种记录，您可以按照以下步骤操作：  1. **通过支付宝查询**:    - 打开支付宝应用。    - 导航到"市民中心"并点击进入。    - 选择"健康卫生"选项。    - 下滑至页面底部并点击"育苗通"。<cite>2</cite>    - 进入"育苗通"后，点击"打疫苗"。    - 选择"成人预约入口"，然后点击"接种记录"查看您的疫苗接种记录。  2. **通过接种单位查询**:    - 前往您接种疫苗的医院或社区卫生服务中心。    - 携带有效的身份证件如身份证或护照。<cite>3</cite>    - 请求工作人员帮助查询您的疫苗接种记录。  3. **联系当地公共卫生机构**:    - 拨打当地卫生部门提供的服务热线。    - 访问其官方网站获取相关信息。    - 查询宫颈癌疫苗接种记录。  4. **使用专用网站或APP**:<cite>3</cite>    - 根据所在地区提供的服务，访问特定的疫苗接种记录查询网站或下载相应的移动应用程序。    - 输入您的个人信息及接种日期等细节进行查询。  请注意，不同地区和机构可能有不同的查询流程和要求，因此在尝试上述方法前最好先向相关部门了解确切的操作指南。同时，确保所有查询活动都在合法合规的情况下进行，保护好个人隐私安全。
# 继续问followup_question：宫颈癌疫苗接种记录查询途径有哪些？

# 请从以下几个维度进行评估：
# 1. 问题延展性：继续问是否基于原始问答进行了有意义的延展
# 2. 信息增益：继续问是否能获取新的、有价值的信息
# 3. 逻辑关联：继续问与原始问答之间是否存在合理的逻辑关联
# 4. 实用价值：继续问的答案是否对用户有实际帮助

# 请给出是或否的评分（否表示与query或answer重复，是表示不重复），并详细说明评分理由。
# 输出格式要求："评分": 是或否, "理由": ***
# """
    prompt = """你是一个专业的医疗工具识别专家。请仔细分析模型回答，从下列工具候选集中选出最相关的三个工具，并且提取相对应的实体参数。

【用户query为空】
【模型回答】
图像中的皮肤显示出明显的干燥和粗糙特征，特别是在鼻翼和鼻尖区域。皮肤表面有细小的鳞屑和轻微的红斑，可能伴有轻微的脱皮现象。这些症状通常与皮肤屏障功能受损有关，可能导致皮肤水分流失和炎症反应。此外，皮肤的纹理看起来不均匀，可能伴有轻微的色素沉着或色斑。整体来看，皮肤状况需要进一步的护理和保湿措施来改善。

【已抽取实体】
{}

【工具候选集和参数说明】- 预约挂号（参数：科室）
- 在线问诊（参数：科室或者空字典）
- 在线购药（参数：药品）


【工具分析规则】根据是否有健康问题推荐工具：
1.若模型回答建议去某科室咨询或者就诊 → 推荐在线问诊和预约挂号工具，并且在预约挂号和在线问诊工具下面挂载科室参数
2.若模型回答未提到科室信息 → 推荐在线问诊和预约挂号工具，并且不挂载参数
3.若模型回答表明是处方单或处方记录 → 只推荐在线问诊和预约挂号工具，并且不挂载参数
4.如果模型回答没有表示是"处方单"，且明确提到了具体药物名称，则需要推荐"在线购药"工具，参数为回答提到的药品，比如：{"工具":"在线购药","参数":{"药品":["维A酸软膏"]}}
【参数提取规则】
1.预约挂号和在线问诊工具只推科室参数；在线购药工具只推药品参数
2.参数应该从【已抽取实体】或【模型回答】中选择，不要凭空创造。
3.若模型回答表明是病历文书，一般会表述患者在某某科室就诊，此时不应该抽取该科室，因为并未建议后续前往该科室就诊，所以科室参数应为空
4.若模型回答提到：建议血液、淋巴瘤门诊就诊，则抽取科室为血液科、淋巴瘤门诊
5.只有当模型回答中明确提及具体药品名称时，才推荐在线购药工具
6.若模型回答未提及具体药品名称，则不推在线购药工具并且参数为空字典{}，比如：{"工具":"","参数":{}}
【输出格式要求】
1.优先级规则：T0为空时，T1和T2必须为空；T1为空时，T2必须为空
2.参数格式：参数支持多个值，用列表格式：["值1","值2"]；无参数时使用空字典：{}
3.无匹配时：所有工具都可以为空
【强化规则】
1.请不要遗漏模型回答中明确提到建议就诊的科室
2.请不要推荐模型回答中没有明确提到的科室名称

请严格按照JSON格式输出，形如：{"T0": {"工具": "优先级第一的工具", "参数": {"相关实体类型": ["实体值1", "实体值2"]}}, "T1": {"工具": "优先级第二的工具", "参数": {"相关实体类型": ["实体值"]}}, "T2": {"工具": "优先级第三的工具", "参数": {}}, "reason": "请简要说明你做出该选择的原因"}，不要输出其他内容。
"""
    prompt = """你是一个专业的医疗工具识别专家。请仔细分析模型回答，从下列工具候选集中选出最相关的三个工具，并且提取相对应的实体参数。

【用户query为空】
【模型回答】
**初步提示**\n结合图片信息考虑**湿疹**可能性，由于皮肤诊断需要结合更多症状、病史等，建议及时就医明确病情并规范治疗。\n**皮肤描述**\n- 图片显示的是手臂内侧皮肤，存在明显的红色斑块和丘疹。\n- 红色斑块呈不规则形状，分布较为密集，颜色较深。\n- 丘疹较小，散在分布，部分区域有轻微的鳞屑。\n- 皮肤表面看起来较为干燥，有轻微的脱屑现象。\n- 这些症状与湿疹的表现相符，湿疹通常表现为红斑、丘疹和皮肤干燥。\n\n**健康建议**\n- 就诊建议：建议尽快就诊皮肤科医生，以获得专业的诊断和治疗方案。\n- 治疗方案：医生可能推荐使用外用类固醇药膏来减轻炎症和红肿，同时可能开具抗组胺药物以缓解瘙痒。\n- 生活管理：保持皮肤清洁和湿润，避免使用刺激性化妆品或洗涤剂，穿着宽松透气的衣物，避免过度抓挠患处。

【已抽取实体】
{'科室': ['皮肤科']}

【工具候选集和参数说明】- 预约挂号（参数：科室）
- 在线问诊（参数：科室或者空字典）
- 在线购药（参数：药品）


【工具分析规则】根据是否有健康问题推荐工具：
1.若模型回答建议去某科室咨询或者就诊 → 推荐在线问诊和预约挂号工具，并且在预约挂号和在线问诊工具下面挂载科室参数
2.若模型回答未提到科室信息 → 推荐在线问诊和预约挂号工具，并且不挂载参数
3.若模型回答表明是处方单或处方记录 → 只推荐在线问诊和预约挂号工具，并且不挂载参数
4.如果模型回答没有表示是"处方单"，且明确提到了具体药物名称，则需要推荐"在线购药"工具，参数为回答提到的药品，比如：{"工具":"在线购药","参数":{"药品":["维A酸软膏"]}}
【参数提取规则】
1.预约挂号和在线问诊工具只推科室参数；在线购药工具只推药品参数
2.参数应该从【已抽取实体】或【模型回答】中选择，不要凭空创造。
3.若模型回答表明是病历文书，一般会表述患者在某某科室就诊，此时不应该抽取该科室，因为并未建议后续前往该科室就诊，所以科室参数应为空
4.若模型回答提到：建议血液、淋巴瘤门诊就诊，则抽取科室为血液科、淋巴瘤门诊
5.只有当模型回答中明确提及具体药品名称时，才推荐在线购药工具
6.若模型回答未提及具体药品名称，则不推在线购药工具并且参数为空字典{}，比如：{"工具":"","参数":{}}
【输出格式要求】
1.优先级规则：T0为空时，T1和T2必须为空；T1为空时，T2必须为空
2.参数格式：参数支持多个值，用列表格式：["值1","值2"]；无参数时使用空字典：{}
3.无匹配时：所有工具都可以为空
【强化规则】
1.请不要遗漏模型回答中明确提到建议就诊的科室
2.请不要推荐模型回答中没有明确提到的科室名称

请严格按照JSON格式输出，形如：{"T0": {"工具": "优先级第一的工具", "参数": {"相关实体类型": ["实体值1", "实体值2"]}}, "T1": {"工具": "优先级第二的工具", "参数": {"相关实体类型": ["实体值"]}}, "T2": {"工具": "优先级第三的工具", "参数": {}}, "reason": "请简要说明你做出该选择的原因"}，不要输出其他内容。
"""
    # 调用单个模型
    # res_deepseek, time_deepseek = call_deepseek(prompt)
    # print("DeepSeek结果:", res_deepseek, "耗时:", time_deepseek)
    
    # res_qwen, time_qwen = call_qwen(prompt)
    # print("Qwen结果:", res_qwen, "耗时:", time_qwen)
    # res, time_cost = call_any_model_with_timer(prompt, model_code="DeepSeek-V3", retry=3)
    model_codes=["Qwen3-235B-A22B","Qwen3-30B-A3B","DeepSeek-V3","DeepSeek-R1-0528", "Qwen3-235B-A22B","Qwen2.5-32B-Instruct", "Qwen2.5-7B-Instruct"]
                               
    # 测试启用thinking，使用默认采样参数
    res, time_cost = call_any_model_with_timer_enable_thinking(
        prompt, 
        model_code=model_codes[1], 
        retry=3, 
        enable_thinking=True,
        temperature=0,
        top_p=1,
        top_k=1
    )
    print("启用thinking - 模型调用结果:", res + "...", "耗时:", time_cost)
    
    # 测试禁用thinking，使用不同的采样参数
    res, time_cost = call_any_model_with_timer_enable_thinking(
        prompt, 
        model_code=model_codes[1], 
        retry=3, 
        enable_thinking=False,
        temperature=0,
        top_p=1,
        top_k=1
    )
    print("禁用thinking - 模型调用结果:", res + "...", "耗时:", time_cost)

    # 比较两个模型
    # results = compare_models(prompt)
    # print("\n模型比较结果:")
    # print(f"DeepSeek耗时: {results['deepseek']['time_cost']} ms")
    # print(f"Qwen耗时: {results['qwen']['time_cost']} ms")

