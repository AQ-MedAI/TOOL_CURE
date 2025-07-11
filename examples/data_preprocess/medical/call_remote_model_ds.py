#!/usr/bin/env python
# -*- coding=utf-8 -*-
# https://yuque.antfin.com/fw0l97/vaeae8/yq3mqoz9uigzhoo1#


"""
@Author: 万毅
@Date: 2025/3/24 20:34
@Description: 调用Agent平台服务
"""

import time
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
        
        
def call_any_model_with_timer(prompt, model_code, retry=3):
    """
    通用大模型调用函数，输入prompt、model_code、retry，返回(响应结果, 耗时毫秒)
    """
    start_time = time.time()
    res = generate(prompt=prompt, model_code=model_code, retry=retry)
    end_time = time.time()
    time_cost = (end_time - start_time) * 1000
    print(f"程序耗时: {time_cost} ms")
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


# 示例用法
if __name__ == "__main__":
    prompt = """请作为一个专业的问答质量评估专家，评估以下继续问的质量。

原始问题query：怎么查宫颈癌疫苗接种记录呢
原始回答answer：要查询宫颈癌疫苗接种记录，您可以按照以下步骤操作：  1. **通过支付宝查询**:    - 打开支付宝应用。    - 导航到"市民中心"并点击进入。    - 选择"健康卫生"选项。    - 下滑至页面底部并点击"育苗通"。<cite>2</cite>    - 进入"育苗通"后，点击"打疫苗"。    - 选择"成人预约入口"，然后点击"接种记录"查看您的疫苗接种记录。  2. **通过接种单位查询**:    - 前往您接种疫苗的医院或社区卫生服务中心。    - 携带有效的身份证件如身份证或护照。<cite>3</cite>    - 请求工作人员帮助查询您的疫苗接种记录。  3. **联系当地公共卫生机构**:    - 拨打当地卫生部门提供的服务热线。    - 访问其官方网站获取相关信息。    - 查询宫颈癌疫苗接种记录。  4. **使用专用网站或APP**:<cite>3</cite>    - 根据所在地区提供的服务，访问特定的疫苗接种记录查询网站或下载相应的移动应用程序。    - 输入您的个人信息及接种日期等细节进行查询。  请注意，不同地区和机构可能有不同的查询流程和要求，因此在尝试上述方法前最好先向相关部门了解确切的操作指南。同时，确保所有查询活动都在合法合规的情况下进行，保护好个人隐私安全。
继续问followup_question：宫颈癌疫苗接种记录查询途径有哪些？

请从以下几个维度进行评估：
1. 问题延展性：继续问是否基于原始问答进行了有意义的延展
2. 信息增益：继续问是否能获取新的、有价值的信息
3. 逻辑关联：继续问与原始问答之间是否存在合理的逻辑关联
4. 实用价值：继续问的答案是否对用户有实际帮助

请给出是或否的评分（否表示与query或answer重复，是表示不重复），并详细说明评分理由。
输出格式要求："评分": 是或否, "理由": ***
"""
    
    # 调用单个模型
    # res_deepseek, time_deepseek = call_deepseek(prompt)
    # print("DeepSeek结果:", res_deepseek, "耗时:", time_deepseek)
    
    # res_qwen, time_qwen = call_qwen(prompt)
    # print("Qwen结果:", res_qwen, "耗时:", time_qwen)

    res, time_cost = call_any_model_with_timer(prompt, model_code="DeepSeek-V3", retry=3)
    print("模型调用结果:", res, "耗时:", time_cost)
    
    # 比较两个模型
    # results = compare_models(prompt)
    # print("\n模型比较结果:")
    # print(f"DeepSeek耗时: {results['deepseek']['time_cost']} ms")
    # print(f"Qwen耗时: {results['qwen']['time_cost']} ms")

