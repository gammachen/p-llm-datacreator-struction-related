import json
from openai import OpenAI
import os

from prompt_builder import build_qa_prompt

# 配置OpenAI API密钥
# openai.api_key = "your-api-key"  # 实际使用时需要设置

def generate_qa_data(entity, knowledge_base=None):
    """生成博物馆领域的QA结构化数据"""
    # 在函数内部动态获取API密钥
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable not set")
    
    # 创建客户端实例
    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    
    prompt = build_qa_prompt(entity, knowledge_base)

    try:
        response = client.chat.completions.create(
            # model="gpt-4-turbo",
            model="qwen2:latest",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,  # 平衡创造性和准确性
            max_tokens=1024,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"生成失败: {str(e)}")
        return {"error": str(e)}

# 模拟小模型查询函数（实际应用中需要实现）
def query_small_model(question, entity):
    """使用较小模型进行快速验证"""
    # 这里是模拟实现，实际应用中需要调用真实模型
    properties = entity.get("属性", {})
    relations = entity.get("关系", [])

    # 简单模拟：检查问题中是否包含属性关键词
    for key, value in properties.items():
        if key in question:
            return str(value)

    # 检查问题中是否包含关系关键词
    for relation in relations:
        if relation["关系"] in question:
            return relation["目标"]

    return "未找到答案"

# 模拟领域模型查询函数（实际应用中需要实现）
def query_domain_model(question, domain):
    """使用专业领域模型验证"""
    # 这里是模拟实现，实际应用中需要调用真实模型
    if domain == "museum":
        # 简单模拟博物馆领域知识
        if "清明上河图" in question and "朝代" in question:
            return "北宋"
        if "故宫博物院" in question and "建立" in question:
            return "1925年"

    return "未找到答案"

def cross_model_validation(question, answer, entity):
    """使用多个模型验证答案准确性"""
    # 使用较小模型进行快速验证
    fast_model_result = query_small_model(question, entity)

    # 使用专业领域模型验证
    domain_model_result = query_domain_model(question, "museum")

    # 一致性检查
    if fast_model_result == answer or domain_model_result == answer:
        return True

    # 如果答案包含模型结果，也认为是正确的
    if fast_model_result in answer or domain_model_result in answer:
        return True

    return False