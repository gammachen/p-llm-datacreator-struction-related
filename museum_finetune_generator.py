import json
import os
import random
from openai import OpenAI
from datetime import datetime


def load_museum_data(file_path):
    """加载博物馆知识数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def flatten_json(json_obj, prefix='', result=None, separator='_'):
    """将嵌套的JSON结构扁平化，便于构建提示词"""
    if result is None:
        result = {}
    
    if isinstance(json_obj, dict):
        for key, value in json_obj.items():
            new_key = f"{prefix}{separator}{key}" if prefix else key
            flatten_json(value, new_key, result, separator)
    elif isinstance(json_obj, list):
        for i, item in enumerate(json_obj):
            new_key = f"{prefix}[{i}]"
            flatten_json(item, new_key, result, separator)
    else:
        result[prefix] = json_obj
    
    return result


def build_finetune_prompt(museum_data, section=None, topic=None, difficulty=None):
    """构建用于生成微调指令的提示词
    
    Args:
        museum_data: 博物馆知识数据
        section: 指定数据的特定部分 (如 'museum_basic_info', 'current_exhibitions')
        topic: 指定主题 (如 'opening_hours', 'ticket_policy')
        difficulty: 指定难度级别 ('简单', '中等', '困难')
    """
    # 选择数据部分
    if section and section in museum_data:
        data_to_use = {section: museum_data[section]}
    else:
        # 随机选择1-3个部分
        sections = random.sample(list(museum_data.keys()), random.randint(1, 3))
        data_to_use = {section: museum_data[section] for section in sections}
    
    # 如果指定了主题，进一步筛选数据
    if topic:
        filtered_data = {}
        for section_key, section_value in data_to_use.items():
            if isinstance(section_value, dict) and topic in section_value:
                filtered_data[section_key] = {topic: section_value[topic]}
            elif isinstance(section_value, list):
                # 对于列表类型，检查每个项目
                filtered_items = []
                for item in section_value:
                    if isinstance(item, dict) and topic in item:
                        filtered_items.append({topic: item[topic]})
                if filtered_items:
                    filtered_data[section_key] = filtered_items
        if filtered_data:
            data_to_use = filtered_data
    
    # 构建提示词
    prompt = f"""
请基于以下博物馆领域的结构化知识，生成高质量的微调指令。这些指令将用于训练大型语言模型，使其能够准确回答关于博物馆的各类问题。

### 博物馆知识数据
```json
{json.dumps(data_to_use, ensure_ascii=False, indent=2)}
```

### 生成要求
1. 生成5个不同类型的指令-回复对，包括：
   - 问答型指令（询问特定信息）
   - 解释型指令（要求解释概念或背景）
   - 比较型指令（要求比较不同元素）
   - 推理型指令（基于给定信息进行推理）
   - 创意型指令（基于知识进行创意输出，如导览脚本）

2. 指令应该多样化，覆盖不同难度级别
"""

    # 根据难度级别添加特定要求
    if difficulty == "简单":
        prompt += """
3. 难度要求：简单
   - 直接询问单一事实信息
   - 问题简短明确
   - 答案可以直接从数据中获取
   - 适合初级博物馆访客
"""
    elif difficulty == "中等":
        prompt += """
3. 难度要求：中等
   - 需要整合多个信息点
   - 可能涉及简单推理
   - 问题更加具体和深入
   - 适合对博物馆有一定了解的访客
"""
    elif difficulty == "困难":
        prompt += """
3. 难度要求：困难
   - 需要综合分析多个知识点
   - 涉及复杂推理或专业知识
   - 可能需要跨领域思考
   - 适合博物馆专业人士或研究者
"""
    else:
        prompt += """
3. 难度分布：
   - 简单：40%（直接询问单一事实）
   - 中等：40%（需要整合多个信息点）
   - 困难：20%（需要综合分析和推理）
"""

    # 添加输出格式要求
    prompt += """

4. 输出格式要求：
```json
{
  "finetune_instructions": [
    {
      "instruction": "指令内容",
      "response": "模型应该生成的回复",
      "type": "问答型/解释型/比较型/推理型/创意型",
      "difficulty": "简单/中等/困难",
      "knowledge_source": ["使用的知识点"],
      "notes": "设计意图说明（可选）"
    }
  ]
}
```

5. 博物馆领域特定要求：
   - 指令应体现博物馆专业性和教育功能
   - 回复应准确反映博物馆实际情况
   - 适当融入文化传承和公共服务理念
   - 考虑不同类型访客的需求（如家庭、学生、研究者）

请确保生成的指令-回复对严格基于提供的知识数据，不要编造不存在的信息。
"""

    return prompt


def generate_finetune_instructions(museum_data, section=None, topic=None, difficulty=None):
    """生成微调指令数据"""
    # 获取API密钥
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("警告: 未设置OPENAI_API_KEY环境变量，将返回模拟数据")
        return generate_mock_finetune_data(museum_data, section, topic, difficulty)
    
    # 创建OpenAI客户端
    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    
    # 构建提示词
    prompt = build_finetune_prompt(museum_data, section, topic, difficulty)
    
    try:
        # 调用OpenAI API
        response = client.chat.completions.create(
            # model="gpt-4-turbo",  # 或其他适合的模型
            model="qwen2:latest",  # 或其他适合的模型
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,  # 适当提高创造性
            max_tokens=2048,
            response_format={"type": "json_object"}
        )
        
        # 解析响应
        result = json.loads(response.choices[0].message.content)
        
        # 添加元数据
        result["metadata"] = {
            "generated_at": datetime.now().isoformat(),
            "section": section,
            "topic": topic,
            "difficulty": difficulty
        }
        
        return result
    except Exception as e:
        print(f"生成失败: {str(e)}")
        return {"error": str(e)}


def generate_mock_finetune_data(museum_data, section=None, topic=None, difficulty=None):
    """生成模拟的微调指令数据（当API密钥未设置时使用）"""
    # 简单的模拟数据
    mock_data = {
        "finetune_instructions": [
            {
                "instruction": "请介绍博物馆的开放时间。",
                "response": "博物馆的常规开放时间是：工作日09:00-17:00，周末09:00-18:00。每周一和春节初一闭馆。特殊节假日会有调整，如国庆节期间为08:30-19:00。最后入场时间为闭馆前30分钟。",
                "type": "问答型",
                "difficulty": "简单",
                "knowledge_source": ["museum_basic_info_opening_hours"]
            },
            {
                "instruction": "解释博物馆的会员制度有哪些优势？",
                "response": "博物馆会员制度的年费为200元，提供多项优势：会员可以无限次参观博物馆，享受专属导览服务，以及在博物馆商店购物时获得折扣。这对于经常参观博物馆的访客来说非常划算，不仅节省门票费用，还能获得更丰富的博物馆体验。",
                "type": "解释型",
                "difficulty": "中等",
                "knowledge_source": ["museum_basic_info_ticket_policy_membership"]
            }
        ],
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "section": section,
            "topic": topic,
            "difficulty": difficulty,
            "note": "模拟数据，非API生成"
        }
    }
    
    return mock_data


def save_finetune_instructions(data, output_file):
    """保存生成的微调指令到文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"微调指令已保存至: {output_file}")


def main():
    # 配置参数
    data_file = "/Users/shhaofu/Code/cursor-projects/p-llm-datacreator-struction-related/museum_knowledge_more.json"
    output_file = "/Users/shhaofu/Code/cursor-projects/p-llm-datacreator-struction-related/museum_finetune_instructions.json"
    
    # 加载数据
    museum_data = load_museum_data(data_file)
    
    # 生成不同部分和难度的微调指令
    all_instructions = []
    
    # 为每个主要部分生成指令
    sections = list(museum_data.keys())
    for section in sections:
        # 为每个部分生成不同难度的指令
        for difficulty in ["简单", "中等", "困难"]:
            result = generate_finetune_instructions(museum_data, section=section, difficulty=difficulty)
            if "finetune_instructions" in result:
                all_instructions.extend(result["finetune_instructions"])
    
    # 保存所有指令
    final_data = {
        "finetune_instructions": all_instructions,
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "total_instructions": len(all_instructions),
            "source_data": data_file
        }
    }
    
    save_finetune_instructions(final_data, output_file)


if __name__ == "__main__":
    main()