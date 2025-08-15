import json
import re

def build_qa_prompt(entity, knowledge_base=None):
    """构建博物馆领域QA生成的Prompt"""
    prompt = f'''
请基于以下博物馆知识生成多样化的问答对(QA)：

### 知识实体
名称：{entity['实体']}
类型：{entity['类型']}

### 属性信息
{json.dumps(entity['属性'], ensure_ascii=False, indent=2)}

### 关系信息
{json.dumps(entity['关系'], ensure_ascii=False, indent=2) if entity.get('关系') else "无"}

### 生成要求
1. 生成5个不同类型的问答对，包括：
   - 2个事实型问题（直接询问属性信息）
   - 2个解释型问题（要求解释背景或意义）
   - 1个关联型问题（涉及相关实体或关系）
   
2. 问题应多样化，覆盖不同难度级别
3. 答案必须严格基于提供的知识，不得编造信息
4. 使用JSON格式输出，结构如下：
{{
  "entity": "{entity['实体']}",
  "entity_type": "{entity['类型']}",
  "qa_pairs": [
    {{
      "question": "...",
      "answer": "...",
      "question_type": "事实型/解释型/关联型",
      "difficulty": "简单/中等/困难",
      "knowledge_source": ["属性/关系中的具体字段名"]
    }}
  ]
}}
'''
    
    # 添加实体类型特定指南
    prompt += f"\n5. 对于{entity['类型']}类实体，{get_entity_specific_guidelines(entity['类型'])}"
    
    # 添加难度控制
    prompt += '''
6. 难度控制：
   - 简单问题：直接查询单一事实
   - 中等问题：需要理解概念或简单推理
   - 困难问题：需要综合分析多个知识点
   
7. 问题类型比例：
   - 简单：40%
   - 中等：40%
   - 困难：20%
'''
    
    # 添加上下文增强（如果提供了知识库）
    if knowledge_base:
        context = enrich_with_context(entity, knowledge_base)
        if context["related_entities"]:
            prompt += f"\n相关实体：{json.dumps(context['related_entities'], ensure_ascii=False)}"
    
    return prompt

def get_entity_specific_guidelines(entity_type):
    """获取博物馆实体类型的特定生成指南"""
    guidelines = {
        "文物": "问题应聚焦历史背景、艺术价值、制作工艺和文化意义",
        "博物馆": "问题应涵盖开放信息、馆藏特色、历史沿革和游客服务",
        "展览": "问题应涉及展览主题、展品亮点、时间地点和教育意义",
        "历史人物": "问题应关注人物生平、历史贡献和与文物的关系"
    }
    return guidelines.get(entity_type, "问题应全面覆盖实体各个方面")

def find_entity_by_name(entity_name, knowledge_base):
    """根据实体名称在知识库中查找实体"""
    for entity in knowledge_base:
        if entity["实体"] == entity_name:
            return entity
    return None

def enrich_with_context(entity, knowledge_base):
    """为实体添加上下文信息"""
    context = {"related_entities": []}
    
    # 添加相关实体信息
    if "关系" in entity:
        for relation in entity["关系"]:
            target_entity = find_entity_by_name(relation["目标"], knowledge_base)
            if target_entity:
                context["related_entities"].append({
                    "name": target_entity["实体"],
                    "type": target_entity["类型"],
                    "relation": relation["关系"]
                })
    
    # 添加同类型实体示例
    same_type_entities = [e for e in knowledge_base if e["类型"] == entity["类型"] and e["实体"] != entity["实体"]]
    if same_type_entities:
        context["similar_entities"] = [e["实体"] for e in same_type_entities[:3]]
    
    return context

def evaluate_difficulty(question, entity):
    """动态评估问题难度"""
    # 基于问题长度和复杂度
    word_count = len(question.split())
    complexity = 0
    
    # 检查问题中是否包含多个概念
    if "和" in question or "比较" in question:
        complexity += 1
        
    # 检查是否需要多步推理
    if "为什么" in question or "如何" in question:
        complexity += 1
        
    # 确定难度级别
    if word_count < 8 and complexity == 0:
        return "简单"
    elif word_count < 12 and complexity < 2:
        return "中等"
    else:
        return "困难"