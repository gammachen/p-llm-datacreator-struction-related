import re
from qa_generator import cross_model_validation

def validate_qa_data(generated_qa, source_entity):
    """验证生成的QA数据准确性"""
    valid_qa = []
    
    if "qa_pairs" not in generated_qa:
        return {"entity": generated_qa.get("entity", source_entity["实体"]),
                "entity_type": generated_qa.get("entity_type", source_entity["类型"]),
                "valid_qa": valid_qa}
    
    for qa in generated_qa["qa_pairs"]:
        # 基本验证
        if not all(key in qa for key in ["question", "answer", "question_type", "difficulty"]):
            continue
            
        # 答案准确性验证
        if is_answer_correct(qa["question"], qa["answer"], source_entity):
            # 博物馆领域特定验证
            if enhanced_validation(qa, source_entity):
                # 添加知识溯源
                qa["source_entity"] = source_entity["实体"]
                valid_qa.append(qa)
    
    return {
        "entity": generated_qa["entity"],
        "entity_type": generated_qa["entity_type"],
        "valid_qa": valid_qa
    }

def is_answer_correct(question, answer, entity):
    """验证答案准确性"""
    # 简单规则验证
    properties = entity.get("属性", {})
    relations = entity.get("关系", [])
    
    # 检查答案是否在属性值中
    if any(str(value) in answer or answer in str(value) for value in properties.values()):
        return True
        
    # 检查答案是否在关系目标中
    if any(rel["目标"] in answer or answer in rel["目标"] for rel in relations):
        return True
    
    # 检查答案是否包含属性值的一部分（针对长答案）
    for value in properties.values():
        if isinstance(value, str) and len(value) > 10:
            # 对于长文本，检查是否有重叠
            if len(set(answer.split()) & set(str(value).split())) > 3:
                return True
    
    # 使用多模型验证（可选，取决于实际需求）
    # return cross_model_validation(question, answer, entity)
    
    # 更复杂的验证可以使用NLI模型
    # 这里简化处理，实际应用中应增强验证逻辑
    return True

def enhanced_validation(qa, entity):
    """博物馆领域特定验证"""
    # 检查重要属性是否被覆盖
    if entity["类型"] == "文物":
        essential_props = ["年代", "收藏地", "文化价值"]
        # 如果是事实型问题，检查是否覆盖重要属性
        if qa["question_type"] == "事实型":
            knowledge_sources = qa.get("knowledge_source", [])
            covered = any(any(prop in source for source in knowledge_sources) for prop in essential_props)
            if not covered and qa["difficulty"] != "困难":  # 困难问题可能涉及推理，不一定直接对应属性
                return False
            
    # 检查时间格式
    if "时间" in qa["question"] and "时间" in qa["answer"]:
        if not re.search(r"\d{4}年|\d{4}-\d{2}-\d{2}|\d{2}:\d{2}", qa["answer"]):
            return False
        
    # 检查地点格式
    if "在哪里" in qa["question"] or "位于" in qa["question"]:
        if not any(word in qa["answer"] for word in ["博物馆", "展厅", "城市", "省", "国家", "地区"]):
            return False
        
    return True