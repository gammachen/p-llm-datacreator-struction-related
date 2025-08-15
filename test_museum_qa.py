import json
import os
from prompt_builder import build_qa_prompt, get_entity_specific_guidelines
from validator import validate_qa_data

def test_prompt_builder():
    """测试Prompt构建功能"""
    print("\n=== 测试Prompt构建 ===")
    
    # 加载知识库
    with open("museum_knowledge.json", "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)
    
    # 选择一个测试实体
    test_entity = knowledge_base[0]  # 清明上河图
    
    # 测试Prompt构建
    prompt = build_qa_prompt(test_entity, knowledge_base)
    print(f"为实体 '{test_entity['实体']}' 生成的Prompt长度: {len(prompt)}字符")
    print(f"Prompt前200字符: {prompt[:200]}...")
    
    # 测试实体特定指南
    for entity_type in ["文物", "博物馆", "展览", "历史人物"]:
        guideline = get_entity_specific_guidelines(entity_type)
        print(f"实体类型 '{entity_type}' 的指南: {guideline}")
    
    return True

def test_validator():
    """测试验证功能"""
    print("\n=== 测试验证功能 ===")
    
    # 加载知识库
    with open("museum_knowledge.json", "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)
    
    # 选择一个测试实体
    test_entity = knowledge_base[0]  # 清明上河图
    
    # 创建一个模拟的生成QA数据
    mock_qa_data = {
        "entity": "清明上河图",
        "entity_type": "文物",
        "qa_pairs": [
            {
                "question": "清明上河图创作于哪个朝代？",
                "answer": "北宋",
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.年代"]
            },
            {
                "question": "清明上河图的作者是谁？",
                "answer": "张择端",
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.作者"]
            },
            {
                "question": "为什么清明上河图具有重要的历史价值？",
                "answer": "因为它生动描绘了北宋都城东京的城市面貌和当时社会各阶层人民的生活状况，是研究北宋城市生活、建筑、交通的重要史料。",
                "question_type": "解释型",
                "difficulty": "中等",
                "knowledge_source": ["属性.描述", "属性.文化价值"]
            },
            {
                "question": "清明上河图与汴京有什么关系？",
                "answer": "清明上河图描绘了汴京的城市面貌。",
                "question_type": "关联型",
                "difficulty": "中等",
                "knowledge_source": ["关系.0"]
            }
        ]
    }
    
    # 测试验证功能
    validated = validate_qa_data(mock_qa_data, test_entity)
    print(f"验证前QA对数量: {len(mock_qa_data['qa_pairs'])}")
    print(f"验证后有效QA对数量: {len(validated['valid_qa'])}")
    
    # 输出验证后的第一个QA对
    if validated['valid_qa']:
        first_qa = validated['valid_qa'][0]
        print(f"\n验证后的第一个QA对:")
        print(f"问题: {first_qa['question']}")
        print(f"答案: {first_qa['answer']}")
        print(f"问题类型: {first_qa['question_type']}")
        print(f"难度: {first_qa['difficulty']}")
        print(f"知识来源: {first_qa['knowledge_source']}")
        print(f"源实体: {first_qa['source_entity']}")
    
    return True

def run_tests():
    """运行所有测试"""
    print("开始测试博物馆领域结构化知识生成系统...\n")
    
    tests = [
        ("Prompt构建测试", test_prompt_builder),
        ("验证功能测试", test_validator)
    ]
    
    success_count = 0
    for test_name, test_func in tests:
        try:
            print(f"\n正在运行: {test_name}")
            result = test_func()
            if result:
                print(f"✓ {test_name} 通过!")
                success_count += 1
            else:
                print(f"✗ {test_name} 失败!")
        except Exception as e:
            print(f"✗ {test_name} 出错: {str(e)}")
    
    print(f"\n测试完成! {success_count}/{len(tests)} 测试通过")

if __name__ == "__main__":
    run_tests()