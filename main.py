import json
import time
import os
from tqdm import tqdm
from qa_generator import generate_qa_data
from validator import validate_qa_data

# 配置
KNOWLEDGE_FILE = "museum_knowledge.json"
OUTPUT_FILE = "museum_qa_dataset.json"
LOG_FILE = "generation_log.txt"

def museum_qa_generation_pipeline():
    """博物馆QA数据生成管道"""
    # 加载知识库
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)
    
    all_qa_data = []
    success_count = 0
    error_count = 0
    
    # 处理每个知识实体
    for entity in tqdm(knowledge_base, desc="生成博物馆QA数据"):
        try:
            # 生成QA数据
            generated = generate_qa_data(entity, knowledge_base)
            
            if "error" in generated:
                error_count += 1
                log_error(f"实体[{entity['实体']}]生成失败: {generated['error']}")
                continue
                
            # 验证数据
            validated = validate_qa_data(generated, entity)
            
            if validated.get("valid_qa"):
                all_qa_data.append(validated)
                success_count += 1
                print(f"成功生成实体[{entity['实体']}]的QA数据，有效问答对: {len(validated['valid_qa'])}个")
            else:
                error_count += 1
                log_error(f"实体[{entity['实体']}]验证失败，未生成有效问答对")
            
            # 避免速率限制
            time.sleep(1)
            
        except Exception as e:
            error_count += 1
            log_error(f"实体[{entity['实体']}]处理异常: {str(e)}")
    
    # 保存结果
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_qa_data, f, ensure_ascii=False, indent=2)
    
    print(f"生成完成! 成功: {success_count}, 失败: {error_count}")
    return all_qa_data

def log_error(message):
    """记录错误日志"""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

def simulate_qa_generation():
    """模拟QA生成（不调用实际API）"""
    print("正在模拟QA生成过程...")
    
    # 加载知识库
    with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        knowledge_base = json.load(f)
    
    # 模拟生成的QA数据
    simulated_qa_data = []
    
    for entity in knowledge_base:
        # 创建模拟QA数据
        qa_data = {
            "entity": entity["实体"],
            "entity_type": entity["类型"],
            "valid_qa": []
        }
        
        # 根据实体类型生成不同的问答对
        if entity["类型"] == "文物":
            # 添加事实型问题
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}创作于哪个朝代？",
                "answer": entity["属性"].get("年代", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.年代"],
                "source_entity": entity["实体"]
            })
            
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}目前收藏在哪个博物馆？",
                "answer": entity["属性"].get("收藏地", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.收藏地"],
                "source_entity": entity["实体"]
            })
            
            # 添加解释型问题
            qa_data["valid_qa"].append({
                "question": f"为什么{entity['实体']}具有重要的历史价值？",
                "answer": entity["属性"].get("文化价值", "未知"),
                "question_type": "解释型",
                "difficulty": "中等",
                "knowledge_source": ["属性.文化价值", "属性.描述"],
                "source_entity": entity["实体"]
            })
            
            # 添加关联型问题
            if entity.get("关系"):
                relation = entity["关系"][0]
                qa_data["valid_qa"].append({
                    "question": f"{entity['实体']}与{relation['目标']}有什么关系？",
                    "answer": f"{entity['实体']}{relation['关系']}{relation['目标']}",
                    "question_type": "关联型",
                    "difficulty": "中等",
                    "knowledge_source": ["关系.0"],
                    "source_entity": entity["实体"]
                })
        
        elif entity["类型"] == "博物馆":
            # 添加事实型问题
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}位于哪里？",
                "answer": entity["属性"].get("地点", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.地点"],
                "source_entity": entity["实体"]
            })
            
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}的开放时间是什么？",
                "answer": entity["属性"].get("开放时间", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.开放时间"],
                "source_entity": entity["实体"]
            })
            
            # 添加特色藏品问题
            if "特色藏品" in entity["属性"]:
                qa_data["valid_qa"].append({
                    "question": f"{entity['实体']}有哪些特色藏品？",
                    "answer": "、".join(entity["属性"]["特色藏品"]),
                    "question_type": "事实型",
                    "difficulty": "中等",
                    "knowledge_source": ["属性.特色藏品"],
                    "source_entity": entity["实体"]
                })
        
        elif entity["类型"] == "展览":
            # 添加事实型问题
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}的展出时间是什么？",
                "answer": entity["属性"].get("时间", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.时间"],
                "source_entity": entity["实体"]
            })
            
            qa_data["valid_qa"].append({
                "question": f"{entity['实体']}的主题是什么？",
                "answer": entity["属性"].get("主题", "未知"),
                "question_type": "事实型",
                "difficulty": "简单",
                "knowledge_source": ["属性.主题"],
                "source_entity": entity["实体"]
            })
            
            # 添加特色展品问题
            if "特色展品" in entity["属性"]:
                qa_data["valid_qa"].append({
                    "question": f"{entity['实体']}有哪些特色展品？",
                    "answer": "、".join(entity["属性"]["特色展品"]),
                    "question_type": "事实型",
                    "difficulty": "中等",
                    "knowledge_source": ["属性.特色展品"],
                    "source_entity": entity["实体"]
                })
        
        simulated_qa_data.append(qa_data)
        print(f"模拟生成实体[{entity['实体']}]的QA数据，问答对: {len(qa_data['valid_qa'])}个")
    
    # 保存模拟结果
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(simulated_qa_data, f, ensure_ascii=False, indent=2)
    
    print(f"模拟生成完成! 共生成{len(simulated_qa_data)}个实体的QA数据")
    return simulated_qa_data

if __name__ == "__main__":
    # 检查是否设置了API密钥
    from dotenv import load_dotenv
    load_dotenv()
    
    if os.environ.get("OPENAI_API_KEY"):
        print("使用实际API生成QA数据...")
        museum_qa_generation_pipeline()
    else:
        print("未设置OpenAI API密钥，将使用模拟数据...")
        simulate_qa_generation()