#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import argparse
import os
from museum_finetune_generator import (
    load_museum_data,
    generate_finetune_instructions,
    save_finetune_instructions
)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="生成博物馆领域微调指令")
    
    parser.add_argument(
        "--data", 
        type=str, 
        default="museum_knowledge_more.json",
        help="博物馆知识数据文件路径"
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="museum_finetune_instructions.json",
        help="输出文件路径"
    )
    
    parser.add_argument(
        "--section", 
        type=str, 
        help="指定要使用的数据部分，如'museum_basic_info'、'current_exhibitions'等"
    )
    
    parser.add_argument(
        "--topic", 
        type=str, 
        help="指定主题，如'opening_hours'、'ticket_policy'等"
    )
    
    parser.add_argument(
        "--difficulty", 
        type=str, 
        choices=["简单", "中等", "困难"],
        help="指定难度级别"
    )
    
    parser.add_argument(
        "--count", 
        type=int, 
        default=5,
        help="生成的指令组数（每组包含5个不同类型的指令）"
    )
    
    parser.add_argument(
        "--list-sections", 
        action="store_true",
        help="列出数据文件中的所有部分"
    )
    
    return parser.parse_args()


def list_data_sections(data_file):
    """列出数据文件中的所有部分和主题"""
    try:
        data = load_museum_data(data_file)
        print("\n数据文件中的部分:")
        for section, content in data.items():
            print(f"- {section}")
            
            # 如果是字典，显示其键
            if isinstance(content, dict):
                for key in content.keys():
                    print(f"  └─ {key}")
                    
            # 如果是列表且非空，显示第一个元素的键（如果是字典）
            elif isinstance(content, list) and content and isinstance(content[0], dict):
                print(f"  └─ [列表] 包含{len(content)}个项目，示例键:")
                for key in content[0].keys():
                    print(f"     └─ {key}")
    except Exception as e:
        print(f"读取数据文件失败: {str(e)}")


def main():
    args = parse_arguments()
    
    # 检查是否只需要列出数据部分
    if args.list_sections:
        list_data_sections(args.data)
        return
    
    # 加载数据
    try:
        museum_data = load_museum_data(args.data)
        print(f"已加载数据文件: {args.data}")
    except Exception as e:
        print(f"加载数据文件失败: {str(e)}")
        return
    
    # 生成指令
    all_instructions = []
    
    for i in range(args.count):
        print(f"生成第 {i+1}/{args.count} 组指令...")
        result = generate_finetune_instructions(
            museum_data, 
            section=args.section, 
            topic=args.topic, 
            difficulty=args.difficulty
        )
        
        if "finetune_instructions" in result:
            all_instructions.extend(result["finetune_instructions"])
        elif "error" in result:
            print(f"生成失败: {result['error']}")
    
    # 保存结果
    if all_instructions:
        final_data = {
            "finetune_instructions": all_instructions,
            "metadata": {
                "total_instructions": len(all_instructions),
                "source_data": args.data,
                "parameters": {
                    "section": args.section,
                    "topic": args.topic,
                    "difficulty": args.difficulty,
                    "count": args.count
                }
            }
        }
        
        save_finetune_instructions(final_data, args.output)
        print(f"共生成 {len(all_instructions)} 条微调指令")
    else:
        print("未生成任何指令")


if __name__ == "__main__":
    # 检查环境变量
    from dotenv import load_dotenv
    load_dotenv()
    
    if not os.environ.get("OPENAI_API_KEY"):
        print("警告: 未设置OPENAI_API_KEY环境变量，将使用模拟数据")
    
    main()