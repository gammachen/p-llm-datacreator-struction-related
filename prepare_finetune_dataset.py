#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import argparse
import os
import random
from datetime import datetime


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="准备博物馆领域微调数据集")
    
    parser.add_argument(
        "--input", 
        type=str, 
        default="museum_finetune_instructions.json",
        help="微调指令文件路径"
    )
    
    parser.add_argument(
        "--output", 
        type=str, 
        default="museum_finetune_dataset.jsonl",
        help="输出的微调数据集文件路径"
    )
    
    parser.add_argument(
        "--format", 
        type=str, 
        choices=["openai", "alpaca", "llama", "qwen"],
        default="openai",
        help="微调数据集格式"
    )
    
    parser.add_argument(
        "--split", 
        type=float, 
        default=0.1,
        help="验证集比例（0-1之间）"
    )
    
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="随机种子"
    )
    
    return parser.parse_args()


def load_instructions(file_path):
    """加载微调指令"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data.get("finetune_instructions", [])


def convert_to_openai_format(instruction):
    """转换为OpenAI微调格式"""
    return {
        "messages": [
            {"role": "system", "content": "你是一个专业的博物馆知识助手，能够准确回答关于博物馆的各类问题。"},
            {"role": "user", "content": instruction["instruction"]},
            {"role": "assistant", "content": instruction["response"]}
        ]
    }


def convert_to_alpaca_format(instruction):
    """转换为Alpaca微调格式"""
    return {
        "instruction": instruction["instruction"],
        "input": "",  # Alpaca格式可以有输入字段，这里留空
        "output": instruction["response"]
    }


def convert_to_llama_format(instruction):
    """转换为LLaMA微调格式"""
    return {
        "text": f"<s>[INST] {instruction['instruction']} [/INST] {instruction['response']}</s>"
    }


def convert_to_qwen_format(instruction):
    """转换为Qwen微调格式"""
    return {
        "conversation": [
            {
                "system": "你是一个专业的博物馆知识助手，能够准确回答关于博物馆的各类问题。",
                "input": instruction["instruction"],
                "output": instruction["response"]
            }
        ]
    }


def prepare_dataset(instructions, format_type, split_ratio, seed):
    """准备微调数据集"""
    # 设置随机种子
    random.seed(seed)
    
    # 随机打乱指令
    random.shuffle(instructions)
    
    # 分割训练集和验证集
    split_idx = int(len(instructions) * split_ratio)
    val_instructions = instructions[:split_idx]
    train_instructions = instructions[split_idx:]
    
    # 转换格式
    format_converters = {
        "openai": convert_to_openai_format,
        "alpaca": convert_to_alpaca_format,
        "llama": convert_to_llama_format,
        "qwen": convert_to_qwen_format
    }
    
    converter = format_converters.get(format_type)
    if not converter:
        raise ValueError(f"不支持的格式: {format_type}")
    
    train_data = [converter(inst) for inst in train_instructions]
    val_data = [converter(inst) for inst in val_instructions]
    
    return train_data, val_data


def save_jsonl(data, file_path):
    """保存为JSONL格式"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def main():
    args = parse_arguments()
    
    # 加载指令
    try:
        instructions = load_instructions(args.input)
        print(f"已加载 {len(instructions)} 条微调指令")
    except Exception as e:
        print(f"加载指令文件失败: {str(e)}")
        return
    
    # 准备数据集
    try:
        train_data, val_data = prepare_dataset(
            instructions, 
            args.format, 
            args.split, 
            args.seed
        )
        print(f"已准备 {len(train_data)} 条训练数据和 {len(val_data)} 条验证数据")
    except Exception as e:
        print(f"准备数据集失败: {str(e)}")
        return
    
    # 保存数据集
    output_base = os.path.splitext(args.output)[0]
    train_output = f"{output_base}_train.jsonl"
    val_output = f"{output_base}_val.jsonl"
    
    try:
        save_jsonl(train_data, train_output)
        save_jsonl(val_data, val_output)
        print(f"训练集已保存至: {train_output}")
        print(f"验证集已保存至: {val_output}")
        
        # 保存元数据
        metadata = {
            "format": args.format,
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "split_ratio": args.split,
            "seed": args.seed,
            "created_at": datetime.now().isoformat(),
            "source_file": args.input
        }
        
        metadata_file = f"{output_base}_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"元数据已保存至: {metadata_file}")
        
    except Exception as e:
        print(f"保存数据集失败: {str(e)}")


if __name__ == "__main__":
    main()