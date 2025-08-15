#!/usr/bin/env python
# -*- coding: utf-8 -*-

import unittest
import json
import os
import tempfile
from museum_finetune_generator import (
    load_museum_data,
    flatten_json,
    build_finetune_prompt,
    generate_mock_finetune_data
)


class TestMuseumFinetuneGenerator(unittest.TestCase):
    """测试博物馆微调指令生成器"""
    
    def setUp(self):
        """测试前准备"""
        # 创建测试数据
        self.test_data = {
            "museum_basic_info": {
                "opening_hours": {
                    "regular": {
                        "weekdays": "09:00-17:00",
                        "weekends": "09:00-18:00"
                    },
                    "closed_days": ["每周一"]
                },
                "ticket_policy": {
                    "general": {
                        "adult": 50,
                        "student": 25
                    }
                }
            },
            "current_exhibitions": [
                {
                    "title": "测试展览",
                    "period": "2024-01-01至2024-12-31",
                    "location": "测试展厅"
                }
            ]
        }
        
        # 创建临时文件
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, mode='w', encoding='utf-8')
        json.dump(self.test_data, self.temp_file, ensure_ascii=False)
        self.temp_file.close()
    
    def tearDown(self):
        """测试后清理"""
        # 删除临时文件
        os.unlink(self.temp_file.name)
    
    def test_load_museum_data(self):
        """测试加载博物馆数据"""
        data = load_museum_data(self.temp_file.name)
        self.assertEqual(data["museum_basic_info"]["opening_hours"]["regular"]["weekdays"], "09:00-17:00")
        self.assertEqual(data["current_exhibitions"][0]["title"], "测试展览")
    
    def test_flatten_json(self):
        """测试JSON扁平化"""
        flattened = flatten_json(self.test_data)
        self.assertEqual(flattened["museum_basic_info_opening_hours_regular_weekdays"], "09:00-17:00")
        self.assertEqual(flattened["museum_basic_info_ticket_policy_general_adult"], 50)
        self.assertEqual(flattened["current_exhibitions[0]_title"], "测试展览")
    
    def test_build_finetune_prompt(self):
        """测试构建微调提示词"""
        prompt = build_finetune_prompt(self.test_data, section="museum_basic_info")
        
        # 检查提示词是否包含关键内容
        self.assertIn("博物馆知识数据", prompt)
        self.assertIn("museum_basic_info", prompt)
        self.assertIn("opening_hours", prompt)
        self.assertIn("ticket_policy", prompt)
        self.assertNotIn("current_exhibitions", prompt)  # 应该只包含指定部分
        
        # 测试难度指定
        prompt_difficult = build_finetune_prompt(self.test_data, difficulty="困难")
        self.assertIn("难度要求：困难", prompt_difficult)
        
        # 测试主题指定
        prompt_topic = build_finetune_prompt(self.test_data, section="museum_basic_info", topic="opening_hours")
        self.assertIn("opening_hours", prompt_topic)
        self.assertNotIn("ticket_policy", prompt_topic)  # 应该只包含指定主题
    
    def test_generate_mock_finetune_data(self):
        """测试生成模拟微调数据"""
        mock_data = generate_mock_finetune_data(self.test_data)
        
        # 检查基本结构
        self.assertIn("finetune_instructions", mock_data)
        self.assertIn("metadata", mock_data)
        
        # 检查指令内容
        instructions = mock_data["finetune_instructions"]
        self.assertTrue(len(instructions) > 0)
        
        # 检查指令字段
        first_instruction = instructions[0]
        self.assertIn("instruction", first_instruction)
        self.assertIn("response", first_instruction)
        self.assertIn("type", first_instruction)
        self.assertIn("difficulty", first_instruction)


if __name__ == "__main__":
    unittest.main()