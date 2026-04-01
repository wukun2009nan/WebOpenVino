"""
测试 OpenVINO GenAI 加载 GGUF 模型
"""

import openvino_genai as ov_genai
import os

MODELS_DIR = "d:/dev/OpenVINO/models"
GGUF_MODEL = os.path.join(MODELS_DIR, "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
TOKENIZER_DIR = os.path.join(MODELS_DIR, "tokenizer")

print(f"GenAI 版本: {ov_genai.__version__}")
print(f"GGUF 模型: {GGUF_MODEL}")
print(f"模型存在: {os.path.exists(GGUF_MODEL)}")
print(f"Tokenizer 目录: {TOKENIZER_DIR}")
print(f"Tokenizer 存在: {os.path.exists(TOKENIZER_DIR)}")

print("\n正在创建 Tokenizer 对象...")
# 先创建 tokenizer 对象
tokenizer = ov_genai.Tokenizer(TOKENIZER_DIR)
print(f"Tokenizer 创建成功")

print("\n正在加载 GGUF 模型到 CPU (这可能需要几分钟)...")
# 使用 GGUF 文件路径和 tokenizer 对象
pipe = ov_genai.LLMPipeline(GGUF_MODEL, tokenizer, "CPU")
print("模型加载成功!")

# 简单测试
print("\n执行推理测试...")
result = pipe.generate("Hello", max_new_tokens=10)
print(f"结果: {result}")
