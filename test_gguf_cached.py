"""
OpenVINO GGUF 模型加载
"""

import openvino_genai as ov_genai
import os
import time

MODELS_DIR = "d:/dev/OpenVINO/models"
GGUF_MODEL = os.path.join(MODELS_DIR, "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
TOKENIZER_DIR = os.path.join(MODELS_DIR, "tokenizer")

print(f"GenAI 版本: {ov_genai.__version__}")
print(f"GGUF 模型: {GGUF_MODEL} ({os.path.getsize(GGUF_MODEL) / 1024**3:.2f} GB)")

print("\n正在创建 Tokenizer...")
tokenizer = ov_genai.Tokenizer(TOKENIZER_DIR)

print("正在加载 GGUF 模型到 CPU (首次需要 10-20 分钟)...")
start_time = time.time()

pipe = ov_genai.LLMPipeline(GGUF_MODEL, tokenizer, "CPU")

load_time = time.time() - start_time
print(f"模型加载完成! 耗时: {load_time:.1f} 秒")

# 简单测试
print("\n执行推理测试...")
result = pipe.generate("你好", max_new_tokens=30)
print(f"结果: {result}")
