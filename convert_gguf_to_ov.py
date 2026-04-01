"""
将本地 GGUF 模型转换为 OpenVINO IR 格式
方案：利用 OpenVINO GenAI 的在线 GGUF Reader，加载后导出
"""

import openvino_genai as ov_genai
import os
import time

# 配置
GGUF_MODEL = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
TOKENIZER_DIR = "d:/dev/OpenVINO/models/tokenizer"
OUTPUT_DIR = "d:/dev/OpenVINO/models/qwen2.5-7b-ov-from-gguf"

print("=" * 60)
print("GGUF → OpenVINO 转换工具")
print("=" * 60)
print(f"输入: {GGUF_MODEL}")
print(f"输出: {OUTPUT_DIR}")
print(f"模型大小: {os.path.getsize(GGUF_MODEL) / 1024**3:.2f} GB")

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n步骤 1: 加载 GGUF 模型到内存...")
print("注意: 这一步需要 10-20 分钟")
start_time = time.time()

tokenizer = ov_genai.Tokenizer(TOKENIZER_DIR)
pipe = ov_genai.LLMPipeline(GGUF_MODEL, tokenizer, "CPU")

load_time = time.time() - start_time
print(f"✓ 模型加载完成，耗时: {load_time:.1f} 秒")

print("\n步骤 2: 保存为 OpenVINO 格式...")
# OpenVINO GenAI 2025.4.1 可能没有直接的 save 方法
# 需要检查 API

try:
    # 尝试保存模型
    pipe.save(OUTPUT_DIR)
    print(f"✓ 转换成功! 输出目录: {OUTPUT_DIR}")
except AttributeError:
    print("✗ 当前 OpenVINO GenAI 版本不支持导出已加载的 GGUF")
    print("\n替代方案:")
    print("1. 使用 optimum-cli 从 HuggingFace 下载并转换")
    print("2. 或使用原始 PyTorch 模型进行转换")
    print("\n当前可用的是加载后的 pipeline 对象，可以直接推理")
    
    # 测试推理
    print("\n测试推理...")
    result = pipe.generate("你好", max_new_tokens=20)
    print(f"结果: {result}")
    print("\n虽然无法导出，但每次运行此脚本后 pipeline 可用于推理")
