"""
OpenVINO LLM 推理服务
支持 OpenVINO IR 格式模型（秒级加载）
"""

import openvino_genai as ov_genai
import os
import time

# 使用 OpenVINO 官方模型
MODEL_PATH = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov"

print("=" * 60)
print("OpenVINO LLM 推理服务")
print("=" * 60)
print(f"模型: {os.path.basename(MODEL_PATH)}")

print("\n正在加载模型...")
start = time.time()

pipe = ov_genai.LLMPipeline(MODEL_PATH, "CPU")

print(f"✓ 模型加载完成! 耗时: {time.time() - start:.1f} 秒")

# 交互式聊天
print("\n" + "=" * 60)
print("聊天服务已启动 (输入 'quit' 退出)")
print("=" * 60)

system_prompt = "你是一个有帮助的AI助手。"

while True:
    user_input = input("\n你: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("服务已停止")
        break
    
    if not user_input:
        continue
    
    # Qwen2.5 对话格式
    prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
    
    print("AI: ", end="", flush=True)
    
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = 512
    config.temperature = 0.7
    config.top_p = 0.9
    
    def streamer(token):
        if "<|im_end|>" not in token:
            print(token, end="", flush=True)
        return False
    
    pipe.generate(prompt, config, streamer)
    print()
