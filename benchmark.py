"""
OpenVINO LLM 性能测试
统计 token 输出速度
"""

import openvino_genai as ov_genai
import time

MODEL_PATH = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov"

print("=" * 60)
print("OpenVINO LLM 性能测试")
print("=" * 60)

# 加载模型
print("\n加载模型...")
load_start = time.time()
pipe = ov_genai.LLMPipeline(MODEL_PATH, "CPU")
load_time = time.time() - load_start
print(f"✓ 模型加载: {load_time:.2f} 秒")

# 测试用例
test_prompts = [
    ("短文本", "你好"),
    ("中文本", "写一首关于春天的诗"),
    ("长文本", "请详细介绍一下Python编程语言的特点和应用领域"),
]

print("\n" + "=" * 60)
print("开始测试...")
print("=" * 60)

for name, prompt in test_prompts:
    print(f"\n[{name}] Prompt: {prompt}")
    print("-" * 40)
    
    full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    
    token_times = []
    first_token_time = None
    output_text = []
    
    def streamer(token):
        global first_token_time
        now = time.time()
        if first_token_time is None:
            first_token_time = now
        token_times.append(now)
        if "<|im_end|>" not in token:
            output_text.append(token)
            print(token, end="", flush=True)
        return False
    
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = 150
    
    start_time = time.time()
    first_token_time = None
    
    pipe.generate(full_prompt, config, streamer)
    
    end_time = time.time()
    
    # 统计
    total_tokens = len(token_times)
    total_time = end_time - start_time
    ttft = first_token_time - start_time if first_token_time else 0
    
    # 计算生成速度 (排除首token延迟)
    if total_tokens > 1:
        gen_time = token_times[-1] - token_times[0]
        gen_speed = (total_tokens - 1) / gen_time if gen_time > 0 else 0
    else:
        gen_speed = 0
    
    avg_speed = total_tokens / total_time if total_time > 0 else 0
    
    print(f"\n\n--- 统计 ---")
    print(f"  总 Token 数: {total_tokens}")
    print(f"  总耗时: {total_time:.2f} 秒")
    print(f"  首 Token 延迟 (TTFT): {ttft:.2f} 秒")
    print(f"  平均速度: {avg_speed:.1f} tokens/秒")
    print(f"  生成速度 (去除TTFT): {gen_speed:.1f} tokens/秒")

print("\n" + "=" * 60)
print("测试完成!")
print("=" * 60)
