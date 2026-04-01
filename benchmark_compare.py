"""
OpenVINO 多设备性能对比测试
CPU vs GPU
"""

import openvino_genai as ov_genai
import time

MODEL_PATH = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov"

def benchmark_device(device_name):
    print(f"\n{'='*50}")
    print(f"测试设备: {device_name}")
    print('='*50)
    
    # 加载
    print("加载模型...")
    load_start = time.time()
    pipe = ov_genai.LLMPipeline(MODEL_PATH, device_name)
    load_time = time.time() - load_start
    print(f"✓ 加载耗时: {load_time:.2f} 秒")
    
    # 预热
    print("预热...")
    pipe.generate("Hi", max_new_tokens=5)
    
    # 测试
    prompt = "<|im_start|>user\n写一首关于春天的诗<|im_end|>\n<|im_start|>assistant\n"
    
    token_count = 0
    first_token_time = None
    
    def streamer(token):
        nonlocal token_count, first_token_time
        if first_token_time is None:
            first_token_time = time.time()
        token_count += 1
        print(token, end="", flush=True)
        return False
    
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = 100
    
    print("\n生成中:")
    start = time.time()
    first_token_time = None
    
    pipe.generate(prompt, config, streamer)
    
    total_time = time.time() - start
    ttft = first_token_time - start if first_token_time else 0
    gen_time = total_time - ttft
    speed = (token_count - 1) / gen_time if gen_time > 0 and token_count > 1 else 0
    
    print(f"\n\n--- {device_name} 统计 ---")
    print(f"  Token 数: {token_count}")
    print(f"  首Token延迟: {ttft:.2f} 秒")
    print(f"  生成速度: {speed:.1f} tokens/秒")
    print(f"  总耗时: {total_time:.2f} 秒")
    
    return {
        "device": device_name,
        "load_time": load_time,
        "ttft": ttft,
        "speed": speed,
        "tokens": token_count
    }

print("="*60)
print("OpenVINO CPU vs GPU 性能对比")
print("="*60)
print(f"模型: Qwen2.5-7B-Instruct-int4-ov")

results = []

# 测试 CPU
results.append(benchmark_device("CPU"))

# 测试 GPU
results.append(benchmark_device("GPU"))

# 对比总结
print("\n" + "="*60)
print("性能对比总结")
print("="*60)
print(f"\n{'设备':<8} {'加载时间':<12} {'首Token':<12} {'生成速度':<15}")
print("-"*50)
for r in results:
    print(f"{r['device']:<8} {r['load_time']:.1f}秒{'':<6} {r['ttft']:.2f}秒{'':<6} {r['speed']:.1f} tokens/秒")

# 计算加速比
if len(results) == 2:
    cpu, gpu = results[0], results[1]
    if cpu['speed'] > 0:
        speedup = gpu['speed'] / cpu['speed']
        print(f"\n🚀 GPU 比 CPU 快 {speedup:.1f}x")
