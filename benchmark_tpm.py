"""
OpenVINO TPM (Tokens Per Minute) 测试
AUTO:GPU,NPU 模式
"""

import openvino_genai as ov_genai
import time

MODEL_PATH = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov"
DEVICE = "AUTO:GPU,NPU"

print("=" * 60)
print("OpenVINO TPM 测试")
print(f"设备: {DEVICE}")
print("=" * 60)

print("\n加载模型...")
s = time.time()
pipe = ov_genai.LLMPipeline(MODEL_PATH, DEVICE)
print(f"✓ 加载完成: {time.time()-s:.1f} 秒")

# 预热
print("预热...")
pipe.generate("Hi", max_new_tokens=5)

# 多轮测试
prompts = [
    "你好，请介绍一下你自己",
    "写一首关于春天的诗",
    "请详细介绍Python编程语言的特点和应用领域",
    "解释一下什么是机器学习",
    "用Python写一个快速排序算法",
]

total_tokens = 0
total_gen_time = 0
results = []

print("\n" + "=" * 60)
print("开始测试 (5轮)...")
print("=" * 60)

for i, prompt in enumerate(prompts):
    full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    
    state = {"count": 0, "first": None}
    
    def streamer(token, st=state):
        if st["first"] is None:
            st["first"] = time.time()
        st["count"] += 1
        return False
    
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = 200
    
    start = time.time()
    pipe.generate(full_prompt, config, streamer)
    end = time.time()
    
    token_count = state["count"]
    first_token_time = state["first"]
    total_time = end - start
    ttft = first_token_time - start if first_token_time else 0
    gen_time = end - first_token_time if first_token_time else total_time
    speed = (token_count - 1) / gen_time if gen_time > 0 and token_count > 1 else 0
    
    total_tokens += token_count
    total_gen_time += total_time
    results.append({"tokens": token_count, "time": total_time, "ttft": ttft, "speed": speed})
    
    print(f"  [{i+1}/5] {token_count} tokens, TTFT {ttft:.2f}s, {speed:.1f} t/s")

# 汇总
avg_speed = sum(r["speed"] for r in results) / len(results)
tpm = avg_speed * 60

print("\n" + "=" * 60)
print("TPM 测试结果")
print("=" * 60)
print(f"\n  总 Token 数: {total_tokens}")
print(f"  总耗时:      {total_gen_time:.1f} 秒")
print(f"  平均 TTFT:   {sum(r['ttft'] for r in results)/len(results):.2f} 秒")
print(f"  平均速度:    {avg_speed:.1f} tokens/秒")
print(f"\n  ╔══════════════════════════╗")
print(f"  ║  TPM = {tpm:.0f} tokens/min  ║")
print(f"  ╚══════════════════════════╝")
print(f"\n  (基于生成速度计算，不含首Token延迟)")

# 含 TTFT 的实际吞吐
actual_tpm = total_tokens / total_gen_time * 60
print(f"  实际吞吐 TPM (含TTFT): {actual_tpm:.0f} tokens/min")
print("=" * 60)
