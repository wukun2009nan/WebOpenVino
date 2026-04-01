"""
OpenVINO 多设备推理服务
支持 GPU + NPU 异构推理 (HETERO / AUTO 模式)
"""

import openvino_genai as ov_genai
from openvino import Core
import time

MODEL_PATH = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov"

def check_devices():
    """检查可用设备"""
    core = Core()
    devices = core.available_devices
    
    print("=" * 60)
    print("OpenVINO 设备检测")
    print("=" * 60)
    
    device_info = {}
    for d in devices:
        name = core.get_property(d, "FULL_DEVICE_NAME")
        device_info[d] = name
        status = "✓" if d in ["CPU", "GPU", "NPU"] else "○"
        print(f"  {status} [{d}] {name}")
    
    return devices, device_info

def main():
    # 检测设备
    devices, device_info = check_devices()
    
    has_gpu = "GPU" in devices
    has_npu = "NPU" in devices
    
    print("\n" + "=" * 60)
    
    if has_gpu and has_npu:
        print("✓ GPU 和 NPU 都可用！")
        print("\n可用的推理模式:")
        print("  1. GPU     - 仅使用核显 (推荐)")
        print("  2. NPU     - 仅使用 NPU")
        print("  3. AUTO    - 自动选择最佳设备")
        print("  4. HETERO  - GPU + NPU 异构推理")
        
        # 使用 AUTO 模式自动选择
        device = "AUTO:GPU,NPU"
        print(f"\n当前选择: AUTO (GPU + NPU)")
        
    elif has_gpu:
        device = "GPU"
        print("✓ 使用 GPU 推理")
        if not has_npu:
            print("⚠ NPU 未检测到，请检查驱动是否安装")
            
    elif has_npu:
        device = "NPU"
        print("✓ 使用 NPU 推理")
        
    else:
        device = "CPU"
        print("⚠ 仅 CPU 可用")
    
    print("=" * 60)
    
    # 加载模型
    print(f"\n正在加载模型到 {device}...")
    start = time.time()
    
    try:
        pipe = ov_genai.LLMPipeline(MODEL_PATH, device)
        print(f"✓ 模型加载完成! 耗时: {time.time() - start:.1f} 秒")
    except Exception as e:
        print(f"✗ 加载失败: {e}")
        print("\n尝试使用 GPU...")
        pipe = ov_genai.LLMPipeline(MODEL_PATH, "GPU")
        print(f"✓ GPU 模型加载完成!")
    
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
        
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        
        print("AI: ", end="", flush=True)
        
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = 512
        config.temperature = 0.7
        config.top_p = 0.9
        
        token_count = 0
        start_time = time.time()
        
        def streamer(token):
            nonlocal token_count
            token_count += 1
            if "<|im_end|>" not in token:
                print(token, end="", flush=True)
            return False
        
        pipe.generate(prompt, config, streamer)
        
        elapsed = time.time() - start_time
        speed = token_count / elapsed if elapsed > 0 else 0
        print(f"\n  [{token_count} tokens, {speed:.1f} t/s]")

if __name__ == "__main__":
    main()
