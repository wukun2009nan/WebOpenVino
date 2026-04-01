"""
使用 OpenVINO GenAI 加载 GGUF 模型进行推理
模型: Qwen2.5-7B-Instruct (Q4_K_M 量化)
设备: Intel CPU
"""

import openvino_genai as ov_genai
import os

# 模型路径配置
MODELS_DIR = "d:/dev/OpenVINO/models"
GGUF_MODEL = os.path.join(MODELS_DIR, "Qwen2.5-7B-Instruct-Q4_K_M.gguf")
TOKENIZER_DIR = os.path.join(MODELS_DIR, "tokenizer")

def check_files():
    """检查必要文件是否存在"""
    print("=" * 60)
    print("检查模型文件")
    print("=" * 60)
    
    # 检查 GGUF 模型
    if os.path.exists(GGUF_MODEL):
        size_gb = os.path.getsize(GGUF_MODEL) / (1024**3)
        print(f"✓ GGUF 模型: {GGUF_MODEL}")
        print(f"  大小: {size_gb:.2f} GB")
    else:
        print(f"✗ GGUF 模型未找到: {GGUF_MODEL}")
        return False
    
    # 检查 tokenizer
    if os.path.exists(TOKENIZER_DIR):
        files = os.listdir(TOKENIZER_DIR)
        print(f"✓ Tokenizer 目录: {TOKENIZER_DIR}")
        print(f"  文件: {', '.join(files)}")
    else:
        print(f"✗ Tokenizer 未找到: {TOKENIZER_DIR}")
        return False
    
    return True


def load_model_and_infer():
    """加载 GGUF 模型并执行推理"""
    print("\n" + "=" * 60)
    print("加载 GGUF 模型 (OpenVINO GenAI)")
    print("=" * 60)
    
    # 方法1: 使用 LLMPipeline 直接加载 GGUF (OpenVINO 2025.2.0+)
    # 注意: 需要同时提供 tokenizer 目录
    print("\n正在加载模型到 Intel CPU...")
    print("这可能需要几分钟时间，请耐心等待...")
    
    try:
        # 尝试直接使用 GGUF 路径创建 pipeline
        # OpenVINO GenAI 2025.2+ 支持直接读取 GGUF
        pipe = ov_genai.LLMPipeline(
            GGUF_MODEL,
            "CPU",
            tokenizer=TOKENIZER_DIR
        )
        print("✓ 模型加载成功!")
        return pipe
    except Exception as e:
        print(f"直接加载 GGUF 失败: {e}")
        print("\n尝试使用备用方法...")
        
        # 备用方法: 某些版本可能需要不同的 API
        try:
            pipe = ov_genai.LLMPipeline(GGUF_MODEL, "CPU")
            print("✓ 模型加载成功 (不含外部 tokenizer)!")
            return pipe
        except Exception as e2:
            print(f"备用方法也失败: {e2}")
            return None


def run_inference(pipe, prompt: str):
    """运行推理"""
    print("\n" + "=" * 60)
    print("执行推理")
    print("=" * 60)
    
    print(f"输入: {prompt}")
    print("-" * 60)
    print("模型输出:")
    
    # 使用流式输出
    def streamer(token):
        print(token, end="", flush=True)
        return False
    
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = 256
    config.temperature = 0.7
    config.top_p = 0.9
    
    pipe.generate(prompt, config, streamer)
    print("\n")


def chat_demo(pipe):
    """聊天演示"""
    print("\n" + "=" * 60)
    print("聊天演示 (输入 'quit' 退出)")
    print("=" * 60)
    
    # 构造 Qwen2.5 的对话格式
    system_prompt = "你是一个有帮助的AI助手。"
    
    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("再见!")
            break
        
        if not user_input:
            continue
        
        # Qwen2.5 对话格式
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        
        print("\nAI: ", end="", flush=True)
        
        config = ov_genai.GenerationConfig()
        config.max_new_tokens = 512
        config.temperature = 0.7
        config.top_p = 0.9
        config.stop_strings = ["<|im_end|>"]
        
        def streamer(token):
            # 过滤掉结束标记
            if "<|im_end|>" not in token:
                print(token, end="", flush=True)
            return False
        
        pipe.generate(prompt, config, streamer)


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print(" OpenVINO GGUF 模型推理示例")
    print(" 模型: Qwen2.5-7B-Instruct (Q4_K_M)")
    print("=" * 60)
    
    # 检查文件
    if not check_files():
        print("\n错误: 必要文件缺失，请确保模型和tokenizer已准备好")
        return
    
    # 加载模型
    pipe = load_model_and_infer()
    if pipe is None:
        print("\n错误: 模型加载失败")
        return
    
    # 简单测试
    test_prompt = "<|im_start|>system\n你是一个有帮助的AI助手。<|im_end|>\n<|im_start|>user\n你好，请简单介绍一下你自己。<|im_end|>\n<|im_start|>assistant\n"
    run_inference(pipe, test_prompt)
    
    # 交互式聊天
    print("\n是否进入交互式聊天? (y/n): ", end="")
    if input().strip().lower() == 'y':
        chat_demo(pipe)
    
    print("\n" + "=" * 60)
    print("演示结束")
    print("=" * 60)


if __name__ == "__main__":
    main()
