"""
从 Hugging Face 下载 OpenVINO 官方优化的 LLM 模型
使用国内镜像加速
"""

import os

# 设置 HF 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download
import time

# OpenVINO 官方模型库 - 适合 Intel CPU 的 INT4 量化模型
AVAILABLE_MODELS = {
    "1": {
        "name": "Qwen2.5-7B-Instruct-int4-ov",
        "repo": "OpenVINO/Qwen2.5-7B-Instruct-int4-ov",
        "size": "~4.5 GB",
        "description": "Qwen2.5 7B 指令模型 (INT4 量化)",
        "best_for": "通用对话、中英文、代码生成"
    },
    "2": {
        "name": "Qwen2.5-3B-Instruct-int4-ov",
        "repo": "OpenVINO/Qwen2.5-3B-Instruct-int4-ov",
        "size": "~2 GB",
        "description": "Qwen2.5 3B 指令模型 (INT4 量化)",
        "best_for": "快速推理、资源受限环境"
    },
    "3": {
        "name": "Qwen2.5-1.5B-Instruct-int4-ov",
        "repo": "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov",
        "size": "~1 GB",
        "description": "Qwen2.5 1.5B 指令模型 (INT4 量化)",
        "best_for": "极速推理、边缘设备"
    },
    "4": {
        "name": "phi-2-int4-ov",
        "repo": "OpenVINO/phi-2-int4-ov",
        "size": "~1.7 GB",
        "description": "Microsoft Phi-2 (INT4 量化)",
        "best_for": "小模型、高性能"
    },
    "5": {
        "name": "Llama-2-7b-chat-hf-int4-ov",
        "repo": "OpenVINO/Llama-2-7b-chat-hf-int4-ov",
        "size": "~4 GB",
        "description": "Llama 2 7B 聊天模型 (INT4 量化)",
        "best_for": "英文对话"
    }
}

def show_models():
    """显示可用模型列表"""
    print("=" * 70)
    print("OpenVINO 官方优化模型库 (适合 Intel CPU)")
    print("=" * 70)
    
    for key, model in AVAILABLE_MODELS.items():
        print(f"\n[{key}] {model['name']}")
        print(f"    大小: {model['size']}")
        print(f"    说明: {model['description']}")
        print(f"    适用: {model['best_for']}")
    
    print("\n" + "=" * 70)

def download_model(model_key, output_dir):
    """下载模型"""
    if model_key not in AVAILABLE_MODELS:
        print(f"错误: 无效的模型编号 {model_key}")
        return False
    
    model_info = AVAILABLE_MODELS[model_key]
    repo_id = model_info["repo"]
    model_name = model_info["name"]
    
    output_path = os.path.join(output_dir, model_name)
    
    print(f"\n正在下载: {model_name}")
    print(f"来源: {repo_id}")
    print(f"大小: {model_info['size']}")
    print(f"目标: {output_path}")
    print("\n使用 HF 镜像站加速下载...")
    
    try:
        start_time = time.time()
        
        snapshot_download(
            repo_id=repo_id,
            local_dir=output_path,
            local_dir_use_symlinks=False,
            resume_download=True
        )
        
        elapsed = time.time() - start_time
        print(f"\n✓ 下载完成! 耗时: {elapsed:.1f} 秒")
        print(f"  模型路径: {output_path}")
        
        # 检查文件
        files = os.listdir(output_path)
        print(f"  包含文件: {len(files)} 个")
        
        # 检查关键文件
        has_xml = any(f.endswith('.xml') for f in files)
        has_bin = any(f.endswith('.bin') for f in files)
        has_tokenizer = 'tokenizer.json' in files or 'tokenizer_config.json' in files
        
        if has_xml and has_bin and has_tokenizer:
            print("  ✓ 模型完整，可以使用")
            return output_path
        else:
            print("  ⚠ 模型可能不完整，请检查")
            return None
            
    except Exception as e:
        print(f"\n✗ 下载失败: {e}")
        return None

def test_model(model_path):
    """测试模载的模型"""
    print(f"\n测试模型: {model_path}")
    
    try:
        from optimum.intel.openvino import OVModelForCausalLM
        from transformers import AutoTokenizer
        
        print("加载模型...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = OVModelForCausalLM.from_pretrained(model_path)
        
        print("执行推理...")
        inputs = tokenizer("你好，请介绍一下你自己", return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=50)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\n✓ 测试成功!")
        print(f"输出: {result}")
        
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False

def main():
    # 显示模型列表
    show_models()
    
    # 推荐模型
    print("\n💡 推荐:")
    print("  - 如果是你的 Intel CPU (Core Ultra 7 258V): 选 1 或 2")
    print("  - Qwen2.5-7B: 性能和效果的最佳平衡")
    print("  - Qwen2.5-3B: 更快的推理速度")
    
    # 用户选择
    choice = input("\n请选择模型编号 (1-5): ").strip()
    
    if choice not in AVAILABLE_MODELS:
        print("无效选择")
        return
    
    # 设置输出目录
    output_dir = "d:/dev/OpenVINO/models"
    os.makedirs(output_dir, exist_ok=True)
    
    # 下载模型
    model_path = download_model(choice, output_dir)
    
    if model_path:
        # 询问是否测试
        test_choice = input("\n是否测试模型? (y/n): ").strip().lower()
        if test_choice == 'y':
            test_model(model_path)
        
        print("\n" + "=" * 70)
        print("使用方法")
        print("=" * 70)
        print("\n使用 optimum-intel:")
        print(f"""
from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer

model = OVModelForCausalLM.from_pretrained("{model_path}")
tokenizer = AutoTokenizer.from_pretrained("{model_path}")

inputs = tokenizer("你好", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0]))
""")
        
        print("\n使用 OpenVINO GenAI:")
        print(f"""
import openvino_genai as ov_genai

pipe = ov_genai.LLMPipeline("{model_path}", "CPU")
print(pipe.generate("你好", max_new_tokens=100))
""")

if __name__ == "__main__":
    main()
