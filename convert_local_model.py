"""
本地模型转 OpenVINO 实用脚本

支持的转换路径:
1. PyTorch/safetensors → OpenVINO IR (推荐)
2. ONNX → OpenVINO IR
3. GGUF → 直接使用 (不转换)
"""

import os
import sys

def check_model_format(model_dir):
    """检测模型格式"""
    if not os.path.exists(model_dir):
        return None
    
    files = os.listdir(model_dir)
    
    # 检查 PyTorch 格式
    if any(f.endswith('.safetensors') or f.endswith('.bin') for f in files):
        if 'config.json' in files:
            return 'pytorch'
    
    # 检查 ONNX 格式
    if any(f.endswith('.onnx') for f in files):
        return 'onnx'
    
    return None

def convert_pytorch_to_openvino(model_path, output_dir, weight_format='int4'):
    """
    PyTorch → OpenVINO 转换
    
    Args:
        model_path: 本地 PyTorch 模型路径
        output_dir: 输出目录
        weight_format: 权重格式 (fp16, int8, int4)
    """
    print(f"\n正在转换 PyTorch 模型...")
    print(f"输入: {model_path}")
    print(f"输出: {output_dir}")
    print(f"量化: {weight_format}")
    
    try:
        from optimum.intel.openvino import OVModelForCausalLM
        from transformers import AutoTokenizer
        
        print("\n步骤 1/3: 加载 PyTorch 模型...")
        model = OVModelForCausalLM.from_pretrained(
            model_path,
            export=True,
            compile=False,
            load_in_8bit=(weight_format == 'int8')
        )
        
        print("步骤 2/3: 转换为 OpenVINO IR 格式...")
        os.makedirs(output_dir, exist_ok=True)
        model.save_pretrained(output_dir)
        
        print("步骤 3/3: 保存 tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.save_pretrained(output_dir)
        
        print(f"\n✓ 转换成功!")
        print(f"  输出目录: {output_dir}")
        
        # 列出生成的文件
        ov_files = os.listdir(output_dir)
        print(f"  生成文件: {len(ov_files)} 个")
        for f in ov_files[:5]:  # 显示前5个
            print(f"    - {f}")
        if len(ov_files) > 5:
            print(f"    ... 等 {len(ov_files)} 个文件")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 转换失败: {e}")
        return False

def test_openvino_model(model_dir):
    """测试转换后的 OpenVINO 模型"""
    print(f"\n测试 OpenVINO 模型...")
    
    try:
        from optimum.intel.openvino import OVModelForCausalLM
        from transformers import AutoTokenizer
        
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = OVModelForCausalLM.from_pretrained(model_dir, compile=True)
        
        inputs = tokenizer("你好", return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=20)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"✓ 推理测试成功!")
        print(f"  输入: 你好")
        print(f"  输出: {result}")
        
        return True
    except Exception as e:
        print(f"✗ 测试失败: {e}")
        return False

def main():
    print("=" * 60)
    print("本地模型 → OpenVINO 转换工具")
    print("=" * 60)
    
    # 检查常见路径
    possible_paths = [
        "d:/models/Qwen2.5-7B-Instruct",
        "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct",
        "models/Qwen2.5-7B-Instruct-pytorch",
    ]
    
    found_model = None
    for path in possible_paths:
        model_type = check_model_format(path)
        if model_type:
            found_model = (path, model_type)
            break
    
    if found_model:
        model_path, model_type = found_model
        print(f"\n✓ 发现本地模型:")
        print(f"  路径: {model_path}")
        print(f"  格式: {model_type.upper()}")
        
        if model_type == 'pytorch':
            output_dir = "d:/dev/OpenVINO/models/qwen2.5-7b-ov"
            
            print(f"\n准备转换为 OpenVINO IR 格式")
            print(f"输出目录: {output_dir}")
            
            choice = input("\n是否开始转换? (y/n): ").strip().lower()
            if choice == 'y':
                success = convert_pytorch_to_openvino(model_path, output_dir)
                
                if success:
                    test_choice = input("\n是否测试转换后的模型? (y/n): ").strip().lower()
                    if test_choice == 'y':
                        test_openvino_model(output_dir)
    else:
        print("\n❌ 未找到本地 PyTorch 模型")
        print("\n如果你有 PyTorch 格式的 Qwen2.5-7B-Instruct 模型:")
        print("1. 将模型文件夹放在以下位置之一:")
        print("   - d:/models/Qwen2.5-7B-Instruct")
        print("   - d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct")
        print("\n2. 确保文件夹包含:")
        print("   - config.json")
        print("   - model.safetensors 或 pytorch_model.bin")
        print("   - tokenizer 相关文件")
        
        print("\n" + "=" * 60)
        print("当前可用方案")
        print("=" * 60)
        
        gguf_file = "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        if os.path.exists(gguf_file):
            print(f"\n✓ 已有 GGUF 模型: {os.path.basename(gguf_file)}")
            print("  可以直接使用 OpenVINO GenAI 加载")
            print("  运行: python gguf_server.py")
        else:
            print("\n建议:")
            print("1. 下载 PyTorch 格式的原始模型")
            print("2. 或继续使用现有的 GGUF 模型")

if __name__ == "__main__":
    main()
