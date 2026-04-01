"""
OpenVINO Intel CPU 推理示例
演示如何使用 OpenVINO 在 Intel CPU 上进行模型推理
版本: OpenVINO 2025.4.1
"""

from openvino import Core
import numpy as np


def check_environment():
    """检查 OpenVINO 环境和可用设备"""
    core = Core()
    
    print("=" * 50)
    print("OpenVINO 环境信息")
    print("=" * 50)
    print(f"可用设备: {core.available_devices}")
    
    # 获取 CPU 详细信息
    cpu_info = core.get_property("CPU", "FULL_DEVICE_NAME")
    print(f"CPU 设备: {cpu_info}")
    
    # 获取版本信息
    versions = core.get_versions("CPU")
    print(f"OpenVINO 版本: {versions['CPU'].build_number}")
    
    return core


def create_simple_model():
    """
    使用 OpenVINO Model API 创建简单模型
    使用 openvino.runtime.opset 来构建计算图
    """
    from openvino.runtime import opset14 as ops
    from openvino import Model, Type, PartialShape
    
    # 定义输入参数
    input_a = ops.parameter(PartialShape([1, 3, 224, 224]), Type.f32, name="input_a")
    input_b = ops.parameter(PartialShape([1, 3, 224, 224]), Type.f32, name="input_b")
    
    # 创建加法操作
    add_result = ops.add(input_a, input_b, name="add_result")
    
    # 创建模型
    model = Model(add_result, [input_a, input_b], "simple_add_model")
    
    return model


def run_inference_demo(core):
    """运行推理演示"""
    print("\n" + "=" * 50)
    print("创建并编译模型")
    print("=" * 50)
    
    # 创建模型
    model = create_simple_model()
    
    print(f"模型名称: {model.get_friendly_name()}")
    print(f"输入数量: {len(model.inputs)}")
    print(f"输出数量: {len(model.outputs)}")
    
    for i, inp in enumerate(model.inputs):
        print(f"  输入 {i}: name={inp.get_any_name()}, shape={inp.get_partial_shape()}")
    
    for i, out in enumerate(model.outputs):
        print(f"  输出 {i}: shape={out.get_partial_shape()}")
    
    # 编译模型到 CPU
    print("\n编译模型到 Intel CPU...")
    compiled_model = core.compile_model(model, "CPU")
    print("模型编译成功!")
    
    # 准备输入数据
    print("\n" + "=" * 50)
    print("执行推理")
    print("=" * 50)
    
    input_data_a = np.random.rand(1, 3, 224, 224).astype(np.float32)
    input_data_b = np.random.rand(1, 3, 224, 224).astype(np.float32)
    
    # 执行推理 - 方法1: 使用字典
    results = compiled_model({"input_a": input_data_a, "input_b": input_data_b})
    output = results[0]
    
    # 验证结果
    expected = input_data_a + input_data_b
    is_correct = np.allclose(output, expected)
    
    print(f"输入 A 形状: {input_data_a.shape}")
    print(f"输入 B 形状: {input_data_b.shape}")
    print(f"输出形状: {output.shape}")
    print(f"计算结果验证: {'通过 ✓' if is_correct else '失败 ✗'}")
    
    return is_correct


def benchmark_inference(core, iterations=100):
    """性能基准测试"""
    import time
    
    print("\n" + "=" * 50)
    print(f"性能基准测试 ({iterations} 次推理)")
    print("=" * 50)
    
    model = create_simple_model()
    
    # 使用优化配置编译模型
    config = {
        "INFERENCE_NUM_THREADS": "0",  # 自动设置线程数
    }
    compiled_model = core.compile_model(model, "CPU", config)
    
    # 准备输入数据
    input_data_a = np.random.rand(1, 3, 224, 224).astype(np.float32)
    input_data_b = np.random.rand(1, 3, 224, 224).astype(np.float32)
    
    # 预热
    for _ in range(10):
        compiled_model({"input_a": input_data_a, "input_b": input_data_b})
    
    # 计时测试
    start_time = time.perf_counter()
    for _ in range(iterations):
        compiled_model({"input_a": input_data_a, "input_b": input_data_b})
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    avg_time = total_time / iterations * 1000  # 转换为毫秒
    
    print(f"总耗时: {total_time:.3f} 秒")
    print(f"平均推理时间: {avg_time:.3f} 毫秒")
    print(f"推理吞吐量: {iterations / total_time:.1f} FPS")


def load_onnx_example():
    """
    加载 ONNX 模型进行推理的示例
    如果你有 ONNX 模型文件，可以使用以下代码
    """
    print("\n" + "=" * 50)
    print("ONNX 模型加载示例")
    print("=" * 50)
    
    example_code = '''
    from openvino import Core
    import numpy as np
    
    core = Core()
    
    # 1. 加载 ONNX 模型
    model = core.read_model("your_model.onnx")
    
    # 2. 编译模型到 CPU
    compiled_model = core.compile_model(model, "CPU")
    
    # 3. 获取输入输出信息
    input_layer = compiled_model.input(0)
    output_layer = compiled_model.output(0)
    
    # 4. 准备输入数据 (根据模型需求调整shape)
    input_data = np.random.rand(1, 3, 224, 224).astype(np.float32)
    
    # 5. 执行推理
    results = compiled_model([input_data])
    output = results[output_layer]
    
    print(f"输出形状: {output.shape}")
    '''
    print(example_code)
    print("\n请将 'your_model.onnx' 替换为你的模型路径")


def main():
    """主函数"""
    # 检查环境
    core = check_environment()
    
    # 运行推理演示
    success = run_inference_demo(core)
    
    if success:
        # 运行基准测试
        benchmark_inference(core, iterations=100)
    
    # 显示 ONNX 加载示例
    load_onnx_example()
    
    print("\n" + "=" * 50)
    print("OpenVINO 部署完成!")
    print("=" * 50)
    
    return success


if __name__ == "__main__":
    main()
