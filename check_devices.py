"""
检查 OpenVINO 可用设备
"""
from openvino import Core

core = Core()

print("=" * 60)
print("OpenVINO 可用设备检查")
print("=" * 60)

devices = core.available_devices
print(f"\n检测到 {len(devices)} 个设备:\n")

for device in devices:
    name = core.get_property(device, "FULL_DEVICE_NAME")
    print(f"  [{device}] {name}")

print("\n" + "=" * 60)

# 检查特定设备
print("\n设备详情:")
print("-" * 40)

if "CPU" in devices:
    print("✓ CPU: 可用")
else:
    print("✗ CPU: 不可用")

if "GPU" in devices:
    gpu_name = core.get_property("GPU", "FULL_DEVICE_NAME")
    print(f"✓ GPU (核显): 可用 - {gpu_name}")
else:
    print("✗ GPU (核显): 不可用")

if "NPU" in devices:
    npu_name = core.get_property("NPU", "FULL_DEVICE_NAME")
    print(f"✓ NPU: 可用 - {npu_name}")
else:
    print("✗ NPU: 不可用")

print("\n" + "=" * 60)
print("当前推理使用的设备: CPU")
print("要使用其他设备，修改 LLMPipeline 参数:")
print('  pipe = ov_genai.LLMPipeline(model_path, "GPU")  # 使用核显')
print('  pipe = ov_genai.LLMPipeline(model_path, "NPU")  # 使用 NPU')
print("=" * 60)
