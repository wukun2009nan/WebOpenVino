# OpenVINO GGUF 模型使用说明

## 当前状态

已成功配置 OpenVINO 环境并下载必要文件：

- ✅ OpenVINO 2025.4.1 已安装
- ✅ openvino-genai 2025.4.1.0 已安装  
- ✅ GGUF 模型：Qwen2.5-7B-Instruct-Q4_K_M.gguf (4.36 GB)
- ✅ Tokenizer 已下载到 models/tokenizer

## GGUF 加载速度问题

### 问题说明
直接加载 GGUF 模型需要 **10-20+ 分钟**，原因：
1. 读取 4.36 GB 文件
2. Q4_K_M 量化格式反量化
3. 动态构建 OpenVINO 计算图
4. JIT 编译到 CPU

### 解决方案选项

#### 方案 1：耐心等待首次加载（当前方案）
运行脚本：
```powershell
d:\dev\OpenVINO\openvino_env\Scripts\python.exe d:\dev\OpenVINO\test_gguf_cached.py
```
- 首次加载：10-20 分钟
- 之后每次：仍需要相同时间（OpenVINO GenAI 不会自动缓存 GGUF）

#### 方案 2：转换为 OpenVINO IR 格式（推荐）
预先转换模型，后续加载只需几秒钟：

```powershell
# 激活环境
d:\dev\OpenVINO\openvino_env\Scripts\activate

# 方式 A：从 Hugging Face 下载并转换（需要约 15 GB 空间）
optimum-cli export openvino --model Qwen/Qwen2.5-7B-Instruct --task text-generation-with-past --weight-format int4 models/qwen2.5-7b-ov

# 方式 B：使用本地模型转换工具（需要开发）
python convert_gguf_to_ov.py
```

#### 方案 3：下载预转换的 OpenVINO 模型
从 Hugging Face 下载社区已转换好的版本：
- 搜索 "Qwen2.5-7B OpenVINO" 或 "Qwen2.5-7B-Instruct int4"
- 直接下载 .xml/.bin 格式
- 加载时间：3-10 秒

## 推理脚本

### 基础推理（test_gguf_cached.py）
```python
import openvino_genai as ov_genai

tokenizer = ov_genai.Tokenizer("models/tokenizer")
pipe = ov_genai.LLMPipeline("models/Qwen2.5-7B-Instruct-Q4_K_M.gguf", tokenizer, "CPU")

result = pipe.generate("你好", max_new_tokens=30)
print(result)
```

### 完整推理示例（gguf_inference.py）
包含聊天格式、流式输出等功能

## 性能对比

| 格式 | 首次加载 | 后续加载 | 推理速度 | 磁盘占用 |
|------|---------|---------|---------|---------|
| GGUF | 10-20分钟 | 10-20分钟 | 快 | 4.36 GB |
| OpenVINO IR (FP16) | 5-10秒 | 3-5秒 | 最快 | ~14 GB |
| OpenVINO IR (INT4) | 3-5秒 | 2-3秒 | 快 | ~4 GB |

## 建议

对于生产环境或频繁使用，**强烈建议转换为 OpenVINO IR 格式**。

需要帮助转换吗？我可以：
1. 帮你从 HF 下载原始模型并转换
2. 搜索已转换的 OpenVINO 版本
3. 优化现有 GGUF 加载流程
