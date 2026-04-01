"""
下载 Qwen2.5-7B-Instruct 的 tokenizer
使用 HuggingFace 镜像站
"""

import os

# 设置 HuggingFace 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer

# 设置目录
tokenizer_dir = "d:/dev/OpenVINO/models/tokenizer"

# 下载并保存 tokenizer
print("正在从 HF 镜像站下载 Qwen2.5-7B-Instruct tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

# 保存
os.makedirs(tokenizer_dir, exist_ok=True)
tokenizer.save_pretrained(tokenizer_dir)

print(f"Tokenizer 已保存到: {tokenizer_dir}")
print(f"文件列表: {os.listdir(tokenizer_dir)}")
