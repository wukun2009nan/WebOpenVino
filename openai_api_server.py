"""
OpenVINO OpenAI-Compatible API Server v3.0
支持: Continuous Batching / 异步推理 / OOM 防护 / 编译缓存 / Performance Hints / 工具调用

启动方式:
  python openai_api_server.py
  python openai_api_server.py --model-path /path/to/model --device GPU --port 8001 --performance-hint LATENCY

接口地址:
  http://localhost:8000/v1/chat/completions
  http://localhost:8000/v1/models
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional

import openvino_genai as ov_genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("openvino-api")

# ========== 全局变量（由 main() 初始化） ==========
MODEL_PATH = ""
MODEL_NAME = ""
DEVICE = ""
HOST = "0.0.0.0"
PORT = 8000
MAX_CONTEXT_LENGTH = 32768
MAX_NEW_TOKENS = 4096
PERFORMANCE_HINT = "LATENCY"

# CB pipeline 和 tokenizer（异步，无需全局锁）
cb_pipe: Optional[ov_genai.ContinuousBatchingPipeline] = None
tokenizer: Optional[ov_genai.Tokenizer] = None

# 请求 ID 计数器（原子递增）
_request_counter = 0
_counter_lock = asyncio.Lock()

# ========== 数据模型 ==========

class FunctionCall(BaseModel):
    name: str
    arguments: str  # JSON string

class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: FunctionCall

class ToolFunction(BaseModel):
    name: str
    description: str = ""
    parameters: Optional[Dict[str, Any]] = None

class Tool(BaseModel):
    type: str = "function"
    function: ToolFunction

class ChatMessage(BaseModel):
    role: str
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

class ChatCompletionRequest(BaseModel):
    model: str = ""
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    max_tokens: Optional[int] = 4096
    stream: Optional[bool] = False
    stop: Optional[List[str]] = None
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    repetition_penalty: Optional[float] = 1.0
    n: Optional[int] = 1
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[str] = None  # "auto", "none"

class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"

class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Usage

class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None

class ChatCompletionStreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[str] = None

class ChatCompletionStreamResponse(BaseModel):
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChatCompletionStreamChoice]

# ========== 工具调用 Prompt 模板 ==========

TOOL_SYSTEM_PROMPT = """

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_definitions}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": "function_name", "arguments": {{"arg1": "value1", "arg2": "value2"}}}}
</tool_call>"""

# ========== 工具函数 ==========

def build_prompt(messages: List[ChatMessage], tools: Optional[List[Tool]] = None) -> str:
    """将 OpenAI 格式的 messages 转换为 Qwen3 ChatML prompt，支持工具调用"""
    prompt = ""
    has_system = any(m.role == "system" for m in messages)

    if tools and not has_system:
        tool_defs = "\n".join(
            json.dumps({"type": "function", "function": t.function.model_dump()}, ensure_ascii=False)
            for t in tools
        )
        system_content = "You are Qwen, a large language model. You are a helpful assistant."
        system_content += TOOL_SYSTEM_PROMPT.format(tool_definitions=tool_defs)
        prompt += f"<|im_start|>system\n{system_content}<|im_end|>\n"

    for msg in messages:
        if msg.role == "system":
            system_content = msg.content or ""
            if tools:
                tool_defs = "\n".join(
                    json.dumps({"type": "function", "function": t.function.model_dump()}, ensure_ascii=False)
                    for t in tools
                )
                system_content += TOOL_SYSTEM_PROMPT.format(tool_definitions=tool_defs)
            prompt += f"<|im_start|>system\n{system_content}<|im_end|>\n"

        elif msg.role == "user":
            prompt += f"<|im_start|>user\n{msg.content or ''}<|im_end|>\n"

        elif msg.role == "assistant":
            if msg.tool_calls:
                tc_parts = []
                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                    tc_obj = {"name": tc.function.name, "arguments": args}
                    tc_parts.append(f"<tool_call>\n{json.dumps(tc_obj, ensure_ascii=False)}\n</tool_call>")
                prompt += f"<|im_start|>assistant\n{''.join(tc_parts)}<|im_end|>\n"
            else:
                prompt += f"<|im_start|>assistant\n{msg.content or ''}<|im_end|>\n"

        elif msg.role == "tool":
            prompt += f"<|im_start|>user\n<tool_response>\n{msg.content or ''}\n</tool_response><|im_end|>\n"

    prompt += "<|im_start|>assistant\n"
    return prompt


def parse_tool_calls(text: str):
    """从模型输出中解析 <tool_call> 标签"""
    clean_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
    matches = re.findall(pattern, clean_text, re.DOTALL)

    if not matches:
        return clean_text, None

    tool_calls = []
    for match in matches:
        try:
            tc_data = json.loads(match.strip())
            tool_calls.append(ToolCall(
                id=f"call_{uuid.uuid4().hex[:8]}",
                type="function",
                function=FunctionCall(
                    name=tc_data.get("name", ""),
                    arguments=json.dumps(tc_data.get("arguments", {}), ensure_ascii=False),
                )
            ))
        except json.JSONDecodeError:
            continue

    if not tool_calls:
        return clean_text, None

    idx = clean_text.find("<tool_call>")
    before = clean_text[:idx].strip() if idx > 0 else None
    return before, tool_calls


def generate_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def derive_model_name(model_path: str) -> str:
    name = os.path.basename(model_path.rstrip("/\\"))
    name = name.lower().replace("_", "-")
    return name


async def next_request_id() -> int:
    global _request_counter
    async with _counter_lock:
        _request_counter += 1
        return _request_counter


def count_tokens(text: str) -> int:
    """使用 tokenizer 精确计算 token 数"""
    if tokenizer:
        try:
            encoded = tokenizer.encode(text)
            return len(encoded.input_ids.data)
        except Exception:
            pass
    # fallback: 粗略估算
    return max(len(text) // 3, 1)


def make_generation_config(request: ChatCompletionRequest) -> ov_genai.GenerationConfig:
    """根据请求构建 OpenVINO 生成配置"""
    config = ov_genai.GenerationConfig()
    config.max_new_tokens = min(request.max_tokens or MAX_NEW_TOKENS, MAX_NEW_TOKENS)
    config.temperature = max(request.temperature or 0.7, 0.01)
    config.top_p = request.top_p or 0.9
    config.do_sample = True
    config.apply_chat_template = False

    if request.repetition_penalty and request.repetition_penalty != 1.0:
        config.repetition_penalty = request.repetition_penalty
    if request.frequency_penalty:
        config.frequency_penalty = request.frequency_penalty
    if request.presence_penalty:
        config.presence_penalty = request.presence_penalty

    stop_strings = {"<|im_end|>", "<|endoftext|>"}
    if request.stop:
        for s in request.stop:
            stop_strings.add(s)
    config.stop_strings = stop_strings

    return config


def truncate_messages(messages: List[ChatMessage], tools: Optional[List[Tool]],
                      max_tokens: int) -> List[ChatMessage]:
    """动态截断消息历史，保留 system + 最近的消息，确保不超过上下文限制。
    
    策略: 保留第一条 system 消息 + 最后一条 user 消息 + 从后往前尽量多保留中间消息。
    """
    if not messages:
        return messages

    # 先检查完整 prompt 是否超限
    full_prompt = build_prompt(messages, tools)
    full_tokens = count_tokens(full_prompt)
    if full_tokens <= max_tokens:
        return messages

    logger.warning(f"Prompt 长度 {full_tokens} tokens 超过限制 {max_tokens}，正在截断...")

    # 分离 system 消息和其他消息
    system_msgs = [m for m in messages if m.role == "system"]
    other_msgs = [m for m in messages if m.role != "system"]

    if not other_msgs:
        return messages

    # 二分搜索：保留尾部 N 条消息使得总长不超限
    # 始终保留 system + 至少最后 2 条消息
    lo, hi = max(0, len(other_msgs) - 2), len(other_msgs)
    best = hi  # 从最后开始截取的索引

    while lo < hi:
        mid = (lo + hi) // 2
        candidate = system_msgs + other_msgs[mid:]
        prompt = build_prompt(candidate, tools)
        tokens = count_tokens(prompt)
        if tokens <= max_tokens:
            hi = mid  # 可以保留更多
        else:
            lo = mid + 1  # 需要截掉更多

    best = lo
    result = system_msgs + other_msgs[best:]
    final_prompt = build_prompt(result, tools)
    final_tokens = count_tokens(final_prompt)
    logger.info(f"截断后保留 {len(result)} 条消息，{final_tokens} tokens")
    return result


# ========== FastAPI 应用 ==========

app = FastAPI(title="OpenVINO API Server", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "openvino-local",
            "permission": [],
            "root": MODEL_NAME,
            "parent": None,
        }]
    }

@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    return {
        "id": MODEL_NAME,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "openvino-local",
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """聊天补全接口 - Continuous Batching + 异步推理 + OOM 防护"""
    try:
        # OOM 防护: 动态截断上下文
        # 预留生成空间: max_new_tokens
        gen_tokens = min(request.max_tokens or MAX_NEW_TOKENS, MAX_NEW_TOKENS)
        available_ctx = MAX_CONTEXT_LENGTH - gen_tokens
        if available_ctx < 256:
            available_ctx = 256

        messages = truncate_messages(request.messages, request.tools, available_ctx)
        prompt = build_prompt(messages, request.tools)

        prompt_tokens = count_tokens(prompt)
        if prompt_tokens + gen_tokens > MAX_CONTEXT_LENGTH:
            # 最后防线: 硬性限制生成长度
            gen_tokens = max(MAX_CONTEXT_LENGTH - prompt_tokens, 128)
            logger.warning(f"调整 max_new_tokens 为 {gen_tokens} 以适应上下文限制")

        completion_id = generate_id()
        created = int(time.time())
        config = make_generation_config(request)
        config.max_new_tokens = gen_tokens

        if request.stream:
            return StreamingResponse(
                stream_response(prompt, prompt_tokens, completion_id, created, request, config),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                }
            )
        else:
            return await non_stream_response(prompt, prompt_tokens, completion_id, created, request, config)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("推理异常")
        raise HTTPException(status_code=500, detail=str(e))


async def non_stream_response(prompt, prompt_tokens, completion_id, created, request, config):
    """非流式响应 - Continuous Batching 异步推理"""
    req_id = await next_request_id()

    try:
        # 使用 CB pipeline 的 add_request + step 模式实现异步推理
        handle = cb_pipe.add_request(req_id, prompt, config)

        # 异步等待完成
        output_texts = []
        while not handle.can_read() or cb_pipe.has_non_finished_requests():
            cb_pipe.step()
            if handle.can_read():
                # 读取增量输出
                outputs = handle.read()
                for beam_id, gen_output in outputs.items():
                    token_ids = gen_output.generated_ids
                    if token_ids:
                        text = tokenizer.decode(token_ids)
                        output_texts.append(text)
            if handle.get_status() != ov_genai.GenerationStatus.RUNNING:
                break
            await asyncio.sleep(0)  # 让出控制权

        # 读取剩余
        if handle.can_read():
            outputs = handle.read()
            for beam_id, gen_output in outputs.items():
                token_ids = gen_output.generated_ids
                if token_ids:
                    text = tokenizer.decode(token_ids)
                    output_texts.append(text)

        # 也尝试 read_all 获取最终完整结果
        try:
            final_outputs = handle.read_all()
            if final_outputs:
                output_texts = []
                for gen_output in final_outputs:
                    token_ids = gen_output.generated_ids
                    if token_ids:
                        text = tokenizer.decode(token_ids)
                        output_texts.append(text)
        except Exception:
            pass

    except RuntimeError as e:
        error_msg = str(e).lower()
        if "out of memory" in error_msg or "oom" in error_msg or "memory" in error_msg:
            logger.error(f"OOM 错误, 尝试缩减上下文重试: {e}")
            raise HTTPException(
                status_code=503,
                detail="GPU 显存不足，请缩短对话历史或降低 max_tokens"
            )
        raise

    raw_content = "".join(output_texts)
    content, tool_calls = parse_tool_calls(raw_content)
    finish_reason = "tool_calls" if tool_calls else "stop"

    completion_tokens = count_tokens(raw_content)

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model or MODEL_NAME,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=content, tool_calls=tool_calls),
                finish_reason=finish_reason,
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )
    )


async def stream_response(prompt, prompt_tokens, completion_id, created, request, config):
    """流式响应 - Continuous Batching 异步流式"""
    req_id = await next_request_id()

    # 发送 role chunk
    role_chunk = ChatCompletionStreamResponse(
        id=completion_id, created=created,
        model=request.model or MODEL_NAME,
        choices=[ChatCompletionStreamChoice(
            index=0, delta=DeltaMessage(role="assistant"), finish_reason=None
        )]
    )
    yield f"data: {role_chunk.model_dump_json()}\n\n"

    all_tokens = []
    prev_text = ""

    try:
        handle = cb_pipe.add_request(req_id, prompt, config)

        while True:
            cb_pipe.step()

            if handle.can_read():
                outputs = handle.read()
                for beam_id, gen_output in outputs.items():
                    token_ids = gen_output.generated_ids
                    if token_ids:
                        full_text = tokenizer.decode(token_ids)
                        # 增量: 只发送新增部分
                        new_text = full_text[len(prev_text):]
                        prev_text = full_text
                        if new_text:
                            all_tokens.append(new_text)
                            chunk = ChatCompletionStreamResponse(
                                id=completion_id, created=created,
                                model=request.model or MODEL_NAME,
                                choices=[ChatCompletionStreamChoice(
                                    index=0, delta=DeltaMessage(content=new_text), finish_reason=None
                                )]
                            )
                            yield f"data: {chunk.model_dump_json()}\n\n"

            status = handle.get_status()
            if status != ov_genai.GenerationStatus.RUNNING:
                # 读取最后的输出
                if handle.can_read():
                    outputs = handle.read()
                    for beam_id, gen_output in outputs.items():
                        token_ids = gen_output.generated_ids
                        if token_ids:
                            full_text = tokenizer.decode(token_ids)
                            new_text = full_text[len(prev_text):]
                            prev_text = full_text
                            if new_text:
                                all_tokens.append(new_text)
                                chunk = ChatCompletionStreamResponse(
                                    id=completion_id, created=created,
                                    model=request.model or MODEL_NAME,
                                    choices=[ChatCompletionStreamChoice(
                                        index=0, delta=DeltaMessage(content=new_text), finish_reason=None
                                    )]
                                )
                                yield f"data: {chunk.model_dump_json()}\n\n"
                break

            await asyncio.sleep(0)  # 让出控制权给其他请求

    except RuntimeError as e:
        error_msg = str(e).lower()
        if "out of memory" in error_msg or "oom" in error_msg:
            logger.error(f"流式推理 OOM: {e}")
            error_chunk = ChatCompletionStreamResponse(
                id=completion_id, created=created,
                model=request.model or MODEL_NAME,
                choices=[ChatCompletionStreamChoice(
                    index=0,
                    delta=DeltaMessage(content="\n\n[ERROR: GPU 显存不足，请缩短对话历史]"),
                    finish_reason="error"
                )]
            )
            yield f"data: {error_chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
            return
        raise

    # 判断工具调用
    full_text = "".join(all_tokens)
    _, tool_calls = parse_tool_calls(full_text)
    finish_reason = "tool_calls" if tool_calls else "stop"

    done_chunk = ChatCompletionStreamResponse(
        id=completion_id, created=created,
        model=request.model or MODEL_NAME,
        choices=[ChatCompletionStreamChoice(
            index=0, delta=DeltaMessage(), finish_reason=finish_reason
        )]
    )
    yield f"data: {done_chunk.model_dump_json()}\n\n"
    yield "data: [DONE]\n\n"


# ========== 健康检查 & 管线指标 ==========

@app.get("/health")
async def health():
    metrics_data = {}
    if cb_pipe:
        try:
            m = cb_pipe.get_metrics()
            metrics_data = {
                "cache_usage": m.cache_usage,
                "avg_cache_usage": m.avg_cache_usage,
                "max_cache_usage": m.max_cache_usage,
                "active_requests": m.requests,
                "scheduled_requests": m.scheduled_requests,
            }
        except Exception:
            pass

    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "max_context_length": MAX_CONTEXT_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "performance_hint": PERFORMANCE_HINT,
        "pipeline_type": "ContinuousBatching",
        "pipeline_metrics": metrics_data,
    }

@app.get("/")
async def root():
    return {
        "message": "OpenVINO OpenAI-Compatible API Server v3.0",
        "model": MODEL_NAME,
        "device": DEVICE,
        "max_context_length": MAX_CONTEXT_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "performance_hint": PERFORMANCE_HINT,
        "pipeline_type": "ContinuousBatching",
        "endpoints": [
            "/v1/models",
            "/v1/chat/completions",
            "/health"
        ]
    }

# ========== 管线指标 API ==========

@app.get("/v1/pipeline/metrics")
async def pipeline_metrics():
    """获取 Continuous Batching 管线指标"""
    if not cb_pipe:
        return {"error": "Pipeline not initialized"}
    m = cb_pipe.get_metrics()
    return {
        "cache_usage": m.cache_usage,
        "avg_cache_usage": m.avg_cache_usage,
        "max_cache_usage": m.max_cache_usage,
        "active_requests": m.requests,
        "scheduled_requests": m.scheduled_requests,
    }

# ========== 启动 ==========

# Performance Hint 映射
PERF_HINT_MAP = {
    "LATENCY": "LATENCY",
    "THROUGHPUT": "THROUGHPUT",
    "CUMULATIVE_THROUGHPUT": "CUMULATIVE_THROUGHPUT",
}

def main():
    global MODEL_PATH, MODEL_NAME, DEVICE, HOST, PORT
    global MAX_CONTEXT_LENGTH, MAX_NEW_TOKENS, PERFORMANCE_HINT
    global cb_pipe, tokenizer

    import argparse
    parser = argparse.ArgumentParser(description="OpenVINO OpenAI-Compatible API Server v3.0")
    parser.add_argument("--model-path", default="d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov",
                        help="模型目录路径")
    parser.add_argument("--model-name", default=None,
                        help="模型显示名称（默认从目录名提取）")
    parser.add_argument("--device", default="AUTO:GPU,NPU",
                        help="推理设备: CPU, GPU, NPU, AUTO:GPU,NPU")
    parser.add_argument("--port", type=int, default=8000,
                        help="监听端口")
    parser.add_argument("--host", default="0.0.0.0",
                        help="监听地址")
    parser.add_argument("--max-context-length", type=int, default=32768,
                        help="最大上下文长度 (tokens)")
    parser.add_argument("--max-new-tokens", type=int, default=4096,
                        help="单次生成最大 token 数")
    parser.add_argument("--cache-dir", default=None,
                        help="编译模型缓存目录 (加速后续启动)")
    parser.add_argument("--performance-hint", default="LATENCY",
                        choices=["LATENCY", "THROUGHPUT", "CUMULATIVE_THROUGHPUT"],
                        help="性能模式: LATENCY(低延迟), THROUGHPUT(高吞吐), CUMULATIVE_THROUGHPUT(累积吞吐)")
    parser.add_argument("--kv-cache-size", type=int, default=0,
                        help="KV Cache 大小 (GB), 0=自动")
    parser.add_argument("--dynamic-split-fuse", action="store_true", default=True,
                        help="启用 Dynamic Split Fuse (默认开启)")
    parser.add_argument("--no-dynamic-split-fuse", action="store_false", dest="dynamic_split_fuse")
    parser.add_argument("--enable-prefix-caching", action="store_true", default=False,
                        help="启用 Prefix Caching (多轮对话加速)")
    args = parser.parse_args()

    MODEL_PATH = args.model_path
    MODEL_NAME = args.model_name if args.model_name else derive_model_name(args.model_path)
    DEVICE = args.device
    HOST = args.host
    PORT = args.port
    MAX_CONTEXT_LENGTH = args.max_context_length
    MAX_NEW_TOKENS = args.max_new_tokens
    PERFORMANCE_HINT = args.performance_hint

    print("=" * 60)
    print("OpenVINO API Server v3.0 (Continuous Batching)")
    print("=" * 60)
    print(f"  模型:         {MODEL_NAME}")
    print(f"  路径:         {MODEL_PATH}")
    print(f"  设备:         {DEVICE}")
    print(f"  性能模式:     {PERFORMANCE_HINT}")
    print(f"  最大上下文:   {MAX_CONTEXT_LENGTH} tokens")
    print(f"  最大生成:     {MAX_NEW_TOKENS} tokens")
    print(f"  KV Cache:     {'自动' if args.kv_cache_size == 0 else f'{args.kv_cache_size} GB'}")
    print(f"  Split Fuse:   {'ON' if args.dynamic_split_fuse else 'OFF'}")
    print(f"  Prefix Cache: {'ON' if args.enable_prefix_caching else 'OFF'}")
    print(f"  地址:         http://localhost:{PORT}")
    print()

    # ---------- 编译缓存 ----------
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(MODEL_PATH), "ov_cache")
    os.makedirs(cache_dir, exist_ok=True)

    # ---------- SchedulerConfig (CB 核心) ----------
    scheduler_config = ov_genai.SchedulerConfig()
    scheduler_config.dynamic_split_fuse = args.dynamic_split_fuse
    scheduler_config.enable_prefix_caching = args.enable_prefix_caching
    if args.kv_cache_size > 0:
        scheduler_config.cache_size = args.kv_cache_size

    # ---------- 设备属性 (Performance Hints + 编译缓存) ----------
    device_config = {
        "CACHE_DIR": cache_dir,
    }
    # Performance Hints
    if PERFORMANCE_HINT in PERF_HINT_MAP:
        device_config["PERFORMANCE_HINT"] = PERF_HINT_MAP[PERFORMANCE_HINT]

    print("加载模型 (Continuous Batching Pipeline)...")
    start = time.time()

    cb_pipe = ov_genai.ContinuousBatchingPipeline(
        MODEL_PATH,
        scheduler_config,
        DEVICE,
        device_config,
    )
    tokenizer = cb_pipe.get_tokenizer()

    elapsed = time.time() - start
    print(f"[OK] 模型加载完成! 耗时: {elapsed:.1f} 秒")

    # 打印 pipeline metrics
    try:
        m = cb_pipe.get_metrics()
        print(f"  Cache usage: {m.cache_usage:.1%}")
    except Exception:
        pass

    import uvicorn
    print(f"\n[OK] API 服务启动: http://localhost:{PORT}")
    print(f"  - POST /v1/chat/completions (CB + 异步 + 工具调用)")
    print(f"  - GET  /v1/models")
    print(f"  - GET  /v1/pipeline/metrics")
    print("=" * 60)
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")

if __name__ == "__main__":
    main()
