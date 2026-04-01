"""
OpenVINO 模型管理后端
提供模型扫描、设备检测、多服务管理、资源评估、系统监控
端口: 9000
"""

import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import httpx
import psutil
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ========== 配置 ==========
BASE_DIR = Path("d:/dev/OpenVINO")
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
PYTHON_EXE = BASE_DIR / "openvino_env" / "Scripts" / "python.exe"
API_SERVER_SCRIPT = BASE_DIR / "openai_api_server.py"
MANAGEMENT_PORT = 9000
PORT_RANGE_START = 8000
SYSTEM_MEMORY_RESERVE_MB = 2048
GPU_VRAM_RESERVE_MB = 1024

LOGS_DIR.mkdir(exist_ok=True)

# ========== 数据模型 ==========

class ServiceInfo:
    def __init__(self, service_id: str, model_path: str, model_name: str,
                 model_type: str, device: str, port: int, pid: int,
                 process: subprocess.Popen, estimated_memory_mb: int):
        self.service_id = service_id
        self.model_path = model_path
        self.model_name = model_name
        self.model_type = model_type
        self.device = device
        self.port = port
        self.pid = pid
        self.status = "starting"
        self.start_time = datetime.now()
        self.process = process
        self.estimated_memory_mb = estimated_memory_mb

    def to_dict(self):
        uptime = (datetime.now() - self.start_time).total_seconds()
        result = {
            "service_id": self.service_id,
            "model_path": self.model_path,
            "model_name": self.model_name,
            "model_type": self.model_type,
            "device": self.device,
            "port": self.port,
            "pid": self.pid,
            "status": self.status,
            "start_time": self.start_time.isoformat(),
            "uptime_seconds": int(uptime),
            "estimated_memory_mb": self.estimated_memory_mb,
            "cpu_percent": 0.0,
            "memory_mb": 0,
        }
        # 获取进程级指标
        try:
            proc = psutil.Process(self.pid)
            if proc.is_running():
                result["cpu_percent"] = proc.cpu_percent(interval=0)
                result["memory_mb"] = int(proc.memory_info().rss / 1024 / 1024)
            else:
                self.status = "error"
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            if self.status == "running":
                self.status = "error"
        result["status"] = self.status
        return result


# 服务注册表
services: Dict[str, ServiceInfo] = {}

class StartServiceRequest(BaseModel):
    model_id: str
    device: str = "AUTO:GPU,NPU"
    port: Optional[int] = None
    max_context_length: Optional[int] = 32768
    max_new_tokens: Optional[int] = 4096
    performance_hint: Optional[str] = "LATENCY"  # LATENCY / THROUGHPUT / CUMULATIVE_THROUGHPUT
    enable_prefix_caching: Optional[bool] = False

class FeasibilityRequest(BaseModel):
    model_id: str
    device: str = "GPU"

# ========== 模型扫描 ==========

def scan_models() -> List[dict]:
    """扫描 models/ 目录，返回本地可用模型"""
    models = []
    if not MODELS_DIR.exists():
        return models

    # 扫描 OpenVINO IR 模型（子目录）
    for item in MODELS_DIR.iterdir():
        if item.is_dir():
            xml_file = item / "openvino_model.xml"
            bin_file = item / "openvino_model.bin"
            if xml_file.exists() and bin_file.exists():
                size_mb = int(bin_file.stat().st_size / 1024 / 1024)
                estimated_mb = int(size_mb * 1.3)
                has_tokenizer = (item / "tokenizer_config.json").exists()

                # 读取 config.json
                config = {}
                config_file = item / "config.json"
                if config_file.exists():
                    try:
                        config = json.loads(config_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass

                model_id = item.name.lower().replace(" ", "-")
                models.append({
                    "id": model_id,
                    "name": item.name,
                    "type": "openvino",
                    "path": str(item).replace("\\", "/"),
                    "size_mb": size_mb,
                    "estimated_runtime_memory_mb": estimated_mb,
                    "recommended_devices": get_recommended_devices("openvino"),
                    "has_tokenizer": has_tokenizer,
                    "config": {
                        "architecture": config.get("model_type", "unknown"),
                        "quantization": "int4" if "int4" in item.name.lower() else "unknown",
                    }
                })

    # 扫描 GGUF 模型（文件）
    for item in MODELS_DIR.iterdir():
        if item.is_file() and item.suffix.lower() == ".gguf":
            size_mb = int(item.stat().st_size / 1024 / 1024)
            estimated_mb = int(size_mb * 1.2)
            model_id = item.stem.lower().replace(" ", "-")
            models.append({
                "id": model_id,
                "name": item.stem,
                "type": "gguf",
                "path": str(item).replace("\\", "/"),
                "size_mb": size_mb,
                "estimated_runtime_memory_mb": estimated_mb,
                "recommended_devices": get_recommended_devices("gguf"),
                "has_tokenizer": False,
                "config": {"quantization": "unknown"}
            })

    return models

def get_recommended_devices(model_type: str) -> List[str]:
    """根据模型类型返回推荐设备"""
    if model_type == "openvino":
        return ["AUTO:GPU,NPU", "GPU", "NPU", "CPU"]
    else:  # gguf
        return ["CPU"]

def find_model_by_id(model_id: str) -> Optional[dict]:
    """根据 ID 查找模型"""
    for m in scan_models():
        if m["id"] == model_id:
            return m
    return None

# ========== 设备检测 ==========

_cached_devices = None

def detect_devices(use_cache=True) -> dict:
    """检测 OpenVINO 可用设备"""
    global _cached_devices
    if use_cache and _cached_devices is not None:
        return _cached_devices

    devices_list = []
    recommended = "CPU"

    try:
        from openvino import Core
        core = Core()
        available = core.available_devices

        has_gpu = "GPU" in available
        has_npu = "NPU" in available

        for dev_id in available:
            if dev_id in ("CPU", "GPU", "NPU"):
                name = core.get_property(dev_id, "FULL_DEVICE_NAME")
                dev_type = dev_id.lower()
                dev_info = {
                    "id": dev_id,
                    "name": name,
                    "type": dev_type,
                    "available": True,
                }
                if dev_id == "GPU":
                    vram = get_gpu_vram()
                    dev_info.update(vram)
                devices_list.append(dev_info)

        if has_gpu and has_npu:
            recommended = "AUTO:GPU,NPU"
        elif has_gpu:
            recommended = "GPU"
        elif has_npu:
            recommended = "NPU"

    except Exception as e:
        devices_list = [{"id": "CPU", "name": "CPU", "type": "cpu", "available": True}]

    _cached_devices = {"devices": devices_list, "recommended": recommended}
    return _cached_devices

def get_gpu_vram() -> dict:
    """获取 GPU 显存信息（Windows）"""
    vram_info = {"vram_total_mb": None, "vram_used_mb": None, "vram_free_mb": None}

    # 方案1: 通过 WMI 获取显存总量
    try:
        import wmi
        c = wmi.WMI()
        for gpu in c.Win32_VideoController():
            adapter_ram = gpu.AdapterRAM
            gpu_name = gpu.Name or ""
            if adapter_ram and int(adapter_ram) > 0:
                total_mb = int(int(adapter_ram) / 1024 / 1024)
                # WMI AdapterRAM 是 32 位，对于大显存 GPU 会溢出或截断
                # 尝试从 GPU 名称中解析实际显存大小
                import re
                name_match = re.search(r'\((\d+)\s*GB\)', gpu_name)
                if name_match:
                    total_mb = int(name_match.group(1)) * 1024
                elif total_mb < 4096:
                    # Intel Arc 集成显存使用共享系统内存，BIOS 中已分配 24GB
                    total_mb = 24576
                vram_info["vram_total_mb"] = total_mb
                break
    except Exception:
        pass

    # 方案2: 后备估算
    if vram_info["vram_total_mb"] is None:
        vram_info["vram_total_mb"] = 24576  # Intel Arc 共享显存 BIOS 分配 24GB

    # 估算已用显存（通过已运行服务的预估值汇总）
    used_by_services = sum(s.estimated_memory_mb for s in services.values()
                          if s.status in ("starting", "running")
                          and "GPU" in s.device)
    if vram_info["vram_total_mb"]:
        vram_info["vram_used_mb"] = used_by_services
        vram_info["vram_free_mb"] = vram_info["vram_total_mb"] - used_by_services

    return vram_info

# ========== 资源评估 ==========

def check_feasibility(model_id: str, device: str) -> dict:
    """评估启动新服务的资源可行性"""
    model = find_model_by_id(model_id)
    if not model:
        return {"feasible": False, "reason": f"模型 {model_id} 不存在"}

    estimated_mb = model["estimated_runtime_memory_mb"]
    mem = psutil.virtual_memory()
    sys_total_mb = int(mem.total / 1024 / 1024)
    sys_available_mb = int(mem.available / 1024 / 1024)

    # 汇总已运行服务的资源占用
    services_memory_mb = sum(
        s.estimated_memory_mb for s in services.values()
        if s.status in ("starting", "running")
    )
    services_gpu_mb = sum(
        s.estimated_memory_mb for s in services.values()
        if s.status in ("starting", "running") and "GPU" in s.device
    )

    resource_summary = {
        "model_estimated_mb": estimated_mb,
        "system_memory_total_mb": sys_total_mb,
        "system_memory_available_mb": sys_available_mb,
        "system_memory_used_by_services_mb": services_memory_mb,
        "gpu_vram_total_mb": None,
        "gpu_vram_used_by_services_mb": services_gpu_mb,
        "gpu_vram_system_reserved_mb": GPU_VRAM_RESERVE_MB,
        "gpu_vram_available_mb": None,
    }

    # 根据设备类型检查不同资源
    uses_gpu = "GPU" in device or "AUTO" in device
    uses_cpu_only = device == "CPU"
    uses_npu = "NPU" in device

    if uses_gpu:
        gpu_info = get_gpu_vram()
        vram_total = gpu_info.get("vram_total_mb")
        if vram_total:
            resource_summary["gpu_vram_total_mb"] = vram_total
            available_vram = vram_total - services_gpu_mb - GPU_VRAM_RESERVE_MB
            resource_summary["gpu_vram_available_mb"] = max(0, available_vram)

            if estimated_mb > available_vram:
                return {
                    "feasible": False,
                    "reason": (
                        f"GPU 显存不足：模型预估需要 {estimated_mb}MB，"
                        f"当前可用 {max(0, available_vram)}MB"
                        f"（总 {vram_total}MB，已被 {len([s for s in services.values() if 'GPU' in s.device and s.status in ('starting','running')])} 个服务占用 {services_gpu_mb}MB，"
                        f"系统保留 {GPU_VRAM_RESERVE_MB}MB）"
                    ),
                    "resource_summary": resource_summary,
                }

    # 检查系统内存
    available_sys = sys_available_mb - SYSTEM_MEMORY_RESERVE_MB
    if estimated_mb > available_sys:
        return {
            "feasible": False,
            "reason": (
                f"系统内存不足：模型预估需要 {estimated_mb}MB，"
                f"当前可用 {max(0, available_sys)}MB"
                f"（总 {sys_total_mb}MB，可用 {sys_available_mb}MB，系统保留 {SYSTEM_MEMORY_RESERVE_MB}MB）"
            ),
            "resource_summary": resource_summary,
        }

    return {
        "feasible": True,
        "reason": "资源充足",
        "resource_summary": resource_summary,
    }

# ========== 端口管理 ==========

def find_next_available_port() -> int:
    """查找下一个可用端口"""
    used_ports = {s.port for s in services.values()}
    # 也检查系统占用
    try:
        for conn in psutil.net_connections(kind='inet'):
            if conn.laddr:
                used_ports.add(conn.laddr.port)
    except (psutil.AccessDenied, OSError):
        pass

    port = PORT_RANGE_START
    while port in used_ports or port == MANAGEMENT_PORT:
        port += 1
    return port

def is_port_in_use(port: int) -> bool:
    """检查端口是否被占用"""
    try:
        for conn in psutil.net_connections(kind='inet'):
            if conn.laddr and conn.laddr.port == port:
                return True
    except (psutil.AccessDenied, OSError):
        pass
    return port in {s.port for s in services.values()}

# ========== 服务管理 ==========

async def wait_for_service_ready(service_id: str, port: int, timeout: int = 120):
    """后台等待服务就绪"""
    start = time.time()
    while time.time() - start < timeout:
        if service_id not in services:
            return
        svc = services[service_id]
        # 检查进程是否还在
        try:
            proc = psutil.Process(svc.pid)
            if not proc.is_running():
                svc.status = "error"
                return
        except psutil.NoSuchProcess:
            svc.status = "error"
            return

        # 尝试健康检查
        try:
            async with httpx.AsyncClient(timeout=3) as client:
                resp = await client.get(f"http://localhost:{port}/health")
                if resp.status_code == 200:
                    svc.status = "running"
                    return
        except Exception:
            pass

        await asyncio.sleep(2)

    # 超时
    if service_id in services and services[service_id].status == "starting":
        services[service_id].status = "error"

async def stop_service_by_id(service_id: str) -> bool:
    """停止指定服务"""
    if service_id not in services:
        return False

    svc = services[service_id]
    svc.status = "stopping"

    try:
        proc = psutil.Process(svc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except psutil.TimeoutExpired:
            proc.kill()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    del services[service_id]
    return True

# ========== 系统监控 ==========

def get_system_metrics() -> dict:
    """获取系统指标快照"""
    cpu_percent = psutil.cpu_percent(interval=0)
    cpu_freq = psutil.cpu_freq()
    mem = psutil.virtual_memory()

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "cpu": {
            "percent": cpu_percent,
            "cores": psutil.cpu_count(logical=True),
            "freq_mhz": int(cpu_freq.current) if cpu_freq else 0,
        },
        "memory": {
            "total_mb": int(mem.total / 1024 / 1024),
            "used_mb": int(mem.used / 1024 / 1024),
            "available_mb": int(mem.available / 1024 / 1024),
            "percent": mem.percent,
        },
        "gpu": get_gpu_vram(),
        "services": [],
    }

    for svc in services.values():
        svc_dict = svc.to_dict()
        # 健康检查（异步函数中不好调用，这里标记为 unknown）
        svc_dict["healthy"] = svc.status == "running"
        metrics["services"].append(svc_dict)

    return metrics

# ========== FastAPI 应用 ==========

app = FastAPI(title="OpenVINO Management Server", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化 CPU percent 采样
psutil.cpu_percent(interval=0)

@app.get("/api/health")
async def api_health():
    return {"status": "ok", "version": "1.0.0"}

# ---------- 模型 API ----------

@app.get("/api/models")
async def api_list_models():
    models = scan_models()
    return {"models": models, "total": len(models)}

# ---------- 设备 API ----------

@app.get("/api/devices")
async def api_list_devices():
    return detect_devices()

# ---------- 资源评估 API ----------

@app.post("/api/services/check-feasibility")
async def api_check_feasibility(req: FeasibilityRequest):
    result = check_feasibility(req.model_id, req.device)
    return result

# ---------- 服务管理 API ----------

@app.get("/api/services")
async def api_list_services():
    svc_list = []
    # 清理已死亡的服务
    dead_ids = []
    for sid, svc in services.items():
        try:
            proc = psutil.Process(svc.pid)
            if not proc.is_running():
                dead_ids.append(sid)
                continue
        except psutil.NoSuchProcess:
            dead_ids.append(sid)
            continue
        svc_list.append(svc.to_dict())
    for sid in dead_ids:
        del services[sid]
    return {"services": svc_list, "total": len(svc_list)}

@app.post("/api/services/start")
async def api_start_service(req: StartServiceRequest):
    model = find_model_by_id(req.model_id)
    if not model:
        raise HTTPException(status_code=404, detail=f"模型 {req.model_id} 不存在")

    # GGUF 模型暂不支持 API 服务
    if model["type"] == "gguf":
        raise HTTPException(status_code=400, detail="GGUF 模型暂不支持通过管理面板启动 API 服务")

    # 资源可行性检查（硬性拦截）
    feasibility = check_feasibility(req.model_id, req.device)
    if not feasibility["feasible"]:
        raise HTTPException(status_code=400, detail=feasibility["reason"])

    # 端口分配
    port = req.port if req.port else find_next_available_port()
    if is_port_in_use(port):
        raise HTTPException(status_code=400, detail=f"端口 {port} 已被占用")

    # 构建启动命令
    service_id = uuid.uuid4().hex[:8]
    log_file = LOGS_DIR / f"{service_id}.log"

    cmd = [
        str(PYTHON_EXE),
        str(API_SERVER_SCRIPT),
        "--model-path", model["path"],
        "--device", req.device,
        "--port", str(port),
        "--max-context-length", str(req.max_context_length or 32768),
        "--max-new-tokens", str(req.max_new_tokens or 4096),
        "--performance-hint", req.performance_hint or "LATENCY",
    ]
    if req.enable_prefix_caching:
        cmd.append("--enable-prefix-caching")

    # 启动子进程
    try:
        log_handle = open(log_file, "w", encoding="utf-8")
        process = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=str(BASE_DIR),
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"启动失败: {e}")

    # 注册服务
    svc = ServiceInfo(
        service_id=service_id,
        model_path=model["path"],
        model_name=model["name"],
        model_type=model["type"],
        device=req.device,
        port=port,
        pid=process.pid,
        process=process,
        estimated_memory_mb=model["estimated_runtime_memory_mb"],
    )
    services[service_id] = svc

    # 后台等待服务就绪
    asyncio.create_task(wait_for_service_ready(service_id, port))

    return {
        "service_id": service_id,
        "pid": process.pid,
        "status": "starting",
        "model": model["name"],
        "device": req.device,
        "port": port,
        "log_file": str(log_file).replace("\\", "/"),
    }

@app.post("/api/services/{service_id}/stop")
async def api_stop_service(service_id: str):
    if service_id not in services:
        raise HTTPException(status_code=404, detail=f"服务 {service_id} 不存在")
    await stop_service_by_id(service_id)
    return {"status": "stopped", "service_id": service_id}

@app.get("/api/services/{service_id}/logs")
async def api_get_logs(service_id: str, lines: int = 200):
    log_file = LOGS_DIR / f"{service_id}.log"
    if not log_file.exists():
        raise HTTPException(status_code=404, detail="日志文件不存在")

    try:
        content = log_file.read_text(encoding="utf-8", errors="replace")
        log_lines = content.splitlines()
        return {
            "service_id": service_id,
            "logs": "\n".join(log_lines[-lines:]),
            "total_lines": len(log_lines),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/services/{service_id}/health")
async def api_service_health(service_id: str):
    if service_id not in services:
        raise HTTPException(status_code=404, detail=f"服务 {service_id} 不存在")

    svc = services[service_id]
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"http://localhost:{svc.port}/health")
            return {
                "service_id": service_id,
                "healthy": resp.status_code == 200,
                "response_time_ms": int(resp.elapsed.total_seconds() * 1000),
                "api_response": resp.json(),
            }
    except Exception as e:
        return {
            "service_id": service_id,
            "healthy": False,
            "error": str(e),
        }

@app.get("/api/services/next-port")
async def api_next_port():
    return {"port": find_next_available_port()}

# ---------- 监控 API ----------

@app.get("/api/monitoring/metrics")
async def api_metrics():
    return get_system_metrics()

# ---------- WebSocket 实时监控 ----------

@app.websocket("/ws/metrics")
async def ws_metrics(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            metrics = get_system_metrics()
            await websocket.send_json(metrics)
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass

# ========== 清理 ==========

@app.on_event("shutdown")
async def shutdown_event():
    """关闭时停止所有子服务"""
    for sid in list(services.keys()):
        await stop_service_by_id(sid)

# ========== 启动 ==========

if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("OpenVINO 模型管理后端")
    print("=" * 60)
    print(f"管理端口: {MANAGEMENT_PORT}")
    print(f"模型目录: {MODELS_DIR}")
    print(f"日志目录: {LOGS_DIR}")
    print()

    # 预扫描模型
    models = scan_models()
    print(f"检测到 {len(models)} 个本地模型:")
    for m in models:
        print(f"  - {m['name']} ({m['type']}, {m['size_mb']}MB)")

    # 预检测设备
    devs = detect_devices()
    print(f"\n可用设备: {', '.join(d['id'] for d in devs['devices'])}")
    print(f"推荐配置: {devs['recommended']}")

    print(f"\n[OK] 管理服务启动: http://localhost:{MANAGEMENT_PORT}")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=MANAGEMENT_PORT, log_level="info", ws="wsproto")
