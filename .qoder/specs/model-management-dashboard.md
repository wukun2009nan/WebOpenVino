# OpenVINO 模型管理面板 - 实施计划

## 概述

为 OpenVINO 本地推理项目创建 React 前端 + Python 管理后端，核心能力：
- 扫描并展示本地可用模型
- 根据模型类型自动匹配推荐设备（GPU/NPU/CPU）
- **同时创建和管理多个不同模型的推理服务**
- **启动前评估资源可行性，资源不足时硬性拦截**
- 实时监控 CPU、内存、显存、服务健康状态

## 架构

```
React 前端 (localhost:5173)  ←→  管理后端 (localhost:9000)  ←→  推理服务们 (localhost:8000, 8001, ...)
     │                              │
     │  HTTP REST + WebSocket       │  subprocess 进程管理
     │                              │  psutil 系统监控
     │                              │  资源可行性评估引擎
     └──────────────────────────────┘
```

三层服务：
- **管理后端** (`management_server.py`): FastAPI, 端口 9000, 模型扫描/设备检测/多进程管理/资源评估/系统监控
- **前端** (`frontend/`): React + TypeScript + Vite + Ant Design
- **推理服务** (`openai_api_server.py`): 每个模型一个进程实例，端口从 8000 自动递增

---

## 第一部分：修改现有文件

### `d:\dev\OpenVINO\openai_api_server.py`

添加 `argparse` 命令行参数，使其可被管理后端参数化启动：

```python
# 在 if __name__ == "__main__" 中添加：
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--model-path", default="d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov")
parser.add_argument("--model-name", default=None)  # 不传则从目录名提取
parser.add_argument("--device", default="AUTO:GPU,NPU")
parser.add_argument("--port", type=int, default=8000)
parser.add_argument("--host", default="0.0.0.0")
args = parser.parse_args()
```

改动点：
- 将模块顶部的 `MODEL_PATH`, `MODEL_NAME`, `DEVICE`, `HOST`, `PORT` 硬编码值改为由 `main()` 函数中 argparse 传入的值赋值
- 模型加载代码（第 41-44 行）移到 `main()` 函数内，避免 import 时立即执行
- `MODEL_NAME` 默认从 `model-path` 目录名中提取（去掉 `-int4-ov` 等后缀，转小写加连字符）
- 保持向后兼容：无参数直接运行时行为不变

---

## 第二部分：管理后端 (`management_server.py`)

单文件方案，约 400-500 行。

### 核心数据结构

```python
# 服务注册表（内存中维护）
services: Dict[str, ServiceInfo] = {}

class ServiceInfo:
    service_id: str       # uuid 短 ID
    model_path: str       # 模型绝对路径
    model_name: str       # 模型显示名
    model_type: str       # "openvino" | "gguf"
    device: str           # "GPU" | "NPU" | "CPU" | "AUTO:GPU,NPU"
    port: int             # 监听端口
    pid: int              # 进程 PID
    status: str           # "starting" | "running" | "error" | "stopping"
    start_time: datetime
    process: subprocess.Popen  # 进程对象引用
    estimated_memory_mb: int   # 预估内存/显存占用
```

### API 端点

#### 模型扫描 `GET /api/models`

扫描 `d:\dev\OpenVINO\models\` 目录：
- **OpenVINO IR 模型**: 子目录中存在 `openvino_model.xml` + `openvino_model.bin`
- **GGUF 模型**: `*.gguf` 文件

返回每个模型：
```json
{
  "id": "qwen2.5-7b-instruct-int4-ov",
  "name": "Qwen2.5-7B-Instruct-int4-ov",
  "type": "openvino",
  "path": "d:/dev/OpenVINO/models/Qwen2.5-7B-Instruct-int4-ov",
  "size_mb": 4458,
  "estimated_runtime_memory_mb": 5800,
  "recommended_devices": ["AUTO:GPU,NPU", "GPU", "CPU"],
  "has_tokenizer": true
}
```

**`estimated_runtime_memory_mb` 估算规则**：
- OpenVINO IR 模型：`bin 文件大小 × 1.3`（加载到设备后的运行时开销约 30%）
- GGUF 模型：`gguf 文件大小 × 1.2`

#### 设备检测 `GET /api/devices`

使用 `openvino.Core()` 检测设备，返回：
```json
{
  "devices": [
    {"id": "CPU", "name": "Intel Core Ultra 7 258V", "type": "cpu", "available": true},
    {"id": "GPU", "name": "Intel Arc 140V", "type": "gpu", "available": true,
     "vram_total_mb": 16384, "vram_used_mb": 2048, "vram_free_mb": 14336},
    {"id": "NPU", "name": "Intel AI Boost", "type": "npu", "available": true}
  ],
  "recommended": "AUTO:GPU,NPU"
}
```

GPU 显存获取方案（Windows）：
1. 优先尝试 WMI `Win32_VideoController.AdapterRAM`
2. 已用显存通过 `psutil` 或 Performance Counter 估算
3. 获取失败时返回 `vram_total_mb: null`，前端显示"未知"

#### 资源可行性评估 `POST /api/services/check-feasibility`

**这是核心新增功能**。启动前调用，评估是否有足够资源：

请求：
```json
{
  "model_id": "qwen2.5-7b-instruct-int4-ov",
  "device": "GPU"
}
```

评估逻辑：
```
1. 获取模型 estimated_runtime_memory_mb
2. 根据 device 判断资源类型：
   - device 含 "GPU" → 检查 GPU 显存
   - device 含 "NPU" → 检查系统内存（NPU 使用共享内存）
   - device == "CPU" → 检查系统内存
   - device == "AUTO:GPU,NPU" → 检查 GPU 显存 + 系统内存
3. 计算已运行服务占用的资源总量（从 services 注册表汇总）
4. 可用资源 = 总资源 - 已占用 - 系统保留（保留 2GB 内存 / 1GB 显存给系统）
5. 判定：
   - 可用资源 >= 模型预估需求 → feasible: true
   - 可用资源 < 模型预估需求 → feasible: false, reason: "GPU 显存不足: 需要 5.8GB, 可用 3.2GB"
```

返回：
```json
{
  "feasible": false,
  "reason": "GPU 显存不足：模型预估需要 5800MB，当前可用 3200MB（总 16384MB，已被 2 个服务占用 11884MB，系统保留 1024MB）",
  "resource_summary": {
    "gpu_vram_total_mb": 16384,
    "gpu_vram_used_by_services_mb": 11884,
    "gpu_vram_system_reserved_mb": 1024,
    "gpu_vram_available_mb": 3200,
    "model_estimated_mb": 5800,
    "system_memory_total_mb": 32768,
    "system_memory_available_mb": 18000
  }
}
```

#### 服务管理

| 端点 | 方法 | 说明 |
|------|------|------|
| `GET /api/services` | GET | 列出所有服务（含状态、资源占用） |
| `POST /api/services/start` | POST | 启动服务（先调 check-feasibility，不通过则 400 拒绝） |
| `POST /api/services/{id}/stop` | POST | 停止指定服务 |
| `GET /api/services/{id}/logs` | GET | 获取日志（最近 200 行） |
| `GET /api/services/{id}/health` | GET | 代理健康检查 |

**`POST /api/services/start` 启动流程**：
1. **资源可行性检查**（硬性拦截）→ 不通过返回 400 + 详细原因
2. **端口自动分配**：从 8000 开始递增，跳过已被占用的端口（检查 services 注册表 + `psutil.net_connections()`）
3. 构建命令：
   ```
   d:\dev\OpenVINO\openvino_env\Scripts\python.exe d:\dev\OpenVINO\openai_api_server.py
     --model-path {model_path} --device {device} --port {port}
   ```
4. `subprocess.Popen` 启动，日志输出到 `d:\dev\OpenVINO\logs\{service_id}.log`
5. 注册服务信息，状态设为 `starting`
6. 后台 `asyncio.create_task` 轮询 `http://localhost:{port}/health`，就绪后更新状态为 `running`，超时 120 秒后标记 `error`

**`POST /api/services/{id}/stop` 停止流程**：
1. 状态设为 `stopping`
2. `psutil.Process(pid).terminate()`
3. 等待最多 10 秒
4. 超时则 `kill()`
5. 从注册表移除，释放端口

#### 系统监控

| 端点 | 说明 |
|------|------|
| `GET /api/monitoring/metrics` | 系统指标快照 |
| `WebSocket /ws/metrics` | 每 2 秒推送实时指标 |

指标内容：
```json
{
  "timestamp": "...",
  "cpu": {"percent": 25.5, "cores": 8, "freq_mhz": 2500},
  "memory": {"total_mb": 32768, "used_mb": 16384, "available_mb": 16384, "percent": 50.0},
  "gpu": {"vram_total_mb": 16384, "vram_used_mb": 8000, "vram_percent": 48.8},
  "services": [
    {
      "service_id": "abc123",
      "model_name": "qwen2.5-7b",
      "port": 8000,
      "status": "running",
      "pid": 12345,
      "cpu_percent": 5.2,
      "memory_mb": 2048,
      "uptime_seconds": 3600,
      "healthy": true
    }
  ]
}
```

### 需安装的 Python 包
```
psutil     # 系统监控 + 进程管理
wmi        # Windows GPU 显存信息
```

---

## 第三部分：React 前端

### 技术栈
- React 18 + TypeScript + Vite
- Ant Design 5（UI 组件库）
- Recharts（监控图表）
- Axios（HTTP）

### 初始化
```bash
cd d:\dev\OpenVINO
npm create vite@latest frontend -- --template react-ts
cd frontend && npm install antd @ant-design/icons recharts axios
```

### 文件结构
```
d:\dev\OpenVINO\frontend\src\
├── main.tsx
├── App.tsx                 # 路由 + Ant Design Layout 布局（侧边栏导航）
├── api/
│   └── index.ts            # Axios 实例，所有 API 函数
├── hooks/
│   └── useWebSocket.ts     # WebSocket 连接 + 自动重连
├── types/
│   └── index.ts            # 模型、设备、服务、指标的 TS 类型
├── pages/
│   ├── Dashboard.tsx       # 仪表盘
│   ├── Models.tsx          # 模型列表
│   ├── Services.tsx        # 多服务管理（核心页面）
│   └── Monitoring.tsx      # 实时监控
└── components/
    ├── Layout.tsx          # Ant Design Sider 布局
    ├── StatusBadge.tsx     # 服务状态指示灯
    └── MetricCard.tsx      # 数值指标卡片
```

### 页面设计

#### 1. 仪表盘 (`/`)
- 4 个 Statistic 卡片：本地模型数 | 运行中服务数 | CPU% | 内存%
- 运行中服务快照表格（模型名、设备、端口、状态灯、运行时长、健康状态）
- "新建服务"快捷按钮

#### 2. 模型列表 (`/models`)
- Ant Design Table：名称、类型(OV/GGUF)、大小、预估内存、推荐设备、操作列
- 操作列："启动服务"按钮 → 跳转到服务管理页并预填模型
- 顶部"刷新"按钮重新扫描

#### 3. 服务管理 (`/services`) — 核心页面

**新建服务区域**（页面顶部 Card）：
- Step 1: 选择模型（Select 下拉，显示模型名+类型+大小）
- Step 2: 选择设备（Radio.Group，根据模型类型自动推荐并高亮，选项有 AUTO:GPU,NPU / GPU / NPU / CPU）
- Step 3: 端口（InputNumber，自动填入下一个可用端口，允许手动修改）
- **资源评估区域**（选完模型+设备后自动触发）：
  - 调用 `POST /api/services/check-feasibility`
  - 可行 → 绿色 Alert："资源充足，预计占用显存 5.8GB / 可用 14.3GB"
  - 不可行 → 红色 Alert + 启动按钮禁用（disabled）："GPU 显存不足：需要 5.8GB，可用 3.2GB"
  - 展示资源摘要条（Progress bar）：显存已用/总量、内存已用/总量
- 启动按钮（资源不足时 disabled + Tooltip 提示原因）

**运行中服务列表**（页面下方）：
- 每个服务一个 Card：
  - 标题：模型名 + 状态 Badge（绿色运行/黄色启动中/红色异常）
  - 信息：设备、端口、PID、运行时长、CPU%、内存占用
  - API 地址：`http://localhost:{port}/v1`（可复制）
  - 操作按钮：查看日志（Modal 弹窗）| 停止服务（二次确认 Popconfirm）

#### 4. 系统监控 (`/monitoring`)
- 3 个 Progress 环形图：CPU% | 内存% | GPU 显存%
- 2 个 Recharts 折线图（保留 60 个点，2 秒刷新）：
  - CPU 使用率趋势
  - 内存使用趋势
- 服务进程表格：PID、模型名、设备、CPU%、内存MB、状态

### 数据通信
- REST: 模型列表、设备检测、资源评估、服务启停、日志
- WebSocket (`ws://localhost:9000/ws/metrics`): 监控页实时指标，2 秒间隔
- 轮询: 服务列表 5 秒刷新（`setInterval`），资源评估在选择模型/设备时触发

---

## 实施步骤

### Step 1: 修改 `openai_api_server.py` 支持命令行参数
- 文件：`d:\dev\OpenVINO\openai_api_server.py`
- 添加 argparse，将硬编码配置参数化
- 模型加载逻辑移入 main() 函数

### Step 2: 安装 Python 依赖
- `openvino_env\Scripts\pip.exe install psutil wmi`

### Step 3: 创建 `management_server.py`
- 文件：`d:\dev\OpenVINO\management_server.py`
- 实现全部 API：模型扫描、设备检测、资源评估、服务管理（多服务启停）、系统监控 + WebSocket
- 创建 `d:\dev\OpenVINO\logs\` 目录

### Step 4: 初始化 React 前端
- `npm create vite@latest frontend -- --template react-ts`
- 安装依赖：antd, @ant-design/icons, recharts, axios, react-router-dom
- 配置 `vite.config.ts` 代理 `/api` 和 `/ws` 到 localhost:9000

### Step 5: 实现前端布局和路由
- Layout.tsx: Ant Design Sider 侧边栏
- App.tsx: React Router 路由配置

### Step 6: 实现前端页面
- Dashboard.tsx
- Models.tsx
- Services.tsx（含资源评估 UI + 多服务管理）
- Monitoring.tsx（含 WebSocket 实时图表）

### Step 7: 联调测试

---

## 关键文件清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `d:\dev\OpenVINO\openai_api_server.py` | 修改 | 添加 argparse 命令行参数 |
| `d:\dev\OpenVINO\management_server.py` | 新建 | 管理后端（单文件） |
| `d:\dev\OpenVINO\frontend\vite.config.ts` | 新建 | Vite 配置 + API 代理 |
| `d:\dev\OpenVINO\frontend\src\App.tsx` | 新建 | 路由 + 布局 |
| `d:\dev\OpenVINO\frontend\src\api\index.ts` | 新建 | API 客户端 |
| `d:\dev\OpenVINO\frontend\src\types\index.ts` | 新建 | TS 类型定义 |
| `d:\dev\OpenVINO\frontend\src\hooks\useWebSocket.ts` | 新建 | WebSocket Hook |
| `d:\dev\OpenVINO\frontend\src\pages\Dashboard.tsx` | 新建 | 仪表盘 |
| `d:\dev\OpenVINO\frontend\src\pages\Models.tsx` | 新建 | 模型列表 |
| `d:\dev\OpenVINO\frontend\src\pages\Services.tsx` | 新建 | 多服务管理（核心） |
| `d:\dev\OpenVINO\frontend\src\pages\Monitoring.tsx` | 新建 | 实时监控 |
| `d:\dev\OpenVINO\frontend\src\components\Layout.tsx` | 新建 | 侧边栏布局 |
| `d:\dev\OpenVINO\frontend\src\components\StatusBadge.tsx` | 新建 | 状态指示 |
| `d:\dev\OpenVINO\frontend\src\components\MetricCard.tsx` | 新建 | 指标卡片 |

---

## 验证方案

1. **管理后端启动**：
   ```bash
   d:\dev\OpenVINO\openvino_env\Scripts\python.exe management_server.py
   ```
   - 访问 `http://localhost:9000/api/models` → 返回模型列表
   - 访问 `http://localhost:9000/api/devices` → 返回设备列表

2. **前端启动**：
   ```bash
   cd d:\dev\OpenVINO\frontend && npm run dev
   ```
   - 访问 `http://localhost:5173` → 仪表盘页面正常渲染

3. **多服务管理验证**：
   - 在服务管理页选择模型 + 设备 → 资源评估自动显示
   - 点击启动 → 服务进入 "启动中" → "运行中"
   - 再启动第二个服务 → 端口自动分配为 8001
   - 资源评估正确反映已有服务的占用

4. **资源拦截验证**：
   - 在已运行多个服务、资源接近满载时尝试启动新服务
   - 评估显示红色警告 + 启动按钮被禁用

5. **监控验证**：
   - 监控页面图表实时更新
   - 各服务进程的 CPU、内存数据正确显示

6. **命令行参数验证**：
   ```bash
   d:\dev\OpenVINO\openvino_env\Scripts\python.exe openai_api_server.py --port 8001 --device GPU
   ```
