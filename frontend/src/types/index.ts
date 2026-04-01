// ========== 模型 ==========
export interface ModelInfo {
  id: string;
  name: string;
  type: 'openvino' | 'gguf';
  path: string;
  size_mb: number;
  estimated_runtime_memory_mb: number;
  recommended_devices: string[];
  has_tokenizer: boolean;
  config: Record<string, string>;
}

// ========== 设备 ==========
export interface DeviceInfo {
  id: string;
  name: string;
  type: string;
  available: boolean;
  vram_total_mb?: number | null;
  vram_used_mb?: number | null;
  vram_free_mb?: number | null;
}

export interface DevicesResponse {
  devices: DeviceInfo[];
  recommended: string;
}

// ========== 服务 ==========
export interface ServiceInfo {
  service_id: string;
  model_path: string;
  model_name: string;
  model_type: string;
  device: string;
  port: number;
  pid: number;
  status: 'starting' | 'running' | 'error' | 'stopping';
  start_time: string;
  uptime_seconds: number;
  estimated_memory_mb: number;
  cpu_percent: number;
  memory_mb: number;
  healthy?: boolean;
}

// ========== 资源评估 ==========
export interface FeasibilityResult {
  feasible: boolean;
  reason: string;
  resource_summary?: {
    model_estimated_mb: number;
    system_memory_total_mb: number;
    system_memory_available_mb: number;
    system_memory_used_by_services_mb: number;
    gpu_vram_total_mb: number | null;
    gpu_vram_used_by_services_mb: number;
    gpu_vram_system_reserved_mb: number;
    gpu_vram_available_mb: number | null;
  };
}

// ========== 监控 ==========
export interface SystemMetrics {
  timestamp: string;
  cpu: {
    percent: number;
    cores: number;
    freq_mhz: number;
  };
  memory: {
    total_mb: number;
    used_mb: number;
    available_mb: number;
    percent: number;
  };
  gpu: {
    vram_total_mb: number | null;
    vram_used_mb: number | null;
    vram_free_mb: number | null;
  };
  services: ServiceInfo[];
}
