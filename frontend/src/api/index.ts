import axios from 'axios';
import type { ModelInfo, DevicesResponse, FeasibilityResult, ServiceInfo, SystemMetrics } from '../types';

const api = axios.create({
  baseURL: '/api',
  timeout: 30000,
});

// ========== 模型 ==========
export async function fetchModels(): Promise<ModelInfo[]> {
  const { data } = await api.get('/models');
  return data.models;
}

// ========== 设备 ==========
export async function fetchDevices(): Promise<DevicesResponse> {
  const { data } = await api.get('/devices');
  return data;
}

// ========== 资源评估 ==========
export async function checkFeasibility(modelId: string, device: string): Promise<FeasibilityResult> {
  const { data } = await api.post('/services/check-feasibility', {
    model_id: modelId,
    device,
  });
  return data;
}

// ========== 服务管理 ==========
export async function fetchServices(): Promise<ServiceInfo[]> {
  const { data } = await api.get('/services');
  return data.services;
}

export interface StartServiceOptions {
  model_id: string;
  device: string;
  port?: number | null;
  performance_hint?: string;
  enable_prefix_caching?: boolean;
}

export async function startService(options: StartServiceOptions) {
  const { data } = await api.post('/services/start', {
    model_id: options.model_id,
    device: options.device,
    port: options.port || null,
    performance_hint: options.performance_hint || 'LATENCY',
    enable_prefix_caching: options.enable_prefix_caching || false,
  });
  return data;
}

export async function stopService(serviceId: string) {
  const { data } = await api.post(`/services/${serviceId}/stop`);
  return data;
}

export async function fetchServiceLogs(serviceId: string, lines = 200): Promise<string> {
  const { data } = await api.get(`/services/${serviceId}/logs`, { params: { lines } });
  return data.logs;
}

export async function fetchServiceHealth(serviceId: string) {
  const { data } = await api.get(`/services/${serviceId}/health`);
  return data;
}

export async function fetchNextPort(): Promise<number> {
  const { data } = await api.get('/services/next-port');
  return data.port;
}

// ========== 监控 ==========
export async function fetchMetrics(): Promise<SystemMetrics> {
  const { data } = await api.get('/monitoring/metrics');
  return data;
}
