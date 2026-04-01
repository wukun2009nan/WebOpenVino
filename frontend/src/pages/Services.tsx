import { useEffect, useState, useCallback } from 'react';
import {
  Card, Select, Radio, InputNumber, Button, Space, Alert, Progress, Switch,
  Typography, Popconfirm, Modal, Row, Col, Spin, message, Divider, Tag, Tooltip,
} from 'antd';
import {
  PlayCircleOutlined, StopOutlined, FileTextOutlined, QuestionCircleOutlined,
} from '@ant-design/icons';
import { useSearchParams } from 'react-router-dom';
import { StatusTag } from '../components/StatusBadge';
import {
  fetchModels, fetchDevices, fetchServices, fetchNextPort,
  checkFeasibility, startService, stopService, fetchServiceLogs,
} from '../api';
import type { ModelInfo, DeviceInfo, ServiceInfo, FeasibilityResult } from '../types';

const { Text } = Typography;

const PERFORMANCE_HINTS = [
  { label: 'LATENCY', value: 'LATENCY', desc: '低延迟 - 适合单用户实时对话' },
  { label: 'THROUGHPUT', value: 'THROUGHPUT', desc: '高吞吐 - 适合批量请求' },
  { label: 'CUMULATIVE', value: 'CUMULATIVE_THROUGHPUT', desc: '累积吞吐 - 多设备最大化' },
];

export default function Services() {
  const [searchParams] = useSearchParams();
  const preselectedModel = searchParams.get('model') || '';

  // 表单状态
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [, setDevices] = useState<DeviceInfo[]>([]);
  const [recommended, setRecommended] = useState('');
  const [selectedModel, setSelectedModel] = useState('');
  const [selectedDevice, setSelectedDevice] = useState('');
  const [selectedPort, setSelectedPort] = useState<number>(8000);
  const [performanceHint, setPerformanceHint] = useState('LATENCY');
  const [prefixCaching, setPrefixCaching] = useState(false);
  const [feasibility, setFeasibility] = useState<FeasibilityResult | null>(null);
  const [feasLoading, setFeasLoading] = useState(false);
  const [starting, setStarting] = useState(false);

  // 服务列表
  const [services, setServices] = useState<ServiceInfo[]>([]);
  const [servicesLoading, setServicesLoading] = useState(true);

  // 日志弹窗
  const [logModal, setLogModal] = useState<{ open: boolean; serviceId: string; logs: string }>({
    open: false, serviceId: '', logs: '',
  });

  const loadInitData = async () => {
    try {
      const [m, d, s, np] = await Promise.all([
        fetchModels(), fetchDevices(), fetchServices(), fetchNextPort(),
      ]);
      setModels(m);
      setDevices(d.devices);
      setRecommended(d.recommended);
      setServices(s);
      setSelectedPort(np);
      setServicesLoading(false);

      if (preselectedModel && m.find(mm => mm.id === preselectedModel)) {
        setSelectedModel(preselectedModel);
        setSelectedDevice(d.recommended);
      }
    } catch (e: any) {
      message.error('加载数据失败');
      setServicesLoading(false);
    }
  };

  const refreshServices = useCallback(async () => {
    try {
      const [s, np] = await Promise.all([fetchServices(), fetchNextPort()]);
      setServices(s);
      setSelectedPort(np);
    } catch { /* ignore */ }
  }, []);

  useEffect(() => {
    loadInitData();
    const timer = setInterval(refreshServices, 5000);
    return () => clearInterval(timer);
  }, [refreshServices]);

  // 资源评估
  useEffect(() => {
    if (!selectedModel || !selectedDevice) {
      setFeasibility(null);
      return;
    }
    const assess = async () => {
      setFeasLoading(true);
      try {
        const result = await checkFeasibility(selectedModel, selectedDevice);
        setFeasibility(result);
      } catch (e: any) {
        setFeasibility({ feasible: false, reason: e.response?.data?.detail || '评估失败' });
      } finally {
        setFeasLoading(false);
      }
    };
    assess();
  }, [selectedModel, selectedDevice, services.length]);

  const handleStart = async () => {
    if (!selectedModel || !selectedDevice) return;
    setStarting(true);
    try {
      const result = await startService({
        model_id: selectedModel,
        device: selectedDevice,
        port: selectedPort,
        performance_hint: performanceHint,
        enable_prefix_caching: prefixCaching,
      });
      message.success(`服务启动中 (端口 ${result.port})`);
      setSelectedModel('');
      setFeasibility(null);
      refreshServices();
    } catch (e: any) {
      message.error(e.response?.data?.detail || '启动失败');
    } finally {
      setStarting(false);
    }
  };

  const handleStop = async (serviceId: string) => {
    try {
      await stopService(serviceId);
      message.success('服务已停止');
      refreshServices();
    } catch (e: any) {
      message.error('停止失败: ' + (e.response?.data?.detail || e.message));
    }
  };

  const handleViewLogs = async (serviceId: string) => {
    try {
      const logs = await fetchServiceLogs(serviceId);
      setLogModal({ open: true, serviceId, logs });
    } catch {
      message.error('获取日志失败');
    }
  };

  const currentModel = models.find(m => m.id === selectedModel);
  const canStart = selectedModel && selectedDevice && feasibility?.feasible && !starting;

  const deviceOptions = [
    { label: 'AUTO:GPU,NPU', value: 'AUTO:GPU,NPU' },
    { label: 'GPU', value: 'GPU' },
    { label: 'NPU', value: 'NPU' },
    { label: 'CPU', value: 'CPU' },
  ].filter(opt => {
    if (!currentModel) return true;
    return currentModel.recommended_devices.includes(opt.value);
  });

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      {/* 新建服务 */}
      <Card title="新建推理服务">
        <Row gutter={16}>
          <Col span={8}>
            <div style={{ marginBottom: 8 }}>
              <Text strong>1. 选择模型</Text>
            </div>
            <Select
              style={{ width: '100%' }}
              placeholder="选择本地模型"
              value={selectedModel || undefined}
              onChange={(v) => {
                setSelectedModel(v);
                const m = models.find(mm => mm.id === v);
                if (m && m.recommended_devices.length > 0) {
                  setSelectedDevice(m.recommended_devices[0]);
                }
              }}
              options={models
                .filter(m => m.type === 'openvino')
                .map(m => ({
                  label: `${m.name} (${m.size_mb >= 1024 ? (m.size_mb / 1024).toFixed(1) + 'GB' : m.size_mb + 'MB'})`,
                  value: m.id,
                }))}
            />
          </Col>
          <Col span={8}>
            <div style={{ marginBottom: 8 }}>
              <Text strong>2. 选择设备</Text>
              {recommended && <Tag color="blue" style={{ marginLeft: 8 }}>推荐: {recommended}</Tag>}
            </div>
            <Radio.Group
              value={selectedDevice}
              onChange={e => setSelectedDevice(e.target.value)}
              buttonStyle="solid"
              disabled={!selectedModel}
            >
              {deviceOptions.map(opt => (
                <Radio.Button key={opt.value} value={opt.value}>{opt.label}</Radio.Button>
              ))}
            </Radio.Group>
          </Col>
          <Col span={4}>
            <div style={{ marginBottom: 8 }}>
              <Text strong>3. 端口</Text>
            </div>
            <InputNumber
              style={{ width: '100%' }}
              min={1024}
              max={65535}
              value={selectedPort}
              onChange={v => v && setSelectedPort(v)}
            />
          </Col>
          <Col span={4}>
            <div style={{ marginBottom: 8 }}>&nbsp;</div>
            <Button
              type="primary"
              icon={<PlayCircleOutlined />}
              onClick={handleStart}
              disabled={!canStart}
              loading={starting}
              block
            >
              启动服务
            </Button>
          </Col>
        </Row>

        {/* 高级选项: Performance Hints + Prefix Caching */}
        <Row gutter={16} style={{ marginTop: 16 }}>
          <Col span={12}>
            <Space size={4}>
              <Text strong>性能模式</Text>
              <Tooltip title="LATENCY: 优先低延迟，适合单用户对话; THROUGHPUT: 优先高吞吐，适合并发; CUMULATIVE: 多设备累积吞吐">
                <QuestionCircleOutlined style={{ color: '#999' }} />
              </Tooltip>
            </Space>
            <div style={{ marginTop: 4 }}>
              <Radio.Group
                value={performanceHint}
                onChange={e => setPerformanceHint(e.target.value)}
                buttonStyle="solid"
                size="small"
              >
                {PERFORMANCE_HINTS.map(h => (
                  <Tooltip key={h.value} title={h.desc}>
                    <Radio.Button value={h.value}>{h.label}</Radio.Button>
                  </Tooltip>
                ))}
              </Radio.Group>
            </div>
          </Col>
          <Col span={6}>
            <Space size={4}>
              <Text strong>Prefix Caching</Text>
              <Tooltip title="多轮对话加速：缓存相同 prefix 的 KV Cache，减少重复计算">
                <QuestionCircleOutlined style={{ color: '#999' }} />
              </Tooltip>
            </Space>
            <div style={{ marginTop: 4 }}>
              <Switch
                checked={prefixCaching}
                onChange={setPrefixCaching}
                checkedChildren="ON"
                unCheckedChildren="OFF"
              />
            </div>
          </Col>
        </Row>

        {/* 资源评估 */}
        {selectedModel && selectedDevice && (
          <div style={{ marginTop: 16 }}>
            {feasLoading ? (
              <Spin tip="评估资源中..." />
            ) : feasibility ? (
              <>
                <Alert
                  type={feasibility.feasible ? 'success' : 'error'}
                  message={feasibility.reason}
                  showIcon
                  style={{ marginBottom: 12 }}
                />
                {feasibility.resource_summary && (
                  <Row gutter={16}>
                    {feasibility.resource_summary.gpu_vram_total_mb && (
                      <Col span={12}>
                        <Text type="secondary">GPU 显存</Text>
                        <Progress
                          percent={Math.round(
                            ((feasibility.resource_summary.gpu_vram_used_by_services_mb) /
                              feasibility.resource_summary.gpu_vram_total_mb) * 100
                          )}
                          format={() =>
                            `${feasibility.resource_summary!.gpu_vram_used_by_services_mb}MB / ${feasibility.resource_summary!.gpu_vram_total_mb}MB`
                          }
                          status={feasibility.feasible ? 'active' : 'exception'}
                        />
                      </Col>
                    )}
                    <Col span={12}>
                      <Text type="secondary">系统内存</Text>
                      <Progress
                        percent={Math.round(
                          ((feasibility.resource_summary.system_memory_total_mb -
                            feasibility.resource_summary.system_memory_available_mb) /
                            feasibility.resource_summary.system_memory_total_mb) * 100
                        )}
                        format={() =>
                          `${feasibility.resource_summary!.system_memory_total_mb - feasibility.resource_summary!.system_memory_available_mb}MB / ${feasibility.resource_summary!.system_memory_total_mb}MB`
                        }
                        status={feasibility.feasible ? 'active' : 'exception'}
                      />
                    </Col>
                  </Row>
                )}
              </>
            ) : null}
          </div>
        )}
      </Card>

      {/* 运行中的服务 */}
      <Card title={`运行中的服务 (${services.length})`} loading={servicesLoading}>
        {services.length === 0 ? (
          <Text type="secondary">暂无运行中的服务</Text>
        ) : (
          <Row gutter={[16, 16]}>
            {services.map(svc => (
              <Col span={12} key={svc.service_id}>
                <Card
                  size="small"
                  title={
                    <Space>
                      <Text strong>{svc.model_name}</Text>
                      <StatusTag status={svc.status} />
                    </Space>
                  }
                  actions={[
                    <Button
                      key="logs"
                      type="text"
                      icon={<FileTextOutlined />}
                      onClick={() => handleViewLogs(svc.service_id)}
                    >
                      日志
                    </Button>,
                    <Popconfirm
                      key="stop"
                      title="确定要停止此服务吗?"
                      onConfirm={() => handleStop(svc.service_id)}
                    >
                      <Button type="text" danger icon={<StopOutlined />}>停止</Button>
                    </Popconfirm>,
                  ]}
                >
                  <Row gutter={8}>
                    <Col span={12}><Text type="secondary">设备:</Text> {svc.device}</Col>
                    <Col span={12}><Text type="secondary">端口:</Text> {svc.port}</Col>
                    <Col span={12}><Text type="secondary">PID:</Text> {svc.pid}</Col>
                    <Col span={12}>
                      <Text type="secondary">运行:</Text>{' '}
                      {svc.uptime_seconds < 60
                        ? `${svc.uptime_seconds}秒`
                        : svc.uptime_seconds < 3600
                        ? `${Math.floor(svc.uptime_seconds / 60)}分`
                        : `${Math.floor(svc.uptime_seconds / 3600)}时${Math.floor((svc.uptime_seconds % 3600) / 60)}分`}
                    </Col>
                    <Col span={12}><Text type="secondary">CPU:</Text> {svc.cpu_percent.toFixed(1)}%</Col>
                    <Col span={12}><Text type="secondary">内存:</Text> {svc.memory_mb}MB</Col>
                  </Row>
                  <Divider style={{ margin: '8px 0' }} />
                  <Space>
                    <Text type="secondary">API:</Text>
                    <Text copyable={{ text: `http://localhost:${svc.port}/v1` }}>
                      http://localhost:{svc.port}/v1
                    </Text>
                  </Space>
                </Card>
              </Col>
            ))}
          </Row>
        )}
      </Card>

      {/* 日志弹窗 */}
      <Modal
        title={`服务日志 - ${logModal.serviceId}`}
        open={logModal.open}
        onCancel={() => setLogModal({ open: false, serviceId: '', logs: '' })}
        footer={null}
        width={800}
      >
        <pre style={{
          background: '#1e1e1e',
          color: '#d4d4d4',
          padding: 16,
          borderRadius: 8,
          maxHeight: 500,
          overflow: 'auto',
          fontSize: 12,
          whiteSpace: 'pre-wrap',
          wordBreak: 'break-all',
        }}>
          {logModal.logs || '暂无日志'}
        </pre>
      </Modal>
    </Space>
  );
}
