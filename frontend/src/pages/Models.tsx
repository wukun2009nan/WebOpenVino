import { useEffect, useState, useCallback } from 'react';
import { Table, Button, Tag, Space, Card, message, Typography, Popconfirm } from 'antd';
import { ReloadOutlined, PlayCircleOutlined, StopOutlined } from '@ant-design/icons';
import { useNavigate } from 'react-router-dom';
import { fetchModels, fetchServices, stopService } from '../api';
import type { ModelInfo, ServiceInfo } from '../types';

const { Text } = Typography;

export default function Models() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [services, setServices] = useState<ServiceInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [stoppingIds, setStoppingIds] = useState<Set<string>>(new Set());
  const navigate = useNavigate();

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [modelData, serviceData] = await Promise.all([
        fetchModels(),
        fetchServices(),
      ]);
      setModels(modelData);
      setServices(serviceData);
    } catch {
      message.error('加载数据失败');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
    const timer = setInterval(async () => {
      try {
        const svcData = await fetchServices();
        setServices(svcData);
      } catch { /* ignore */ }
    }, 5000);
    return () => clearInterval(timer);
  }, [loadData]);

  // 查找模型对应的运行中服务
  const findRunningService = (model: ModelInfo): ServiceInfo | undefined => {
    return services.find(
      s => s.model_name === model.name && (s.status === 'running' || s.status === 'starting')
    );
  };

  const handleStop = async (serviceId: string) => {
    setStoppingIds(prev => new Set(prev).add(serviceId));
    try {
      await stopService(serviceId);
      message.success('服务已停止');
      const svcData = await fetchServices();
      setServices(svcData);
    } catch {
      message.error('停止服务失败');
    } finally {
      setStoppingIds(prev => {
        const next = new Set(prev);
        next.delete(serviceId);
        return next;
      });
    }
  };

  const columns = [
    {
      title: '模型名称',
      dataIndex: 'name',
      key: 'name',
      render: (name: string) => <Text strong>{name}</Text>,
    },
    {
      title: '类型',
      dataIndex: 'type',
      key: 'type',
      render: (type: string) => (
        <Tag color={type === 'openvino' ? 'blue' : 'orange'}>
          {type === 'openvino' ? 'OpenVINO IR' : 'GGUF'}
        </Tag>
      ),
    },
    {
      title: '大小',
      dataIndex: 'size_mb',
      key: 'size_mb',
      render: (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`,
      sorter: (a: ModelInfo, b: ModelInfo) => a.size_mb - b.size_mb,
    },
    {
      title: '预估运行内存',
      dataIndex: 'estimated_runtime_memory_mb',
      key: 'estimated',
      render: (mb: number) => mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${mb} MB`,
    },
    {
      title: '推荐设备',
      dataIndex: 'recommended_devices',
      key: 'devices',
      render: (devices: string[]) => (
        <Space size={4} wrap>
          {devices.slice(0, 3).map(d => <Tag key={d}>{d}</Tag>)}
        </Space>
      ),
    },
    {
      title: 'Tokenizer',
      dataIndex: 'has_tokenizer',
      key: 'tokenizer',
      render: (has: boolean) => has ? <Tag color="green">有</Tag> : <Tag>无</Tag>,
    },
    {
      title: '操作',
      key: 'action',
      render: (_: any, record: ModelInfo) => {
        const runningSvc = findRunningService(record);
        if (runningSvc) {
          return (
            <Popconfirm
              title="确认停止该模型的服务？"
              onConfirm={() => handleStop(runningSvc.service_id)}
              okText="停止"
              cancelText="取消"
              okButtonProps={{ danger: true }}
            >
              <Button
                danger
                size="small"
                icon={<StopOutlined />}
                loading={stoppingIds.has(runningSvc.service_id)}
              >
                停止服务 (:{runningSvc.port})
              </Button>
            </Popconfirm>
          );
        }
        return (
          <Button
            type="primary"
            size="small"
            icon={<PlayCircleOutlined />}
            disabled={record.type === 'gguf'}
            onClick={() => navigate(`/services?model=${record.id}`)}
          >
            启动服务
          </Button>
        );
      },
    },
  ];

  return (
    <Card
      title={`本地模型 (${models.length})`}
      extra={
        <Button icon={<ReloadOutlined />} onClick={loadData} loading={loading}>
          刷新
        </Button>
      }
    >
      <Table
        dataSource={models}
        columns={columns}
        rowKey="id"
        loading={loading}
        pagination={false}
      />
    </Card>
  );
}
