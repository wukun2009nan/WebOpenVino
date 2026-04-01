import { useEffect, useState } from 'react';
import { Row, Col, Card, Table, Button, Space, message } from 'antd';
import {
  AppstoreOutlined,
  CloudServerOutlined,
  DashboardOutlined,
  DatabaseOutlined,
  PlusOutlined,
} from '@ant-design/icons';
import { useNavigate } from 'react-router-dom';
import { MetricCard } from '../components/MetricCard';
import { StatusTag } from '../components/StatusBadge';
import { fetchModels, fetchServices, fetchMetrics, stopService } from '../api';
import type { ModelInfo, ServiceInfo, SystemMetrics } from '../types';

export default function Dashboard() {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [services, setServices] = useState<ServiceInfo[]>([]);
  const [metrics, setMetrics] = useState<SystemMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const navigate = useNavigate();

  const loadData = async () => {
    try {
      const [m, s, met] = await Promise.all([fetchModels(), fetchServices(), fetchMetrics()]);
      setModels(m);
      setServices(s);
      setMetrics(met);
    } catch (e: any) {
      message.error('加载数据失败: ' + (e.message || '网络错误'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    const timer = setInterval(loadData, 5000);
    return () => clearInterval(timer);
  }, []);

  const runningCount = services.filter(s => s.status === 'running').length;

  const handleStop = async (serviceId: string) => {
    try {
      await stopService(serviceId);
      message.success('服务已停止');
      loadData();
    } catch (e: any) {
      message.error('停止失败: ' + (e.response?.data?.detail || e.message));
    }
  };

  const columns = [
    { title: '模型', dataIndex: 'model_name', key: 'model_name' },
    { title: '设备', dataIndex: 'device', key: 'device' },
    { title: '端口', dataIndex: 'port', key: 'port' },
    {
      title: '状态', dataIndex: 'status', key: 'status',
      render: (status: string) => <StatusTag status={status} />,
    },
    {
      title: '运行时长', dataIndex: 'uptime_seconds', key: 'uptime',
      render: (s: number) => {
        if (s < 60) return `${s}秒`;
        if (s < 3600) return `${Math.floor(s / 60)}分${s % 60}秒`;
        return `${Math.floor(s / 3600)}时${Math.floor((s % 3600) / 60)}分`;
      },
    },
    {
      title: '操作', key: 'action',
      render: (_: any, record: ServiceInfo) => (
        <Button size="small" danger onClick={() => handleStop(record.service_id)}>
          停止
        </Button>
      ),
    },
  ];

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      <Row gutter={16}>
        <Col span={6}>
          <MetricCard
            title="本地模型"
            value={models.length}
            suffix="个"
            prefix={<AppstoreOutlined />}
          />
        </Col>
        <Col span={6}>
          <MetricCard
            title="运行中服务"
            value={runningCount}
            suffix="个"
            prefix={<CloudServerOutlined />}
            color={runningCount > 0 ? '#52c41a' : undefined}
          />
        </Col>
        <Col span={6}>
          <MetricCard
            title="CPU 使用率"
            value={metrics?.cpu.percent ?? 0}
            suffix="%"
            prefix={<DashboardOutlined />}
            precision={1}
            color={(metrics?.cpu.percent ?? 0) > 80 ? '#f5222d' : undefined}
          />
        </Col>
        <Col span={6}>
          <MetricCard
            title="内存使用率"
            value={metrics?.memory.percent ?? 0}
            suffix="%"
            prefix={<DatabaseOutlined />}
            precision={1}
            color={(metrics?.memory.percent ?? 0) > 80 ? '#f5222d' : undefined}
          />
        </Col>
      </Row>

      <Card
        title="运行中的服务"
        extra={
          <Button type="primary" icon={<PlusOutlined />} onClick={() => navigate('/services')}>
            新建服务
          </Button>
        }
      >
        <Table
          dataSource={services}
          columns={columns}
          rowKey="service_id"
          loading={loading}
          pagination={false}
          locale={{ emptyText: '暂无运行中的服务' }}
        />
      </Card>
    </Space>
  );
}
