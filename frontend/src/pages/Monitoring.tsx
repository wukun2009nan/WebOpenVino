import { useEffect, useState } from 'react';
import { Row, Col, Card, Progress, Table, Space, Typography, Badge } from 'antd';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { useWebSocket } from '../hooks/useWebSocket';

const { Text } = Typography;

const MAX_POINTS = 60;

interface ChartPoint {
  time: string;
  cpu: number;
  memory: number;
}

export default function Monitoring() {
  const { metrics, connected } = useWebSocket('/ws/metrics');
  const [history, setHistory] = useState<ChartPoint[]>([]);

  useEffect(() => {
    if (!metrics) return;
    const now = new Date(metrics.timestamp);
    const timeStr = `${now.getMinutes().toString().padStart(2, '0')}:${now.getSeconds().toString().padStart(2, '0')}`;
    setHistory(prev => {
      const next = [...prev, { time: timeStr, cpu: metrics.cpu.percent, memory: metrics.memory.percent }];
      return next.slice(-MAX_POINTS);
    });
  }, [metrics]);

  const cpuPercent = metrics?.cpu.percent ?? 0;
  const memPercent = metrics?.memory.percent ?? 0;
  const memUsed = metrics?.memory.used_mb ?? 0;
  const memTotal = metrics?.memory.total_mb ?? 1;
  const gpuVramTotal = metrics?.gpu?.vram_total_mb;
  const gpuVramUsed = metrics?.gpu?.vram_used_mb ?? 0;
  const gpuPercent = gpuVramTotal ? Math.round((gpuVramUsed / gpuVramTotal) * 100) : 0;

  const serviceColumns = [
    { title: 'PID', dataIndex: 'pid', key: 'pid', width: 80 },
    { title: '模型', dataIndex: 'model_name', key: 'model_name' },
    { title: '设备', dataIndex: 'device', key: 'device', width: 140 },
    {
      title: 'CPU %', dataIndex: 'cpu_percent', key: 'cpu',
      render: (v: number) => `${v.toFixed(1)}%`, width: 80,
    },
    {
      title: '内存', dataIndex: 'memory_mb', key: 'mem',
      render: (v: number) => `${v} MB`, width: 100,
    },
    {
      title: '状态', dataIndex: 'status', key: 'status', width: 80,
      render: (s: string) => (
        <Badge color={s === 'running' ? 'green' : s === 'starting' ? 'gold' : 'red'} text={s} />
      ),
    },
  ];

  const getProgressColor = (percent: number) => {
    if (percent > 80) return '#f5222d';
    if (percent > 60) return '#faad14';
    return '#1890ff';
  };

  return (
    <Space direction="vertical" size="middle" style={{ width: '100%' }}>
      {/* 连接状态 */}
      <div>
        <Badge status={connected ? 'success' : 'error'} />
        <Text type="secondary" style={{ marginLeft: 4 }}>
          {connected ? '实时监控已连接' : '连接中...'}
        </Text>
      </div>

      {/* 环形进度图 */}
      <Row gutter={16}>
        <Col span={8}>
          <Card size="small" title="CPU 使用率">
            <div style={{ textAlign: 'center' }}>
              <Progress
                type="dashboard"
                percent={Math.round(cpuPercent)}
                strokeColor={getProgressColor(cpuPercent)}
                format={p => `${p}%`}
              />
              <div><Text type="secondary">{metrics?.cpu.cores ?? 0} 核 / {metrics?.cpu.freq_mhz ?? 0} MHz</Text></div>
            </div>
          </Card>
        </Col>
        <Col span={8}>
          <Card size="small" title="内存使用率">
            <div style={{ textAlign: 'center' }}>
              <Progress
                type="dashboard"
                percent={Math.round(memPercent)}
                strokeColor={getProgressColor(memPercent)}
                format={p => `${p}%`}
              />
              <div>
                <Text type="secondary">
                  {(memUsed / 1024).toFixed(1)} GB / {(memTotal / 1024).toFixed(1)} GB
                </Text>
              </div>
            </div>
          </Card>
        </Col>
        <Col span={8}>
          <Card size="small" title="GPU 显存">
            <div style={{ textAlign: 'center' }}>
              {gpuVramTotal ? (
                <>
                  <Progress
                    type="dashboard"
                    percent={gpuPercent}
                    strokeColor={getProgressColor(gpuPercent)}
                    format={p => `${p}%`}
                  />
                  <div>
                    <Text type="secondary">
                      {(gpuVramUsed / 1024).toFixed(1)} GB / {(gpuVramTotal / 1024).toFixed(1)} GB
                    </Text>
                  </div>
                </>
              ) : (
                <div style={{ padding: 20 }}>
                  <Text type="secondary">GPU 显存信息不可用</Text>
                </div>
              )}
            </div>
          </Card>
        </Col>
      </Row>

      {/* 趋势图 */}
      <Row gutter={16}>
        <Col span={12}>
          <Card size="small" title="CPU 使用率趋势">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="cpu" stroke="#1890ff" dot={false} strokeWidth={2} name="CPU %" />
              </LineChart>
            </ResponsiveContainer>
          </Card>
        </Col>
        <Col span={12}>
          <Card size="small" title="内存使用率趋势">
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Line type="monotone" dataKey="memory" stroke="#52c41a" dot={false} strokeWidth={2} name="内存 %" />
              </LineChart>
            </ResponsiveContainer>
          </Card>
        </Col>
      </Row>

      {/* 服务进程表格 */}
      <Card size="small" title="服务进程">
        <Table
          dataSource={metrics?.services ?? []}
          columns={serviceColumns}
          rowKey="service_id"
          pagination={false}
          size="small"
          locale={{ emptyText: '暂无运行中的服务进程' }}
        />
      </Card>
    </Space>
  );
}
