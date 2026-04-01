import { Badge, Tag } from 'antd';

const statusConfig: Record<string, { color: string; text: string }> = {
  running: { color: 'green', text: '运行中' },
  starting: { color: 'gold', text: '启动中' },
  error: { color: 'red', text: '异常' },
  stopping: { color: 'orange', text: '停止中' },
};

export function StatusBadge({ status }: { status: string }) {
  const cfg = statusConfig[status] || { color: 'default', text: status };
  return <Badge color={cfg.color} text={cfg.text} />;
}

export function StatusTag({ status }: { status: string }) {
  const cfg = statusConfig[status] || { color: 'default', text: status };
  return <Tag color={cfg.color}>{cfg.text}</Tag>;
}
