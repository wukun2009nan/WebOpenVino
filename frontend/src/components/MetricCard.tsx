import { Card, Statistic } from 'antd';
import type { ReactNode } from 'react';

interface MetricCardProps {
  title: string;
  value: number | string;
  suffix?: string;
  prefix?: ReactNode;
  precision?: number;
  color?: string;
}

export function MetricCard({ title, value, suffix, prefix, precision, color }: MetricCardProps) {
  return (
    <Card size="small">
      <Statistic
        title={title}
        value={value}
        suffix={suffix}
        prefix={prefix}
        precision={precision}
        valueStyle={color ? { color } : undefined}
      />
    </Card>
  );
}
