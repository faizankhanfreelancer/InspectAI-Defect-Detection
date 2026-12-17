import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

export default function DistributionChart({ distribution }: {
  distribution: { name: string; count: number; color: string }[]
}) {
  return <div className="chart-area"><ResponsiveContainer width="100%" height={235}>
    <BarChart data={distribution} margin={{ left: 4, right: 6, top: 20, bottom: 0 }}>
      <CartesianGrid stroke="var(--line)" vertical={false} />
      <XAxis dataKey="name" tick={{ fill: 'var(--muted)', fontSize: 11 }} tickLine={false} axisLine={false} />
      <YAxis tick={{ fill: 'var(--muted)', fontSize: 11 }} tickLine={false} axisLine={false} />
      <Tooltip cursor={{ fill: 'var(--hover)' }} formatter={value => [Number(value).toLocaleString(), 'Pixels']}
        contentStyle={{ background: 'var(--panel)', border: '1px solid var(--line)', color: 'var(--text)' }} />
      <Bar dataKey="count" radius={[5, 5, 0, 0]} maxBarSize={36} isAnimationActive={false}>
        {distribution.map(item => <Cell key={item.name} fill={item.color} />)}
      </Bar>
    </BarChart>
  </ResponsiveContainer></div>
}
