import { useState } from 'react'
import { BookOpen, FlaskConical } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import {
  classLabel, conditions, modelLabel, models, number, percent, title, useResource,
  type Condition, type Model, type Research, type Row,
} from './api'
import { ErrorBox, Heading, Panel, Pending } from './components'
import { Limitations } from './pages'

const metrics = [
  ['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1_dice', 'F1 / Dice'],
  ['iou', 'IoU'], ['micro_recall', 'Micro-defect recall'], ['thin_recall', 'Thin-defect recall'],
  ['new_FP_reduction_pct', 'New glare FP reduction'], ['total_FP_reduction_pct', 'Total glare FP reduction'],
]
const colors = ['#6392ff', '#a9b7cd', '#45cbaa', '#e5ad5c']
const numeric = (row: Row, key: string) => Number(row[key])

function Intervals({ rows, component = false }: { rows: Row[]; component?: boolean }) {
  const change = component ? 'change_pp' : 'observed_change'
  return <div className="table-scroll"><table><thead><tr>
    <th>Metric</th>{component && <th>Unique components</th>}<th>Observed change</th><th>95% interval</th>
  </tr></thead><tbody>{rows.map(row => {
    const unit = !component && row.change_unit === 'relative reduction %' ? '%' : ' pp'
    return <tr key={String(row.metric)}><td>{String(row.metric).replaceAll('_', ' ')}</td>
      {component && <td>{number(numeric(row, 'unique_components'))}</td>}
      <td>{numeric(row, change).toFixed(2) + unit}</td><td>{numeric(row, 'CI_95_lower').toFixed(2)} to {numeric(row, 'CI_95_upper').toFixed(2)}{unit}</td></tr>
  })}</tbody></table></div>
}

export function ResearchPage() {
  const { data, loading, error } = useResource<Research>('/research')
  const [metric, setMetric] = useState('f1_dice')
  const [model, setModel] = useState<Model>('HR_DPGS_E3')
  const [condition, setCondition] = useState<Condition>('clean')
  const [classId, setClassId] = useState(1)
  const hr = data?.models.find(row => row.model === 'HR_DPGS_E3')
  const matrix = data?.confusion.find(row => row.model === model && row.condition === condition && row.class === classId)
  const lighting = data && conditions.map(item => {
    const values = data.illumination.filter(row => row.condition === item)
    return { condition: title(item), ...Object.fromEntries(values.map(row => [String(row.model), Number(row[metric])])) }
  })

  return <div className="page-stack">
    <Heading title="Research analytics" description="Recorded evaluation of the four packaged checkpoints on the locked Severstal test split." />
    <div className="notice"><FlaskConical size={18} />Offline research metrics · 1,887 test images · Four lighting conditions</div>
    {loading && <Pending />}{error && <ErrorBox message={error} />}
    {data && hr && <>
      <div className="metric-grid">{[['f1_dice', 'HR-DPGS-C F1 / Dice'], ['iou', 'Intersection over union'],
        ['precision', 'Precision'], ['micro_recall', 'Micro-defect recall']].map(([key, label]) =>
        <div className="metric" key={key}><span className="metric-icon blue"><BookOpen size={18} /></span>
          <div className="metric-label">{label}</div><strong>{percent(numeric(hr, key), 4)}</strong><small>Locked test evaluation</small></div>)}</div>
      <Panel title="Model performance" description="Recorded percentages at each model’s calibrated thresholds. Glare reductions are relative to Original C.">
        <div className="table-scroll"><table><thead><tr><th>Metric</th>{data.models.map(row => <th key={String(row.model)}>{modelLabel[row.model as Model]}</th>)}</tr></thead>
          <tbody>{metrics.map(([key, label]) => <tr key={key}><td>{label}</td>{data.models.map(row =>
            <td key={String(row.model)} className={row.model === 'HR_DPGS_E3' ? 'highlight numeric' : 'numeric'}>{percent(numeric(row, key), 4)}</td>)}</tr>)}</tbody>
        </table></div>
      </Panel>
      <Panel title="Illumination performance" description="Compare recorded pixel metrics across clean and synthetic glare conditions."
        action={<select aria-label="Illumination chart metric" value={metric} onChange={event => setMetric(event.target.value)}>
          {metrics.slice(0, 5).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
        </select>}>
        <div className="chart-area"><ResponsiveContainer width="100%" height={285}>
          <LineChart data={lighting} margin={{ top: 12, right: 22, bottom: 2, left: 0 }}>
            <CartesianGrid stroke="var(--line)" vertical={false} />
            <XAxis dataKey="condition" tick={{ fill: 'var(--muted)', fontSize: 12 }} />
            <YAxis domain={['auto', 'auto']} tick={{ fill: 'var(--muted)', fontSize: 12 }} unit="%" />
            <Tooltip formatter={(value, name) => [percent(Number(value)), modelLabel[name as Model] || String(name)]}
              contentStyle={{ background: 'var(--panel)', border: '1px solid var(--line)' }} />
            <Legend formatter={value => modelLabel[value as Model]} />
            {models.map((item, index) => <Line key={item} type="linear" dataKey={item} stroke={colors[index]}
              strokeWidth={item === 'HR_DPGS_E3' ? 3 : 2} dot={{ r: 4 }} isAnimationActive={false} />)}
          </LineChart>
        </ResponsiveContainer></div>
      </Panel>
      <div className="comparison-grid">
        <Panel title="Pixel confidence intervals" description="HR-DPGS E3 versus Original C · Paired group bootstrap">
          <Intervals rows={data.pixel_intervals} />
        </Panel>
        <Panel title="Component confidence intervals" description="Recall changes · Percentage points">
          <Intervals rows={data.component_intervals} component />
        </Panel>
      </div>
      <Panel title="Confusion matrix" description="Pixel counts for one model, lighting condition, and class.">
        <div className="filters">
          <select aria-label="Confusion matrix model" value={model} onChange={event => setModel(event.target.value as Model)}>
            {models.map(item => <option key={item} value={item}>{modelLabel[item]}</option>)}</select>
          <select aria-label="Confusion matrix condition" value={condition} onChange={event => setCondition(event.target.value as Condition)}>
            {conditions.map(item => <option key={item} value={item}>{title(item)}</option>)}</select>
          <select aria-label="Confusion matrix class" value={classId} onChange={event => setClassId(Number(event.target.value))}>
            {[1, 2, 3, 4].map(item => <option key={item} value={item}>{classLabel(item)}</option>)}</select>
        </div>
        {matrix && <div className="table-scroll"><table className="matrix"><thead><tr><th>Actual vs predicted</th><th>Defect</th><th>Background</th></tr></thead>
          <tbody><tr><th>Actual defect</th><td className="positive">{number(numeric(matrix, 'TP'))}<small>True positive</small></td>
            <td>{number(numeric(matrix, 'FN'))}<small>False negative</small></td></tr>
          <tr><th>Actual background</th><td>{number(numeric(matrix, 'FP'))}<small>False positive</small></td>
            <td className="positive">{number(numeric(matrix, 'TN'))}<small>True negative</small></td></tr></tbody>
        </table></div>}
      </Panel>
      <Limitations />
    </>}
  </div>
}
