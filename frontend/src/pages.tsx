import { lazy, Suspense, useState } from 'react'
import { Activity, ArrowRight, Boxes, ClipboardList, Cpu, Download, ScanLine, Search, Timer, TriangleAlert } from 'lucide-react'
import {
  classColors, classLabel, conditions, modelLabel, models, number, time, title, useResource,
  type Dashboard, type History, type ModelInfo, type Readiness,
} from './api'
import { Empty, ErrorBox, Heading, InspectionTable, Panel, Pending } from './components'

const DistributionChart = lazy(() => import('./DistributionChart'))

export function DashboardPage({ readiness, revision }: { readiness?: Readiness; revision: number }) {
  const { data, loading, error } = useResource<Dashboard>('/dashboard', revision)
  const distribution = data?.distribution.map((count, index) => ({ name: classLabel(index + 1), count, color: classColors[index] }))
  const metrics = [
    { icon: ClipboardList, title: 'Total inspections', value: data ? number(data.inspections) : '—', detail: 'Saved predictions', style: 'blue' },
    { icon: ScanLine, title: 'Defects detected', value: data ? number(data.with_defects) : '—', detail: 'Inspections with predicted defects', style: 'amber' },
    { icon: Timer, title: 'Average inference', value: data?.average_ms != null ? time(data.average_ms) : '—', detail: 'Measured patch inference time', style: 'purple' },
    { icon: Cpu, title: 'Default model', value: readiness?.ready ? 'Ready' : readiness ? 'Unavailable' : '—', detail: 'HR-DPGS-C · CPU', style: 'green' },
  ]
  return <div className="page-stack">
    <Heading title="Inspection overview" description="Monitor local inspection activity and start a new surface analysis."
      action={<a className="button primary" href="#/inspect"><ScanLine size={17} />New inspection</a>} />
    <section className="hero" aria-label="Quick inspection">
      <div className="hero-copy"><div className="eyebrow"><span className="status-dot" /> Industrial surface intelligence</div>
        <h2>Surface defect inspection</h2><p>Inspect steel surface images with HR-DPGS-C and review pixel-level segmentation across four defect classes.</p>
        <a className="button hero-button" href="#/inspect">Inspect a surface <ArrowRight size={17} /></a>
      </div>
      <div className="hero-art" aria-hidden="true">
        <div className="scope scope-a" /><div className="scope scope-b" /><div className="scope scope-c" />
        <div className="scope-plane"><div className="scope-cross" /><div className="scope-center" /></div>
      </div>
    </section>
    {error && <ErrorBox message={error} />}
    <div className="metric-grid">{metrics.map(metric => <section className="metric" key={metric.title}>
      <span className={'metric-icon ' + metric.style}><metric.icon size={19} /></span>
      <div className="metric-label">{metric.title}</div><strong>{metric.value}</strong><small>{metric.detail}</small>
    </section>)}</div>
    <div className="dashboard-grid">
      <Panel title="Recent inspections" description="The latest saved predictions from this workspace"
        action={<a className="text-link" href="#/history">View history <ArrowRight size={15} /></a>}>
        {loading && <Pending />}{data && (data.recent.length ? <InspectionTable rows={data.recent} compact /> :
          <Empty title="No inspections yet" description="Upload a surface image to see its results here."
            action={<a href="#/inspect" className="button secondary">Start an inspection <ArrowRight size={15} /></a>} />)}
      </Panel>
      <Panel title="Defect distribution" description="Predicted pixels by class across saved inspections">
        {loading && <Pending />}{distribution && (distribution.some(item => item.count > 0) ?
          <Suspense fallback={<Pending />}><DistributionChart distribution={distribution} /></Suspense>
          : <Empty icon={<Activity size={25} />} title="No defect pixels to chart"
            description="Class totals appear when saved inspections contain predicted defects." />)}
      </Panel>
    </div>
  </div>
}

export function HistoryPage({ revision }: { revision: number }) {
  const [search, setSearch] = useState('')
  const [model, setModel] = useState('')
  const [condition, setCondition] = useState('')
  const [classId, setClassId] = useState('')
  const [page, setPage] = useState(0)
  const filters = new URLSearchParams()
  if (search.trim()) filters.set('search', search.trim())
  if (model) filters.set('model', model)
  if (condition) filters.set('condition', condition)
  if (classId) filters.set('class_id', classId)
  const query = new URLSearchParams(filters)
  query.set('offset', String(page * 20))
  const { data, loading, error } = useResource<History>('/inspections?' + query.toString(), revision)
  return <div className="page-stack">
    <Heading title="Inspection history" description="Search and revisit the predictions saved on this machine."
      action={<a className="button secondary" href={'/api/inspections/export?' + filters.toString()}><Download size={16} />Export CSV</a>} />
    <Panel title="Saved inspections" description={data ? number(data.total) + ' matching results' : undefined}>
      <div className="filters">
        <label className="search-field"><Search size={17} /><input type="search" aria-label="Search by filename or ID"
          placeholder="Search by filename or ID" value={search} onChange={event => { setSearch(event.target.value); setPage(0) }} /></label>
        <select aria-label="Filter by model" value={model} onChange={event => { setModel(event.target.value); setPage(0) }}>
          <option value="">All models</option>{models.map(item => <option value={item} key={item}>{modelLabel[item]}</option>)}
        </select>
        <select aria-label="Filter by lighting" value={condition} onChange={event => { setCondition(event.target.value); setPage(0) }}>
          <option value="">All conditions</option>{conditions.map(item => <option value={item} key={item}>{title(item)}</option>)}
        </select>
        <select aria-label="Filter by detected class" value={classId} onChange={event => { setClassId(event.target.value); setPage(0) }}>
          <option value="">All classes</option>{[1, 2, 3, 4].map(item => <option value={item} key={item}>{classLabel(item)}</option>)}
        </select>
      </div>
      {loading && <Pending />}{error && <ErrorBox message={error} />}
      {data && (data.items.length ? <InspectionTable rows={data.items} /> : <Empty icon={<ClipboardList size={25} />}
        title="No matching inspections" description="Try changing the filters or run a new surface inspection." />)}
      {data && data.total > 20 && <div className="pagination">
        <span>{page * 20 + 1}–{Math.min((page + 1) * 20, data.total)} of {number(data.total)}</span>
        <button className="button secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
        <button className="button secondary" disabled={(page + 1) * 20 >= data.total} onClick={() => setPage(page + 1)}>Next</button>
      </div>}
    </Panel>
  </div>
}

export function Limitations() {
  return <div className="notice limits"><TriangleAlert size={18} /><div>
    <strong>Research limitations</strong>
    <ul><li>Micro-defect improvement is statistically inconclusive. The paired sample contained 26 unique micro-defect components.</li>
      <li>Thin-defect recall declined numerically. Real-world illumination invariance remains unverified.</li>
      <li>The evaluation used synthetic glare and checkpoint-specific thresholds. InspectAI is a research prototype and has no industrial inspection certification.</li></ul>
  </div></div>
}

export function ModelPage() {
  const { data, loading, error } = useResource<ModelInfo[]>('/models')
  const primary = data?.find(item => item.id === 'HR_DPGS_E3')
  return <div className="page-stack">
    <Heading title="Model information" description="Packaged checkpoint identities, operating thresholds, and architecture." />
    {loading && <Pending />}{error && <ErrorBox message={error} />}
    <Panel title="HR-DPGS-C architecture" description="High-Resolution Detail-Protected Glare Suppression Network"
      action={<span className="metric-icon blue"><Boxes size={20} /></span>}>
      <div className="padded">
        <div className="architecture">
          {['RGB input', 'EfficientNet-B3 U-Net', 'Detail-protected glare gate', 'Full-resolution detail fusion', 'Four class masks'].map(step => <div key={step}>{step}</div>)}
        </div>
        <p className="prose-text">The high-resolution branch adds a residual correction to the gated U-Net logits. The inference pipeline normalizes four overlapping patches, averages sigmoid probabilities across overlaps, and applies the checkpoint’s per-class thresholds.</p>
        {primary && <dl className="facts"><div><dt>Parameters</dt><dd>{number(primary.parameters)}</dd></div><div><dt>Checkpoint</dt><dd>{primary.file}</dd></div>
          <div><dt>SHA-256</dt><dd className="hash">{primary.sha256}</dd></div></dl>}
      </div>
    </Panel>
    {data && <Panel title="Checkpoint registry">
      <div className="table-scroll"><table><thead><tr><th>Model</th><th>Checkpoint</th><th>Parameters</th>
        {[1, 2, 3, 4].map(item => <th key={item}>{classLabel(item)}</th>)}</tr></thead><tbody>
        {data.map(item => <tr key={item.id}><td><strong>{modelLabel[item.id]}</strong></td>
          <td><details className="checkpoint-detail"><summary>{item.file}</summary><code>{item.sha256}</code></details></td>
          <td>{number(item.parameters)}</td>{item.thresholds.map((threshold, index) => <td key={index}>{threshold.toFixed(2)}</td>)}</tr>)}
      </tbody></table></div>
    </Panel>}
    <Panel title="Research findings" description="Locked Severstal test set">
      <div className="padded"><p className="prose-text">The high-resolution checkpoint improved aggregate Dice and reduced false-positive pixels under synthetic glare compared with Original C.</p>
        <a href="#/research" className="text-link">View recorded metrics and confidence intervals <ArrowRight size={16} /></a></div>
    </Panel>
    <Limitations />
  </div>
}
