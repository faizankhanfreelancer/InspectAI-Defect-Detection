import type { ReactNode } from 'react'
import { AlertCircle, ArrowRight, Clock3, FileImage, LoaderCircle, ScanLine } from 'lucide-react'
import { classColors, classLabel, date, modelLabel, percent, time, title, type Summary } from './api'

export function Heading({ title: name, description, action }: { title: string; description: string; action?: ReactNode }) {
  return <div className="page-heading"><div><h1>{name}</h1><p>{description}</p></div>{action}</div>
}

export function Panel({ title, description, action, children, className = '' }: {
  title: string; description?: string; action?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={'panel ' + className}>
    <header className="panel-header"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</header>
    {children}
  </section>
}

export function ErrorBox({ message }: { message: string }) {
  return <div className="error-box" role="alert"><AlertCircle size={17} />{message}</div>
}

export function Pending({ label = 'Loading…' }: { label?: string }) {
  return <div className="pending" role="status"><LoaderCircle className="spinner" size={19} />{label}</div>
}

export function Empty({ title, description, action, icon }: { title: string; description: string; action?: ReactNode; icon?: ReactNode }) {
  return <div className="empty"><div className="empty-icon">{icon || <ScanLine size={25} />}</div>
    <h3>{title}</h3><p>{description}</p>{action}</div>
}

export function ClassPill({ id }: { id: number }) {
  return <span className="class-pill"><i style={{ background: classColors[id - 1] }} />{classLabel(id)}</span>
}

export function InspectionTable({ rows, compact = false }: { rows: Summary[]; compact?: boolean }) {
  return <div className="table-scroll"><table><thead><tr>
    <th>Image</th><th>Model</th>{!compact && <th>Lighting</th>}<th>Detected classes</th>
    {!compact && <th>Surface area</th>}<th>{compact ? 'Time' : 'Inference'}</th><th><span className="sr-only">View result</span></th>
  </tr></thead><tbody>
    {rows.map(row => <tr key={row.id}>
      <td><div className="file-cell"><span className="file-icon"><FileImage size={16} /></span><div>
        <strong title={row.filename}>{row.filename}</strong><small>{date(row.created_at)}</small>
      </div></div></td>
      <td>{modelLabel[row.model]}</td>{!compact && <td>{title(row.condition)}</td>}
      <td><div className="badge-row">{row.classes.some(item => item.pixels > 0)
        ? row.classes.filter(item => item.pixels > 0).map(item => <ClassPill key={item.class_id} id={item.class_id} />)
        : <span className="muted">None predicted</span>}</div></td>
      {!compact && <td className="numeric">{percent(row.affected_percent)}</td>}
      <td><span className="inline-icon numeric"><Clock3 size={13} />{time(row.inference_ms)}</span></td>
      <td><a href={'#/history/' + row.id} className="icon-button" aria-label={'Open ' + row.filename}><ArrowRight size={16} /></a></td>
    </tr>)}
  </tbody></table></div>
}
