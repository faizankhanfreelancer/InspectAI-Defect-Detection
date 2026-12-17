import { useEffect, useRef, useState, type DragEvent, type FormEvent, type ReactNode } from 'react'
import { ArrowLeft, ArrowUpRight, Boxes, Download, FileImage, Layers, ScanLine, UploadCloud, X, ZoomIn } from 'lucide-react'
import {
  artifact, classColors, classLabel, conditions, date, inspectionPath, modelLabel, models, number, percent,
  inspectionProgress, previewImage, runInspection, time, title, useResource,
  type Condition, type ImageInfo, type ImagePreview, type Inspection, type Model, type Progress,
} from './api'
import { ClassPill, Empty, ErrorBox, Heading, Panel, Pending } from './components'

type Mode = 'inspect' | 'compare' | 'lab'
const copy = {
  inspect: { title: 'Surface inspection', description: 'Upload a surface image and review pixel-level predictions at its original resolution.', action: 'Run inspection' },
  compare: { title: 'Model comparison', description: 'Run trained checkpoints on the same image and compare their predicted areas and execution times.', action: 'Compare models' },
  lab: { title: 'Illumination lab', description: 'Apply reproducible synthetic glare and inspect how the same model responds across conditions.', action: 'Run lighting comparison' },
}

const mib = 1024 * 1024
const adaptiveNote = 'Experimental adaptive inference. Prediction accuracy outside the validated Severstal dataset and image geometry has not been established.'
const frameNote = 'Only the first frame or page is inspected.'
const formatSize = (bytes: number) => bytes >= mib ? (bytes / mib).toFixed(1) + ' MB' : Math.max(1, Math.round(bytes / 1024)) + ' KB'
const imageDescription = (info: ImageInfo) =>
  [number(info.width) + ' × ' + number(info.height) + ' px', info.format, formatSize(info.size_bytes)].join(' · ')

function Upload({ file, preview, onFile, busy, uploadLimit }: {
  file?: File; preview?: ImagePreview; onFile: (file?: File) => void; busy: boolean; uploadLimit: number
}) {
  const input = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  function drop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setDragging(false)
    if (!busy) onFile(event.dataTransfer.files[0])
  }
  return <div className="padded">
    <input ref={input} type="file" accept=".jpeg,.jpg,.png,.webp,.bmp,.tif,.tiff,.gif,.heic,.heif" className="sr-only"
      tabIndex={-1} aria-label="Surface image file" disabled={busy}
      onChange={event => { onFile(event.target.files?.[0]); event.target.value = '' }} />
    <div className={'drop-zone ' + (dragging ? 'dragging' : '')} onDrop={drop}
      onDragOver={event => { event.preventDefault(); if (!busy) setDragging(true) }} onDragLeave={() => setDragging(false)}>
      {file && preview ? <div className="upload-preview">
        <img src={preview.thumbnail} alt="Selected surface, oriented for inspection" />
        <div><span className="inline-icon"><FileImage size={17} /><strong>{file.name}</strong></span>
          <span className="muted">{imageDescription(preview.image)}</span>
          <button type="button" className="button secondary" onClick={() => input.current?.click()} disabled={busy}>Replace</button>
          <button type="button" className="icon-button" onClick={() => onFile()} disabled={busy} aria-label="Remove image"><X size={17} /></button>
        </div>
      </div> : <button type="button" className="drop-button" onClick={() => input.current?.click()} disabled={busy}>
        <span className="empty-icon"><UploadCloud size={25} /></span>
        <strong>Drop an image here, or browse files</strong>
        <span>JPEG/JPG, PNG, WebP, BMP, TIFF, GIF, HEIC, HEIF</span>
        <span>Flexible dimensions · Up to {uploadLimit / mib} MB</span>
      </button>}
    </div>
  </div>
}

export function InspectionPage({ mode, ready, uploadLimit = 50 * mib, changed }: {
  mode: Mode; ready: boolean; uploadLimit?: number; changed: () => void
}) {
  const [file, setFile] = useState<File>()
  const [preview, setPreview] = useState<ImagePreview>()
  const [selected, setSelected] = useState<Model[]>(mode === 'compare' ? ['Original_C', 'HR_DPGS_E3'] : ['HR_DPGS_E3'])
  const [lighting, setLighting] = useState<Condition[]>(mode === 'lab' ? ['clean', 'mild', 'moderate', 'severe'] : ['clean'])
  const [results, setResults] = useState<Inspection[]>([])
  const [error, setError] = useState('')
  const [checking, setChecking] = useState(false)
  const [busy, setBusy] = useState(false)
  const [progressId, setProgressId] = useState('')
  const [progress, setProgress] = useState<Progress>()
  const decoding = useRef<AbortController | undefined>(undefined)

  useEffect(() => () => decoding.current?.abort(), [])
  useEffect(() => {
    if (!progressId) return
    const controller = new AbortController()
    let timer: number
    async function poll() {
      try {
        const update = await inspectionProgress(progressId, controller.signal)
        if (update && !controller.signal.aborted) setProgress(update)
      } catch {
        // Status polling is optional. The inspection request reports its own errors.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(poll, 400)
    }
    void poll()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [progressId])

  async function validate(candidate?: File) {
    decoding.current?.abort()
    const controller = new AbortController()
    decoding.current = controller
    setError('')
    setResults([])
    setFile(undefined)
    setPreview(undefined)
    setChecking(!!candidate)
    if (!candidate) return
    try {
      if (candidate.size > uploadLimit) throw new Error('Choose an image up to ' + uploadLimit / mib + ' MB.')
      const result = await previewImage(candidate, controller.signal)
      if (!controller.signal.aborted) {
        setFile(candidate)
        setPreview(result)
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError((failure as Error).message)
    } finally {
      if (!controller.signal.aborted) setChecking(false)
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault()
    if (!file || busy || !ready) return
    setResults([])
    setError('')
    setBusy(true)
    const id = crypto.randomUUID()
    setProgress(undefined)
    setProgressId(id)
    try {
      const response = await runInspection(file, selected, lighting, id)
      setResults(response)
      changed()
    } catch (failure) {
      setError((failure as Error).message)
    } finally {
      setProgressId('')
      setBusy(false)
    }
  }

  return <div className="page-stack">
    <Heading title={copy[mode].title} description={copy[mode].description} />
    {mode === 'lab' && <div className="notice"><Layers size={17} />Lighting changes are synthetic. Their results do not establish performance under real lighting.</div>}
    <form onSubmit={submit} className="workspace-grid">
      <Panel title="Surface image" description="Inspect at the uploaded image’s resolution">
        <Upload file={file} preview={preview} onFile={validate} busy={busy || checking} uploadLimit={uploadLimit} />
        {checking && <Pending label="Uploading and decoding preview…" />}
        {preview && <div className="upload-notes">
          <p className="muted">{preview.image.inference_mode === 'native' ? 'Native Severstal geometry · released inference pipeline' : adaptiveNote}</p>
          {preview.image.first_frame_only && <p className="muted">{frameNote}</p>}
        </div>}
      </Panel>
      <Panel title={mode === 'compare' ? 'Checkpoints' : 'Inspection settings'} description={mode === 'compare' ? 'Choose at least two models' : 'Local CPU inference'}>
        <div className="settings-form">
          {mode === 'compare' ? <div className="choices">
            {models.map(model => <label key={model}><input type="checkbox" checked={selected.includes(model)}
              disabled={busy} onChange={() => setSelected(list => list.includes(model) ? list.filter(value => value !== model) : [...list, model])} />{modelLabel[model]}</label>)}
          </div> : <label className="field">Model<select aria-label="Model" value={selected[0]} disabled={busy}
            onChange={event => setSelected([event.target.value as Model])}>
            {models.map(model => <option key={model} value={model}>{modelLabel[model]}</option>)}
          </select></label>}
          {mode === 'lab' && <fieldset className="choices"><legend>Synthetic conditions</legend>
            {conditions.map(condition => <label key={condition}><input type="checkbox" checked={lighting.includes(condition)}
              disabled={busy} onChange={() => setLighting(list => list.includes(condition) ? list.filter(value => value !== condition) : [...list, condition])} />
              {title(condition)}</label>)}
          </fieldset>}
          <button className="button primary" disabled={busy || checking || !file || !ready || selected.length < (mode === 'compare' ? 2 : 1) || !lighting.length}>
            <ScanLine size={17} />{busy ? 'Processing…' : copy[mode].action}
          </button>
          {!ready && <p className="muted">Waiting for the local model to become ready.</p>}
        </div>
      </Panel>
    </form>
    {error && <ErrorBox message={error} />}
    {busy && <Panel title="Running inference"><div className="inspection-progress" role="status">
      <progress aria-label="Inspection progress" max={progress?.total || 1} value={progress?.total ? progress.done : undefined} />
      <span>{progress?.phase === 'finalizing' ? 'Saving masks and inspection artifacts…' : progress?.total
        ? number(progress.done) + ' of ' + number(progress.total) + ' patches processed'
        : progress?.phase === 'decoding' ? 'Decoding image…' : 'Uploading image…'}</span>
    </div></Panel>}
    {!results.length && !busy && <Panel title="Inspection results"><Empty title="Waiting for an image"
      description="Results will appear here after an inspection finishes." /></Panel>}
    {results.length > 1 && <Panel title={mode === 'lab' ? 'Condition results' : 'Prediction summary'} description="Masks and areas are predictions for this upload.">
      <div className="table-scroll"><table><thead><tr><th>Model</th><th>Condition</th><th>Predicted pixels</th><th>Surface area</th><th>CPU inference</th></tr></thead>
        <tbody>{results.map(result => <tr key={result.id}><td>{modelLabel[result.model]}</td><td>{title(result.condition)}</td>
          <td>{number(result.defect_pixels)}</td><td>{percent(result.affected_percent)}</td><td>{time(result.inference_ms)}</td></tr>)}</tbody>
      </table></div>
    </Panel>}
    {!!results.length && <div className={results.length > 1 ? 'comparison-grid' : ''}>
      {results.map(result => <ResultView key={result.id} result={result} compact={results.length > 1} />)}
    </div>}
  </div>
}

function ImagePane({ label, width, height, zoom, children }: {
  label: string; width: number; height: number; zoom: string; children: ReactNode
}) {
  const drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  const displayWidth = zoom === 'fit' ? 'min(100%, ' + (380 * width / height) + 'px)' : (width * Number(zoom)) + 'px'
  return <div className="image-pane">
    <div className="image-label">{label}</div>
    <div className="image-scroll" tabIndex={0} aria-label={label + ' viewer. Scroll or drag to pan when zoomed.'}
      onPointerDown={event => {
        const viewport = event.currentTarget
        if (event.pointerType !== 'mouse' || event.button !== 0 ||
          (viewport.scrollWidth <= viewport.clientWidth && viewport.scrollHeight <= viewport.clientHeight)) return
        drag.current = { x: event.clientX, y: event.clientY, left: viewport.scrollLeft, top: viewport.scrollTop }
        viewport.setPointerCapture(event.pointerId)
        event.preventDefault()
      }}
      onPointerMove={event => {
        if (!drag.current) return
        event.currentTarget.scrollLeft = drag.current.left + drag.current.x - event.clientX
        event.currentTarget.scrollTop = drag.current.top + drag.current.y - event.clientY
      }}
      onLostPointerCapture={() => { drag.current = null }}
    >
      <div className="segmented-image" style={{ width: displayWidth, aspectRatio: width + ' / ' + height }}>{children}</div>
    </div>
  </div>
}

export function ResultView({ result, compact = false }: { result: Inspection; compact?: boolean }) {
  const [opacity, setOpacity] = useState(55)
  const [zoom, setZoom] = useState('fit')
  const [visible, setVisible] = useState([1, 2, 3, 4])
  const [boxes, setBoxes] = useState(false)
  const [visibleRows, setVisibleRows] = useState(10)
  const regions = result.components.filter(component => visible.includes(component.class_id))
  const illuminated = result.condition !== 'clean'
  const info = result.image
  const width = info?.width ?? 1600
  const height = info?.height ?? 256
  const componentCount = result.classes.reduce((count, item) => count + item.components, 0)

  return <Panel title={modelLabel[result.model] + (illuminated ? ' · ' + title(result.condition) + ' glare' : '')}
    description={result.filename + ' · ' + (info ? imageDescription(info) + ' · ' : '') + date(result.created_at)}
    action={<a className="button secondary" href={inspectionPath(result.id) + '/export'}><Download size={16} /><span>Export</span></a>}>
    <div className="result-content">
      {info?.inference_mode === 'adaptive' && <div className="notice">{adaptiveNote}</div>}
      {info?.inference_mode !== 'adaptive' && <p className="muted result-note">Native Severstal geometry · released inference pipeline</p>}
      {info?.first_frame_only && <p className="muted result-note">{frameNote}</p>}
      <div className="result-totals">
        <div><small>Predicted pixels</small><strong>{number(result.defect_pixels)}</strong></div>
        <div><small>Affected surface</small><strong>{percent(result.affected_percent)}</strong></div>
        <div><small>CPU inference</small><strong>{time(result.inference_ms)}</strong></div>
      </div>
      <div className="viewer-controls">
        <label className="inline-icon"><ZoomIn size={16} /> Zoom
          <select value={zoom} onChange={event => setZoom(event.target.value)}>
            <option value="fit">Fit</option><option value="1">100% · original pixels</option>
            <option value="2">200%</option><option value="4">400%</option>
          </select>
        </label>
        <label className="inline-icon">Opacity<input aria-label="Overlay opacity" type="range" min="0" max="100" value={opacity}
          onChange={event => setOpacity(Number(event.target.value))} /><span className="numeric">{opacity}%</span></label>
        <label className="inline-icon"><input type="checkbox" checked={boxes} onChange={event => setBoxes(event.target.checked)} />Boxes</label>
      </div>
      <div className={'image-comparison ' + (compact ? 'image-stacked' : '')}>
        <ImagePane label="Original image" width={width} height={height} zoom={zoom}>
          <img draggable={false} src={artifact(result.id, 'original')} alt="Original uploaded surface" />
        </ImagePane>
        {illuminated && <ImagePane label="Synthetic glare input" width={width} height={height} zoom={zoom}>
          <img draggable={false} src={artifact(result.id, 'input')} alt="Surface with synthetic glare applied" />
        </ImagePane>}
        <ImagePane label="Prediction overlay" width={width} height={height} zoom={zoom}>
            <img draggable={false} src={artifact(result.id, 'input')} alt="Surface with predicted defect masks layered above it" />
            {visible.map(id => <div key={id} className="mask-layer" aria-hidden="true"
              style={{ backgroundColor: classColors[id - 1], opacity: opacity / 100,
                maskImage: 'url("' + artifact(result.id, 'mask-' + id) + '")' }} />)}
            {boxes && regions.slice(0, 100).map((box, index) => <div key={index} className="region-box" aria-hidden="true"
              style={{ borderColor: classColors[box.class_id - 1], left: (100 * box.x / width) + '%', top: (100 * box.y / height) + '%',
                width: (100 * box.width / width) + '%', height: (100 * box.height / height) + '%' }} />)}
        </ImagePane>
      </div>
      <div className="mask-grid">
        {result.classes.map(item => <div className="mask-option" key={item.class_id}>
          <button type="button" className="mask-toggle" aria-pressed={visible.includes(item.class_id)} onClick={() => setVisible(values =>
            values.includes(item.class_id) ? values.filter(id => id !== item.class_id) : [...values, item.class_id].sort())}>
            <ClassPill id={item.class_id} /><span>{number(item.pixels)} px</span>
          </button>
          <a href={artifact(result.id, 'mask-' + item.class_id, true)} className="icon-button" aria-label={'Download ' + classLabel(item.class_id) + ' mask'}><Download size={14} /></a>
        </div>)}
      </div>
      <div className="file-actions">
        <a className="text-link" href={artifact(result.id, 'overlay', true)}><Download size={15} />Overlay PNG</a>
        <a className="text-link" href={artifact(result.id, 'probabilities', true)}><Download size={15} />Probability maps (.npy)</a>
      </div>
      <details className="details"><summary><Boxes size={16} /> Detected components <span>{number(componentCount)}</span></summary>
        {componentCount > result.components.length && <p className="muted">Details are available for the {number(result.components.length)} largest components.</p>}
        {boxes && regions.length > 100 && <p className="muted">The viewer shows the 100 largest visible components.</p>}
        {!regions.length ? <p className="muted">No components in the visible classes.</p> : <>
          <div className="table-scroll"><table><thead><tr><th>Class</th><th>Pixels</th><th>Origin (x, y)</th><th>Size</th></tr></thead>
            <tbody>{regions.slice(0, visibleRows).map((region, index) => <tr key={index}><td><ClassPill id={region.class_id} /></td><td>{number(region.pixels)}</td>
              <td>{region.x}, {region.y}</td><td>{region.width} × {region.height}</td></tr>)}</tbody>
          </table></div>
          {regions.length > visibleRows && <button className="button secondary" onClick={() => setVisibleRows(count => count + 20)}>Show more components</button>}
        </>}
      </details>
    </div>
  </Panel>
}

export function SavedInspection({ id }: { id: string }) {
  const { data, error, loading } = useResource<Inspection>('/inspections/' + encodeURIComponent(id))
  return <div className="page-stack"><Heading title="Saved inspection" description="Review a prediction and download its artifacts."
    action={<a href="#/history" className="button secondary"><ArrowLeft size={16} />History</a>} />
    {loading && <Pending />}{error && <ErrorBox message={error} />}{data && <ResultView result={data} />}
    {data && <a href="#/inspect" className="text-link">Run a new inspection <ArrowUpRight size={16} /></a>}
  </div>
}
