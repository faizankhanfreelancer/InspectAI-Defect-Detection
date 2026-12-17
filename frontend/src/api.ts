import { useEffect, useState } from 'react'

export const models = ['HR_DPGS_E3', 'Original_C', 'Progressive_E3', 'End_to_End_E1'] as const
export const conditions = ['clean', 'mild', 'moderate', 'severe'] as const
export type Model = typeof models[number]
export type Condition = typeof conditions[number]
export const modelLabel: Record<Model, string> = {
  HR_DPGS_E3: 'HR-DPGS-C', Original_C: 'Original C', Progressive_E3: 'Progressive E3', End_to_End_E1: 'End-to-End E1',
}
export const classColors = ['#ff696e', '#55d5a1', '#668bff', '#ffcc6c']
export const title = (value: string) => value.charAt(0).toUpperCase() + value.slice(1)
export const number = (value: number) => value.toLocaleString()
export const percent = (value: number, digits = 2) => value.toFixed(digits) + '%'
export const time = (ms: number) => ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : ms.toFixed(0) + ' ms'
export const date = (value: string) => new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))
export const classLabel = (id: number) => 'Class ' + id

export interface ClassResult {
  class_id: number
  pixels: number
  affected_percent: number
  components: number
}
export interface Summary {
  id: string
  filename: string
  created_at: string
  model: Model
  condition: Condition
  inference_ms: number
  defect_pixels: number
  affected_percent: number
  classes: ClassResult[]
  thresholds: number[]
  checkpoint_sha256: string
  image?: ImageInfo | null
}
export interface ImageInfo {
  width: number
  height: number
  format: string
  size_bytes: number
  first_frame_only: boolean
  inference_mode: 'native' | 'adaptive'
  patches: number
}
export interface ImagePreview { image: ImageInfo; thumbnail: string }
export interface Progress { phase: 'decoding' | 'predicting' | 'finalizing'; done: number; total: number }
export interface Component {
  class_id: number
  x: number
  y: number
  width: number
  height: number
  pixels: number
}
export interface Inspection extends Summary {
  components: Component[]
}
export interface ModelInfo {
  id: Model
  file: string
  architecture: string
  thresholds: number[]
  parameters: number
  sha256: string
}
export interface History { total: number; items: Summary[] }
export interface Dashboard { inspections: number; with_defects: number; average_ms: number | null; distribution: number[]; recent: Summary[] }
export interface Readiness { ready: boolean; model: Model; device: string; width: number; height: number; upload_bytes: number }
export type Row = Record<string, string | number | boolean>
export interface Research {
  models: Row[]
  illumination: Row[]
  components: Row[]
  confusion: Row[]
  pixel_intervals: Row[]
  component_intervals: Row[]
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch('/api' + path, options)
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new Error('Cannot reach the InspectAI API. Check that the backend is running.')
  }
  if (!response.ok && !(path === '/ready' && response.status === 503)) {
    const payload = await response.json().catch(() => null)
    const detail = payload?.detail
    throw new Error(typeof detail === 'string' ? detail : 'The API could not complete the request (' + response.status + ').')
  }
  return response.json()
}

export function useResource<T>(path: string, revision = 0, poll = 0) {
  const [state, setState] = useState<{ data?: T; error?: string; loading: boolean }>({ loading: true })
  useEffect(() => {
    const abort = new AbortController()
    const load = () => request<T>(path, { signal: abort.signal })
      .then(data => { if (!abort.signal.aborted) setState({ data, loading: false }) })
      .catch(error => { if (!abort.signal.aborted) setState({ error: error.message, loading: false }) })
    setState({ loading: true })
    void load()
    const interval = poll ? window.setInterval(load, poll) : undefined
    return () => { abort.abort(); window.clearInterval(interval) }
  }, [path, revision, poll])
  return state
}

export function previewImage(image: File, signal: AbortSignal) {
  const body = new FormData()
  body.append('image', image)
  return request<ImagePreview>('/image-preview', { method: 'POST', body, signal })
}

export function runInspection(image: File, selection: Model[], lighting: Condition[], progressId: string) {
  const body = new FormData()
  body.append('image', image)
  selection.forEach(model => body.append('models', model))
  lighting.forEach(condition => body.append('conditions', condition))
  return request<Inspection[]>('/inspections?progress_id=' + encodeURIComponent(progressId), { method: 'POST', body })
}

export async function inspectionProgress(id: string, signal: AbortSignal): Promise<Progress | undefined> {
  const response = await fetch('/api/inspection-progress/' + encodeURIComponent(id), { signal, cache: 'no-store' })
  if (response.ok && response.status !== 204) return response.json()
}

export const inspectionPath = (id: string) => '/api/inspections/' + id
export const artifact = (id: string, kind: string, download = false) =>
  inspectionPath(id) + '/artifacts/' + kind + (download ? '?download=true' : '')
