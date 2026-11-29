import { JobStatus, SampleFile } from './types'

export async function fetchHealth(): Promise<{ status: string; device: string }> {
  const res = await fetch('/api/health')
  if (!res.ok) throw new Error('Backend offline')
  return res.json()
}

export async function fetchSamples(): Promise<SampleFile[]> {
  const res = await fetch('/api/samples')
  if (!res.ok) throw new Error('Failed to load samples')
  const data = await res.json()
  return data.samples ?? []
}

export async function analyzeSample(
  filename: string,
  mode: 'auto' | 'vocal' | 'instrumental',
  slotsPerBeat: number,
  force = false
): Promise<JobStatus> {
  const form = new FormData()
  form.append('filename', filename)
  form.append('mode', mode)
  form.append('slots_per_beat', String(slotsPerBeat))
  form.append('force', String(force))
  const res = await fetch('/api/analyze/sample', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function analyzeUpload(
  file: File,
  mode: 'auto' | 'vocal' | 'instrumental',
  slotsPerBeat: number
): Promise<JobStatus> {
  const form = new FormData()
  form.append('file', file)
  form.append('mode', mode)
  form.append('slots_per_beat', String(slotsPerBeat))
  const res = await fetch('/api/analyze/upload', { method: 'POST', body: form })
  if (!res.ok) throw new Error(await res.text())
  return res.json()
}

export async function fetchJob(jobId: string): Promise<JobStatus> {
  const res = await fetch(`/api/jobs/${jobId}`)
  if (!res.ok) throw new Error('Job not found')
  return res.json()
}
