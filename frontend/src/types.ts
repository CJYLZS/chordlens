export interface ChordEvent {
  measure: number
  beat: number
  start: number
  end: number
  symbol: string
  roman: string
  bass?: string
  inversion?: string
}

export interface MeasureTiming {
  measure: number
  start: number
  end: number
  beats: number[]
  chords: ChordEvent[]
}

export interface AnalysisMetadata {
  title: string
  duration: number
  bpm: number
  time_signature: string
  key_signature: string
  has_vocals: boolean
  vocal_ratio: number
  melody_source: 'vocals' | 'full_mix' | 'other'
  measure_count: number
  chord_model: string
}

export interface AudioUrls {
  original: string
  vocals?: string | null
  strings?: string | null
  piano?: string | null
  accompaniment?: string | null
}

export interface PartInfo {
  id: 'vocals' | 'strings' | 'piano'
  label: string
  active: boolean
  energy_ratio: number
  note_count: number
  musicxml_url?: string | null
  audio_url?: string | null
}

export interface AnalysisResult {
  job_id: string
  metadata: AnalysisMetadata
  measures: MeasureTiming[]
  chords: ChordEvent[]
  parts?: PartInfo[]
  musicxml_url: string
  audio_urls: AudioUrls
}

export interface JobStatus {
  job_id: string
  status: 'queued' | 'processing' | 'completed' | 'failed'
  progress: number
  stage: string
  error?: string | null
  result?: AnalysisResult | null
}

export interface SampleFile {
  filename: string
  title: string
  size_mb: number
}
