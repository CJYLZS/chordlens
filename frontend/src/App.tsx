import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Music, Upload, Sparkles, RefreshCw } from 'lucide-react'
import { analyzeSample, analyzeUpload, fetchHealth, fetchJob, fetchSamples } from './api'
import { AudioPlayer, StemTrack } from './components/AudioPlayer'
import { ChordTimeline } from './components/ChordTimeline'
import { SelectedPart, SheetViewer } from './components/SheetViewer'
import { AnalysisResult, ChordEvent, JobStatus, MeasureTiming, SampleFile } from './types'

type ViewMode = 'sheet' | 'chords'

export default function App() {
  const [backendInfo, setBackendInfo] = useState<{ online: boolean; device: string }>({
    online: false,
    device: '',
  })
  const [samples, setSamples] = useState<SampleFile[]>([])
  const [mode, setMode] = useState<'auto' | 'vocal' | 'instrumental'>('auto')
  const [slotsPerBeat, setSlotsPerBeat] = useState<number>(2)
  const [viewMode, setViewMode] = useState<ViewMode>('sheet')
  const [selectedPart, setSelectedPart] = useState<SelectedPart>('all')

  const [activeJob, setActiveJob] = useState<JobStatus | null>(null)
  const [result, setResult] = useState<AnalysisResult | null>(null)

  const [currentTime, setCurrentTime] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [playbackRate, setPlaybackRate] = useState(1)
  const [activeStem, setActiveStem] = useState<StemTrack>('original')
  const [loopRange, setLoopRange] = useState<[number, number] | null>(null)
  const [seekRequest, setSeekRequest] = useState<{ time: number; seq: number } | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    fetchHealth()
      .then((h) => setBackendInfo({ online: true, device: h.device }))
      .catch(() => setBackendInfo({ online: false, device: '' }))

    fetchSamples()
      .then(setSamples)
      .catch(() => {})
  }, [])

  const applyResult = (res: AnalysisResult) => {
    setResult(res)
    setCurrentTime(0)
    setLoopRange(null)
    setActiveStem('original')
    // Default to primary active melodic part (vocals for songs, strings for orchestral)
    const activeParts = (res.parts || []).filter((p) => p.active && p.musicxml_url)
    if (res.metadata.has_vocals && activeParts.some((p) => p.id === 'vocals')) {
      setSelectedPart('vocals')
    } else if (activeParts.some((p) => p.id === 'strings')) {
      setSelectedPart('strings')
    } else if (activeParts.length > 0) {
      setSelectedPart(activeParts[0].id)
    } else {
      setSelectedPart('all')
    }
  }

  useEffect(() => {
    if (!activeJob || activeJob.status === 'completed' || activeJob.status === 'failed') return
    const timer = setInterval(async () => {
      try {
        const updated = await fetchJob(activeJob.job_id)
        setActiveJob(updated)
        if (updated.status === 'completed' && updated.result) {
          applyResult(updated.result)
        }
      } catch {
        // ignore transient error
      }
    }, 1000)
    return () => clearInterval(timer)
  }, [activeJob])

  const handleRunSample = async (filename: string, force = false) => {
    try {
      const job = await analyzeSample(filename, mode, slotsPerBeat, force)
      setActiveJob(job)
      if (job.status === 'completed' && job.result) {
        applyResult(job.result)
      }
    } catch (err) {
      alert(`启动分析失败：${err instanceof Error ? err.message : String(err)}`)
    }
  }

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    try {
      const job = await analyzeUpload(file, mode, slotsPerBeat)
      setActiveJob(job)
      if (job.status === 'completed' && job.result) {
        applyResult(job.result)
      }
    } catch (err) {
      alert(`上传失败：${err instanceof Error ? err.message : String(err)}`)
    } finally {
      e.target.value = ''
    }
  }

  const currentMeasure = useMemo(() => {
    if (!result || result.measures.length === 0) return 1
    for (const m of result.measures) {
      if (currentTime >= m.start && currentTime < m.end) return m.measure
    }
    return currentTime >= result.measures[result.measures.length - 1].end
      ? result.measures[result.measures.length - 1].measure
      : 1
  }, [result, currentTime])

  const currentChord: ChordEvent | null = useMemo(() => {
    if (!result) return null
    for (const c of result.chords) {
      if (currentTime >= c.start && currentTime < c.end) return c
    }
    return null
  }, [result, currentTime])

  const handleSeekMeasure = (m: MeasureTiming) => {
    setSeekRequest({ time: m.start, seq: Date.now() })
  }

  const handleSelectLoop = (measureNum: number) => {
    setLoopRange((prev) => {
      if (!prev) return [measureNum, measureNum]
      const lo = Math.min(prev[0], measureNum)
      const hi = Math.max(prev[1], measureNum)
      return [lo, hi]
    })
  }

  const isBusy = activeJob?.status === 'queued' || activeJob?.status === 'processing'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <Music size={22} color="#2c5282" />
          <span>ChordLens</span>
          <span className="brand-badge">五线谱 · 多声部旋律 · 和弦学习</span>
        </div>

        <div className="status-pill">
          <span className={`status-dot ${backendInfo.online ? '' : 'offline'}`} />
          {backendInfo.online
            ? `后端在线 · 推理设备: ${backendInfo.device.toUpperCase()}`
            : '后端未连接 (请启动 FastAPI)'}
        </div>
      </header>

      <main className="main-container">
        <section className="card">
          <div className="controls-row">
            <div className="sample-list">
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)' }}>
                测试音频 (data/)：
              </span>
              {samples.length === 0 ? (
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>未检测到音频文件</span>
              ) : (
                samples.map((s) => (
                  <button
                    key={s.filename}
                    className={`btn ${result?.metadata.title === s.title ? 'btn-active' : ''}`}
                    disabled={isBusy}
                    onClick={() => handleRunSample(s.filename)}
                  >
                    <Sparkles size={14} />
                    {s.title} ({s.size_mb} MB)
                  </button>
                ))
              )}

              <input
                ref={fileInputRef}
                type="file"
                accept=".mp3,.wav,.flac,.m4a,.ogg,.aac"
                style={{ display: 'none' }}
                onChange={handleUploadFile}
              />
              <button
                className="btn btn-primary"
                disabled={isBusy}
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={14} />
                上传音乐文件
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <select
                className="select-input"
                value={mode}
                onChange={(e) => setMode(e.target.value as 'auto' | 'vocal' | 'instrumental')}
                title="曲风/人声路由策略"
              >
                <option value="auto">智能路由（自动区分人声/纯器乐）</option>
                <option value="vocal">强制包含人声声部</option>
                <option value="instrumental">强制纯音乐/交响模式</option>
              </select>

              <select
                className="select-input"
                value={slotsPerBeat}
                onChange={(e) => setSlotsPerBeat(Number(e.target.value))}
                title="谱面节奏简化程度"
              >
                <option value={2}>简洁学习谱（八分音符网格）</option>
                <option value={4}>精细旋律谱（十六分音符网格）</option>
              </select>

              {result && samples.some((s) => s.title === result.metadata.title) && (
                <button
                  className="btn"
                  disabled={isBusy}
                  onClick={() => {
                    const found = samples.find((s) => s.title === result.metadata.title)
                    if (found) handleRunSample(found.filename, true)
                  }}
                  title="忽略缓存，按当前设置重新分析"
                >
                  <RefreshCw size={13} />
                  重新分析
                </button>
              )}
            </div>
          </div>

          {activeJob && activeJob.status !== 'completed' && (
            <div className="progress-box" style={{ marginTop: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
                <span>{activeJob.stage}</span>
                <span>{activeJob.progress}%</span>
              </div>
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: `${activeJob.progress}%` }} />
              </div>
              {activeJob.error && (
                <div style={{ color: '#b91c1c', fontSize: 13 }}>错误：{activeJob.error}</div>
              )}
            </div>
          )}
        </section>

        {result && (
          <>
            <section className="card">
              <div className="meta-strip">
                <div>
                  <h2 style={{ margin: '0 0 6px 0', fontSize: 20 }}>{result.metadata.title}</h2>
                  <div className="meta-tags">
                    <span className="meta-tag">
                      调性：<strong>{result.metadata.key_signature}</strong>
                    </span>
                    <span className="meta-tag">
                      速度：<strong>{result.metadata.bpm} BPM</strong>
                    </span>
                    <span className="meta-tag">
                      拍号：<strong>{result.metadata.time_signature}</strong>
                    </span>
                    <span className="meta-tag">
                      小节数：<strong>{result.metadata.measure_count}</strong>
                    </span>
                    <span className="meta-tag">
                      活跃声部：
                      <strong>
                        {(result.parts || [])
                          .filter((p) => p.active)
                          .map((p) => p.label)
                          .join(' / ') || '主旋律'}
                      </strong>
                    </span>
                    <span className="meta-tag">
                      和弦模型：<strong>{result.metadata.chord_model}</strong>
                    </span>
                  </div>
                </div>

                <div className="view-tabs">
                  <button
                    className={`view-tab ${viewMode === 'sheet' ? 'active' : ''}`}
                    onClick={() => setViewMode('sheet')}
                  >
                    五线谱
                  </button>
                  <button
                    className={`view-tab ${viewMode === 'chords' ? 'active' : ''}`}
                    onClick={() => setViewMode('chords')}
                  >
                    和弦网格
                  </button>
                </div>
              </div>
            </section>

            {viewMode === 'sheet' && (
              <SheetViewer
                combinedMusicxmlUrl={result.musicxml_url}
                parts={result.parts || []}
                selectedPart={selectedPart}
                onSelectPart={setSelectedPart}
                measures={result.measures}
                currentTime={currentTime}
                isPlaying={isPlaying}
                title={result.metadata.title}
              />
            )}

            {viewMode === 'chords' && (
              <ChordTimeline
                measures={result.measures}
                currentMeasure={currentMeasure}
                loopRange={loopRange}
                onSeekMeasure={handleSeekMeasure}
                onSelectLoop={handleSelectLoop}
                onClearLoop={() => setLoopRange(null)}
              />
            )}
          </>
        )}

        {!result && !isBusy && (
          <section className="card" style={{ textAlign: 'center', padding: '56px 24px', color: 'var(--text-muted)' }}>
            <Music size={42} style={{ opacity: 0.35, marginBottom: 12 }} />
            <div style={{ fontSize: 16, fontWeight: 600, color: 'var(--text)', marginBottom: 6 }}>
              选择上方测试音频（Snow / Themes）或上传一首音乐开始分析
            </div>
            <div style={{ fontSize: 13 }}>
              系统将自动在 GPU 上完成 6 轨声部分离（人声 / 弦乐 / 钢琴 / 低音）、节拍规整、转位和弦识别与乐句化五线谱生成。
            </div>
          </section>
        )}
      </main>

      {result && (
        <AudioPlayer
          audioUrls={result.audio_urls}
          measures={result.measures}
          currentTime={currentTime}
          duration={result.metadata.duration}
          isPlaying={isPlaying}
          playbackRate={playbackRate}
          activeStem={activeStem}
          currentChord={currentChord}
          currentMeasure={currentMeasure}
          loopRange={loopRange}
          onTimeUpdate={setCurrentTime}
          onPlayingChange={setIsPlaying}
          onRateChange={setPlaybackRate}
          onStemChange={setActiveStem}
          onClearLoop={() => setLoopRange(null)}
          seekRequest={seekRequest}
        />
      )}
    </div>
  )
}
