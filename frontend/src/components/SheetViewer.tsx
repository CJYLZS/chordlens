import React, { useEffect, useRef, useState } from 'react'
import { OpenSheetMusicDisplay } from 'opensheetmusicdisplay'
import { Download, Layers, ZoomIn, ZoomOut } from 'lucide-react'
import { MeasureTiming, PartInfo } from '../types'

export type SelectedPart = 'all' | 'vocals' | 'strings' | 'piano'

interface SheetViewerProps {
  combinedMusicxmlUrl: string
  parts: PartInfo[]
  selectedPart: SelectedPart
  onSelectPart: (part: SelectedPart) => void
  measures: MeasureTiming[]
  currentTime: number
  isPlaying: boolean
  title: string
}

export const SheetViewer: React.FC<SheetViewerProps> = ({
  combinedMusicxmlUrl,
  parts,
  selectedPart,
  onSelectPart,
  measures,
  currentTime,
  isPlaying,
  title,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const osmdRef = useRef<OpenSheetMusicDisplay | null>(null)
  const lastCursorMeasureRef = useRef<number>(-1)
  const [zoom, setZoom] = useState(0.78)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [autoFollow, setAutoFollow] = useState(true)

  const activePartObj = parts.find((p) => p.id === selectedPart && p.active && p.musicxml_url)
  const musicxmlUrl =
    selectedPart === 'all'
      ? combinedMusicxmlUrl
      : activePartObj?.musicxml_url || combinedMusicxmlUrl

  const isMultiPart =
    (selectedPart === 'all' && parts.filter((p) => p.active).length > 1) ||
    selectedPart === 'piano'

  useEffect(() => {
    let cancelled = false
    async function loadScore() {
      if (!containerRef.current || !musicxmlUrl) return
      setLoading(true)
      setError(null)
      lastCursorMeasureRef.current = -1

      try {
        containerRef.current.innerHTML = ''
        const osmd = new OpenSheetMusicDisplay(containerRef.current, {
          autoResize: true,
          backend: 'svg',
          drawingParameters: 'compact',
          drawTitle: true,
          drawSubtitle: false,
          drawComposer: true,
          drawCredits: false,
          drawPartNames: isMultiPart,
          drawMeasureNumbers: true,
          drawMeasureNumbersOnlyAtSystemStart: true,
          newSystemFromXML: false,
          newPageFromXML: false,
          autoGenerateMultipleRestMeasuresFromRestMeasures: false,
          stretchLastSystemLine: false,
          followCursor: false,
        })

        // Enforce strictly 4 measures per line with clean beamed spacing and non-overlapping chords
        osmd.EngravingRules.RenderXMeasuresPerLineAkaSystem = 4
        osmd.EngravingRules.FixedMeasureWidth = false
        osmd.EngravingRules.AutoBeamNotes = false
        osmd.EngravingRules.VoiceSpacingMultiplierVexflow = 0.6
        osmd.EngravingRules.VoiceSpacingAddendVexflow = 1.4
        osmd.EngravingRules.PageLeftMargin = 2.0
        osmd.EngravingRules.PageRightMargin = 2.0

        // Chord symbol alignment & anti-overlap rules
        osmd.EngravingRules.ChordSymbolYAlignment = true
        osmd.EngravingRules.ChordSymbolTextHeight = 1.75
        osmd.EngravingRules.ChordSymbolXSpacing = 1.2
        osmd.EngravingRules.ChordOverlapAllowedIntoNextMeasure = 0
        osmd.EngravingRules.ChordSymbolBottomMargin = 0.8

        osmd.Zoom = zoom
        await osmd.load(musicxmlUrl)
        if (cancelled) return
        osmd.render()
        osmd.cursor.show()
        osmd.cursor.reset()
        osmdRef.current = osmd
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : '乐谱渲染失败')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    loadScore()
    return () => {
      cancelled = true
    }
  }, [musicxmlUrl, isMultiPart])

  useEffect(() => {
    const osmd = osmdRef.current
    if (!osmd || !osmd.IsReadyToRender()) return
    osmd.Zoom = zoom
    osmd.render()
    osmd.cursor.show()
  }, [zoom])

  useEffect(() => {
    const osmd = osmdRef.current
    if (!osmd || !osmd.cursor || measures.length === 0) return

    let targetMeasureIdx = 0
    for (let i = 0; i < measures.length; i++) {
      if (currentTime >= measures[i].start && currentTime < measures[i].end) {
        targetMeasureIdx = i
        break
      }
      if (currentTime >= measures[i].end) {
        targetMeasureIdx = i
      }
    }

    if (targetMeasureIdx === lastCursorMeasureRef.current) return
    lastCursorMeasureRef.current = targetMeasureIdx

    try {
      const cursor = osmd.cursor
      cursor.reset()
      let guard = 0
      while (
        !cursor.Iterator.EndReached &&
        cursor.Iterator.CurrentMeasureIndex < targetMeasureIdx &&
        guard < 2500
      ) {
        cursor.next()
        guard++
      }
      cursor.update()

      if (autoFollow && isPlaying && cursor.cursorElement) {
        cursor.cursorElement.scrollIntoView({
          behavior: 'smooth',
          block: 'center',
          inline: 'nearest',
        })
      }
    } catch {
      // Ignore transient cursor boundary errors during reload
    }
  }, [currentTime, measures, autoFollow, isPlaying])

  return (
    <div className="card">
      <div className="sheet-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 5,
              fontSize: 13,
              fontWeight: 600,
              color: 'var(--text-muted)',
            }}
          >
            <Layers size={15} />
            声部切换：
          </span>
          <button
            className={`btn ${selectedPart === 'all' ? 'btn-active' : ''}`}
            onClick={() => onSelectPart('all')}
          >
            合谱（全部活跃声部）
          </button>
          {parts.map((p) => (
            <button
              key={p.id}
              className={`btn ${selectedPart === p.id ? 'btn-active' : ''}`}
              disabled={!p.active || !p.musicxml_url}
              onClick={() => onSelectPart(p.id)}
              title={
                p.active
                  ? `${p.label}声部（提取 ${p.note_count} 个乐句音符，能量占比 ${(p.energy_ratio * 100).toFixed(0)}%）`
                  : `本曲未检测到明显的${p.label}声部`
              }
            >
              {p.label}
              <span style={{ fontSize: 11, opacity: 0.72 }}>
                {p.active ? `(${p.note_count})` : '(无)'}
              </span>
            </button>
          ))}
          {loading && <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>渲染中...</span>}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            className={`btn ${autoFollow ? 'btn-active' : ''}`}
            onClick={() => setAutoFollow((v) => !v)}
            title="播放时自动滚动跟随乐谱光标"
          >
            {autoFollow ? '光标跟随：开' : '光标跟随：关'}
          </button>
          <button
            className="btn"
            onClick={() => setZoom((z) => Math.max(0.55, +(z - 0.05).toFixed(2)))}
          >
            <ZoomOut size={14} />
          </button>
          <span style={{ fontSize: 12, minWidth: 42, textAlign: 'center' }}>
            {Math.round(zoom * 100)}%
          </span>
          <button
            className="btn"
            onClick={() => setZoom((z) => Math.min(1.2, +(z + 0.05).toFixed(2)))}
          >
            <ZoomIn size={14} />
          </button>
          <a
            href={musicxmlUrl}
            download={`${title}_${selectedPart}.musicxml`}
            className="btn"
            style={{ textDecoration: 'none' }}
          >
            <Download size={14} />
            导出 MusicXML
          </a>
        </div>
      </div>

      {error && (
        <div style={{ color: '#b91c1c', padding: 12, fontSize: 13 }}>
          乐谱渲染出错：{error}
        </div>
      )}

      <div className="sheet-scroll-area">
        <div ref={containerRef} />
      </div>
    </div>
  )
}
