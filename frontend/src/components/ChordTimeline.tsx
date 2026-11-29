import React from 'react'
import { ChordEvent, MeasureTiming } from '../types'

interface ChordTimelineProps {
  measures: MeasureTiming[]
  currentMeasure: number
  loopRange: [number, number] | null
  onSeekMeasure: (m: MeasureTiming) => void
  onSelectLoop: (measureNum: number) => void
  onClearLoop: () => void
}

const INV_LABELS: Record<string, string> = {
  '1st': '一转',
  '2nd': '二转',
  '3rd': '三转',
  slash: '斜杠',
}

function renderChordSymbol(c: ChordEvent) {
  if (!c.symbol.includes('/')) {
    return <span className="chord-symbol">{c.symbol}</span>
  }
  const [main, bass] = c.symbol.split('/', 2)
  return (
    <span className="chord-symbol">
      {main}
      <span className="chord-bass">/{bass}</span>
    </span>
  )
}

export const ChordTimeline: React.FC<ChordTimelineProps> = ({
  measures,
  currentMeasure,
  loopRange,
  onSeekMeasure,
  onSelectLoop,
  onClearLoop,
}) => {
  const totalChords = measures.reduce((acc, m) => acc + m.chords.length, 0)
  const inversionCount = measures.reduce(
    (acc, m) => acc + m.chords.filter((c) => c.symbol.includes('/') || !!c.inversion).length,
    0
  )

  return (
    <div className="card">
      <div className="sheet-toolbar">
        <div>
          <strong style={{ fontSize: 15 }}>和弦进行总览（按小节）</strong>
          <span style={{ fontSize: 12, color: 'var(--text-muted)', marginLeft: 10 }}>
            共 {totalChords} 个和弦 · 含 {inversionCount} 个转位/斜杠低音 · 单击跳转 · Shift+单击设 A-B 循环
          </span>
        </div>
        {loopRange && (
          <button className="btn btn-active" onClick={onClearLoop}>
            循环第 {loopRange[0]}–{loopRange[1]} 小节（点击清除）
          </button>
        )}
      </div>

      <div className="chord-grid">
        {measures.map((m) => {
          const isCurrent = m.measure === currentMeasure
          const inLoop =
            loopRange !== null && m.measure >= loopRange[0] && m.measure <= loopRange[1]
          const hasInversion = m.chords.some((c) => c.symbol.includes('/') || !!c.inversion)

          return (
            <div
              key={m.measure}
              className={`measure-cell ${isCurrent ? 'current' : ''} ${inLoop ? 'in-loop' : ''} ${hasInversion ? 'has-inversion' : ''}`}
              onClick={(e) => {
                if (e.shiftKey) {
                  onSelectLoop(m.measure)
                } else {
                  onSeekMeasure(m)
                }
              }}
            >
              <div className="measure-cell-header">
                <span>M{m.measure}</span>
                <span>{m.start.toFixed(1)}s</span>
              </div>
              <div className="measure-chords">
                {m.chords.length === 0 ? (
                  <span style={{ color: 'var(--text-muted)', fontSize: 14 }}>—</span>
                ) : (
                  m.chords.map((c, idx) => (
                    <span key={idx} className="chord-item">
                      {renderChordSymbol(c)}
                      {c.roman && <span className="chord-roman">{c.roman}</span>}
                      {c.inversion && INV_LABELS[c.inversion] && (
                        <span className="chord-inv-badge">{INV_LABELS[c.inversion]}</span>
                      )}
                    </span>
                  ))
                )}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
