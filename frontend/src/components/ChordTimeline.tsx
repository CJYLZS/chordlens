import React from 'react'
import { useI18n } from '../i18n'
import { ChordEvent, MeasureTiming } from '../types'

interface ChordTimelineProps {
  measures: MeasureTiming[]
  currentMeasure: number
  loopRange: [number, number] | null
  onSeekMeasure: (m: MeasureTiming) => void
  onSelectLoop: (measureNum: number) => void
  onClearLoop: () => void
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
  const { t } = useI18n()
  const totalChords = measures.reduce((acc, m) => acc + m.chords.length, 0)
  const inversionCount = measures.reduce(
    (acc, m) => acc + m.chords.filter((c) => c.symbol.includes('/') || !!c.inversion).length,
    0
  )

  return (
    <div className="card">
      <div className="sheet-toolbar">
        <div>
          <strong style={{ fontSize: 15 }}>{t.chordGridTitle}</strong>
          <span style={{ fontSize: 12, color: 'var(--text-muted)', marginLeft: 10 }}>
            {t.chordGridSummary(totalChords, inversionCount)}
          </span>
        </div>
        {loopRange && (
          <button className="btn btn-active" onClick={onClearLoop}>
            {t.loopBadge(loopRange[0], loopRange[1])}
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
                      {c.inversion && t.invLabels[c.inversion] && (
                        <span className="chord-inv-badge">{t.invLabels[c.inversion]}</span>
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
