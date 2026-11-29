import React, { useEffect, useRef } from 'react'
import { Pause, Play, Repeat } from 'lucide-react'
import { useI18n } from '../i18n'
import { AudioUrls, ChordEvent, MeasureTiming } from '../types'

export type StemTrack = 'original' | 'vocals' | 'strings' | 'piano' | 'accompaniment'

interface AudioPlayerProps {
  audioUrls: AudioUrls
  measures: MeasureTiming[]
  currentTime: number
  duration: number
  isPlaying: boolean
  playbackRate: number
  activeStem: StemTrack
  currentChord: ChordEvent | null
  currentMeasure: number
  loopRange: [number, number] | null
  onTimeUpdate: (t: number) => void
  onPlayingChange: (playing: boolean) => void
  onRateChange: (rate: number) => void
  onStemChange: (stem: StemTrack) => void
  onClearLoop: () => void
  seekRequest: { time: number; seq: number } | null
}

function fmtTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec))
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${m}:${r.toString().padStart(2, '0')}`
}

export const AudioPlayer: React.FC<AudioPlayerProps> = ({
  audioUrls,
  measures,
  currentTime,
  duration,
  isPlaying,
  playbackRate,
  activeStem,
  currentChord,
  currentMeasure,
  loopRange,
  onTimeUpdate,
  onPlayingChange,
  onRateChange,
  onStemChange,
  onClearLoop,
  seekRequest,
}) => {
  const { t } = useI18n()
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const lastStemRef = useRef<StemTrack>(activeStem)

  const activeUrl =
    activeStem === 'vocals' && audioUrls.vocals
      ? audioUrls.vocals
      : activeStem === 'strings' && audioUrls.strings
        ? audioUrls.strings
        : activeStem === 'piano' && audioUrls.piano
          ? audioUrls.piano
          : activeStem === 'accompaniment' && audioUrls.accompaniment
            ? audioUrls.accompaniment
            : audioUrls.original

  // Switch stems seamlessly while preserving playback position
  useEffect(() => {
    const audio = audioRef.current
    if (!audio) return
    if (lastStemRef.current !== activeStem) {
      const prevTime = audio.currentTime
      const wasPlaying = !audio.paused
      lastStemRef.current = activeStem
      audio.src = activeUrl
      audio.playbackRate = playbackRate
      audio.onloadedmetadata = () => {
        audio.currentTime = Math.min(prevTime, audio.duration || prevTime)
        if (wasPlaying) {
          audio.play().catch(() => {})
        }
      }
    }
  }, [activeStem, activeUrl, playbackRate])

  // Update playback rate
  useEffect(() => {
    if (audioRef.current) {
      audioRef.current.playbackRate = playbackRate
    }
  }, [playbackRate])

  // Handle external seek requests (e.g. clicking a measure)
  useEffect(() => {
    if (!seekRequest || !audioRef.current) return
    audioRef.current.currentTime = seekRequest.time
    onTimeUpdate(seekRequest.time)
    if (audioRef.current.paused) {
      audioRef.current.play().catch(() => {})
    }
  }, [seekRequest])

  // High-frequency time sync via requestAnimationFrame + A-B loop enforcement
  useEffect(() => {
    let rafId = 0
    const tick = () => {
      const audio = audioRef.current
      if (audio && !audio.paused) {
        let t = audio.currentTime
        if (loopRange && measures.length > 0) {
          const mStart = measures[loopRange[0] - 1]
          const mEnd = measures[loopRange[1] - 1]
          if (mStart && mEnd && t >= mEnd.end) {
            audio.currentTime = mStart.start
            t = mStart.start
          }
        }
        onTimeUpdate(t)
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(rafId)
  }, [loopRange, measures, onTimeUpdate])

  const togglePlay = () => {
    const audio = audioRef.current
    if (!audio) return
    if (audio.paused) {
      audio.play().catch(() => {})
    } else {
      audio.pause()
    }
  }

  return (
    <div className="player-bar">
      <audio
        ref={audioRef}
        src={activeUrl}
        onPlay={() => onPlayingChange(true)}
        onPause={() => onPlayingChange(false)}
        onEnded={() => onPlayingChange(false)}
      />

      <div className="player-inner">
        <div className="now-chord-box">
          <div className="now-chord-symbol">{currentChord ? currentChord.symbol : '—'}</div>
          <div className="now-chord-sub">
            <div>{currentChord?.roman ? t.romanLabel(currentChord.roman) : t.waitingPlayback}</div>
            <div>{t.measureLabel(currentMeasure)}</div>
          </div>
        </div>

        <div className="player-center">
          <div className="player-controls">
            <button className="play-btn" onClick={togglePlay} title={t.playPauseTitle}>
              {isPlaying ? <Pause size={18} /> : <Play size={18} />}
            </button>
            <input
              type="range"
              className="seek-slider"
              min={0}
              max={duration || 1}
              step={0.05}
              value={Math.min(currentTime, duration || 1)}
              onChange={(e) => {
                const v = Number(e.target.value)
                if (audioRef.current) audioRef.current.currentTime = v
                onTimeUpdate(v)
              }}
            />
            <span className="time-label">
              {fmtTime(currentTime)} / {fmtTime(duration)}
            </span>
          </div>
        </div>

        <div className="player-right">
          {loopRange && (
            <button className="dark-pill active" onClick={onClearLoop} title={t.clearLoopTitle}>
              <Repeat size={12} style={{ marginRight: 4, verticalAlign: 'middle' }} />
              M{loopRange[0]}–{loopRange[1]}
            </button>
          )}

          <button
            className={`dark-pill ${activeStem === 'original' ? 'active' : ''}`}
            onClick={() => onStemChange('original')}
          >
            {t.stemOriginal}
          </button>
          {audioUrls.vocals && (
            <button
              className={`dark-pill ${activeStem === 'vocals' ? 'active' : ''}`}
              onClick={() => onStemChange('vocals')}
            >
              {t.stemVocals}
            </button>
          )}
          {audioUrls.strings && (
            <button
              className={`dark-pill ${activeStem === 'strings' ? 'active' : ''}`}
              onClick={() => onStemChange('strings')}
            >
              {t.stemStrings}
            </button>
          )}
          {audioUrls.piano && (
            <button
              className={`dark-pill ${activeStem === 'piano' ? 'active' : ''}`}
              onClick={() => onStemChange('piano')}
            >
              {t.stemPiano}
            </button>
          )}
          {audioUrls.accompaniment && (
            <button
              className={`dark-pill ${activeStem === 'accompaniment' ? 'active' : ''}`}
              onClick={() => onStemChange('accompaniment')}
            >
              {t.stemAccompaniment}
            </button>
          )}

          <select
            className="dark-pill"
            value={playbackRate}
            onChange={(e) => onRateChange(Number(e.target.value))}
            title={t.playbackRateTitle}
          >
            <option value={0.5}>0.5x</option>
            <option value={0.75}>0.75x</option>
            <option value={0.85}>0.85x</option>
            <option value={1}>1.0x</option>
          </select>
        </div>
      </div>
    </div>
  )
}
