import React, { createContext, useContext, useEffect, useState } from 'react'

export type Locale = 'zh' | 'en'

const STORAGE_KEY = 'chordlens_locale'

function detectInitialLocale(): Locale {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved === 'zh' || saved === 'en') return saved
  } catch {
    // ignore storage errors
  }
  if (typeof navigator !== 'undefined' && navigator.language.toLowerCase().startsWith('zh')) {
    return 'zh'
  }
  return 'en'
}

const MESSAGES = {
  zh: {
    pageTitle: 'ChordLens — 旋律·节奏·和弦五线谱学习分析',
    brandBadge: '五线谱 · 多声部旋律 · 和弦学习',
    backendOnline: (device: string) => `后端在线 · 推理设备: ${device}`,
    backendOffline: '后端未连接 (请启动 FastAPI)',
    sampleAudioLabel: '测试音频 (data/)：',
    noSampleAudio: '未检测到音频文件',
    uploadAudio: '上传音乐文件',
    routingTitle: '曲风/人声路由策略',
    routingAuto: '智能路由（自动区分人声/纯器乐）',
    routingVocal: '强制包含人声声部',
    routingInstrumental: '强制纯音乐/交响模式',
    gridTitle: '谱面节奏简化程度',
    gridSimple: '简洁学习谱（八分音符网格）',
    gridFine: '精细旋律谱（十六分音符网格）',
    reanalyze: '重新分析',
    reanalyzeTitle: '忽略缓存，按当前设置重新分析',
    errorPrefix: '错误：',
    alertStartFailed: (msg: string) => `启动分析失败：${msg}`,
    alertUploadFailed: (msg: string) => `上传失败：${msg}`,
    metaKey: '调性：',
    metaTempo: '速度：',
    metaMeter: '拍号：',
    metaMeasures: '小节数：',
    metaActiveParts: '活跃声部：',
    metaChordModel: '和弦模型：',
    metaLeadFallback: '主旋律',
    tabSheet: '五线谱',
    tabChords: '和弦网格',
    emptyTitle: '选择上方测试音频或上传一首音乐开始分析',
    emptyDesc:
      '系统将自动在 GPU 上完成多轨声部分离（人声 / 弦乐 / 钢琴 / 低音）、节拍规整、转位和弦识别与规范五线谱生成。',
    // SheetViewer
    partSwitchLabel: '声部切换：',
    partAll: '合谱（全部活跃声部）',
    partNone: '(无)',
    partActiveTooltip: (label: string, notes: number, pct: string) =>
      `${label}声部（提取 ${notes} 个乐句音符，能量占比 ${pct}%）`,
    partInactiveTooltip: (label: string) => `本曲未检测到明显的${label}声部`,
    rendering: '渲染中...',
    cursorFollowTitle: '播放时自动滚动跟随乐谱光标',
    cursorFollowOn: '光标跟随：开',
    cursorFollowOff: '光标跟随：关',
    exportMusicxml: '导出 MusicXML',
    sheetRenderError: '乐谱渲染出错：',
    sheetRenderFailed: '乐谱渲染失败',
    // ChordTimeline
    chordGridTitle: '和弦进行总览（按小节）',
    chordGridSummary: (total: number, inv: number) =>
      `共 ${total} 个和弦 · 含 ${inv} 个转位/斜杠低音 · 单击跳转 · Shift+单击设 A-B 循环`,
    loopBadge: (a: number, b: number) => `循环第 ${a}–${b} 小节（点击清除）`,
    invLabels: {
      '1st': '一转',
      '2nd': '二转',
      '3rd': '三转',
      slash: '斜杠',
    } as Record<string, string>,
    // AudioPlayer
    romanLabel: (roman: string) => `级数：${roman}`,
    waitingPlayback: '等待播放',
    measureLabel: (m: number) => `第 ${m} 小节`,
    playPauseTitle: '播放 / 暂停',
    clearLoopTitle: '点击取消循环',
    stemOriginal: '原曲',
    stemVocals: '人声',
    stemStrings: '弦乐',
    stemPiano: '钢琴',
    stemAccompaniment: '纯伴奏',
    playbackRateTitle: '变速不变调',
    // Parts
    partNames: {
      vocals: '人声',
      strings: '弦乐',
      piano: '钢琴',
    } as Record<string, string>,
  },
  en: {
    pageTitle: 'ChordLens — Melody, Rhythm & Chord Lead Sheet Analyzer',
    brandBadge: 'Lead Sheet · Multi-Part · Chords',
    backendOnline: (device: string) => `Backend Online · Device: ${device}`,
    backendOffline: 'Backend Offline (Start FastAPI)',
    sampleAudioLabel: 'Samples (data/):',
    noSampleAudio: 'No sample files found',
    uploadAudio: 'Upload Audio',
    routingTitle: 'Vocal / Instrumental Routing Mode',
    routingAuto: 'Auto Routing (Detect Vocals / Instrumental)',
    routingVocal: 'Force Vocal Part',
    routingInstrumental: 'Force Instrumental / Orchestral',
    gridTitle: 'Rhythm Quantization Grid',
    gridSimple: 'Clean Lead Sheet (8th-note grid)',
    gridFine: 'Detailed Melody (16th-note grid)',
    reanalyze: 'Re-analyze',
    reanalyzeTitle: 'Bypass cache and re-analyze with current settings',
    errorPrefix: 'Error: ',
    alertStartFailed: (msg: string) => `Failed to start analysis: ${msg}`,
    alertUploadFailed: (msg: string) => `Upload failed: ${msg}`,
    metaKey: 'Key: ',
    metaTempo: 'Tempo: ',
    metaMeter: 'Meter: ',
    metaMeasures: 'Measures: ',
    metaActiveParts: 'Active Parts: ',
    metaChordModel: 'Chord Model: ',
    metaLeadFallback: 'Lead Melody',
    tabSheet: 'Sheet Music',
    tabChords: 'Chord Grid',
    emptyTitle: 'Select a sample track above or upload an audio file to begin',
    emptyDesc:
      'Runs GPU-accelerated stem separation (Vocals / Strings / Piano / Bass), beat tracking, inversion-aware chord recognition, and Lead Sheet engraving.',
    // SheetViewer
    partSwitchLabel: 'Part:',
    partAll: 'Full Score (All Parts)',
    partNone: '(none)',
    partActiveTooltip: (label: string, notes: number, pct: string) =>
      `${label} part (${notes} phrase notes, energy share ${pct}%)`,
    partInactiveTooltip: (label: string) => `No prominent ${label} part detected in this track`,
    rendering: 'Rendering...',
    cursorFollowTitle: 'Auto-scroll to follow playback cursor',
    cursorFollowOn: 'Cursor Follow: ON',
    cursorFollowOff: 'Cursor Follow: OFF',
    exportMusicxml: 'Export MusicXML',
    sheetRenderError: 'Score rendering error: ',
    sheetRenderFailed: 'Failed to render score',
    // ChordTimeline
    chordGridTitle: 'Chord Progression (By Measure)',
    chordGridSummary: (total: number, inv: number) =>
      `${total} chords · ${inv} inversions/slashes · Click to seek · Shift+Click for A-B loop`,
    loopBadge: (a: number, b: number) => `Loop M${a}–M${b} (Click to clear)`,
    invLabels: {
      '1st': '1st Inv',
      '2nd': '2nd Inv',
      '3rd': '3rd Inv',
      slash: 'Slash',
    } as Record<string, string>,
    // AudioPlayer
    romanLabel: (roman: string) => `Roman: ${roman}`,
    waitingPlayback: 'Ready',
    measureLabel: (m: number) => `Measure ${m}`,
    playPauseTitle: 'Play / Pause',
    clearLoopTitle: 'Click to clear loop',
    stemOriginal: 'Original',
    stemVocals: 'Vocals',
    stemStrings: 'Strings',
    stemPiano: 'Piano',
    stemAccompaniment: 'Backing',
    playbackRateTitle: 'Playback speed (pitch-preserved)',
    // Parts
    partNames: {
      vocals: 'Vocals',
      strings: 'Strings',
      piano: 'Piano',
    } as Record<string, string>,
  },
} as const

export type Messages = (typeof MESSAGES)[Locale]

interface I18nContextValue {
  locale: Locale
  setLocale: (locale: Locale) => void
  toggleLocale: () => void
  t: Messages
  getPartLabel: (partId: string, fallback?: string) => string
}

const I18nContext = createContext<I18nContextValue | null>(null)

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [locale, setLocaleState] = useState<Locale>(detectInitialLocale)

  const setLocale = (next: Locale) => {
    setLocaleState(next)
    try {
      localStorage.setItem(STORAGE_KEY, next)
    } catch {
      // ignore storage errors
    }
  }

  const toggleLocale = () => setLocale(locale === 'zh' ? 'en' : 'zh')

  useEffect(() => {
    document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en'
    document.title = MESSAGES[locale].pageTitle
  }, [locale])

  const t = MESSAGES[locale]
  const getPartLabel = (partId: string, fallback?: string) =>
    t.partNames[partId] || fallback || partId

  return (
    <I18nContext.Provider value={{ locale, setLocale, toggleLocale, t, getPartLabel }}>
      {children}
    </I18nContext.Provider>
  )
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext)
  if (!ctx) throw new Error('useI18n must be used within I18nProvider')
  return ctx
}
