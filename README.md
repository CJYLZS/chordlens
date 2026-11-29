<div align="center">

# ChordLens

**Local GPU-Accelerated Music Analysis & Multi-Part Lead Sheet Learning Tool**

English | [简体中文](./README.zh-CN.md)

</div>

---

ChordLens is a local GPU-accelerated MIR (Music Information Retrieval) web application built with **FastAPI + PyTorch CUDA** and **React + OpenSheetMusicDisplay (OSMD)**. Drop in any song — vocal pop, ballads, or pure orchestral/symphonic music — and ChordLens separates stems, tracks elastic beats & downbeats, recognizes chords with bass-aware inversions, transcribes multi-part melodies and a two-hand Piano Grand Staff, and renders clean 4-bars-per-line Lead Sheet notation synced with a multi-stem practice player.

## Features

- **Two-Stage High-Precision Stem Separation**
  - **Stage 1**: `BS-RoFormer` (`audio-separator` on CUDA) cleanly separates vocals from pure instrumental backing, paired with a smooth frame-level noise gate to eliminate intro/interlude bleed.
  - **Stage 2**: `BS-RoFormer-SW` (6-stem, MVSEP Piano SDR ~7.8 dB, with `HTDemucs-6s` fallback) splits the clean instrumental into **Strings**, **Piano**, and **Bass** stems for dedicated transcription and isolated playback.
- **Elastic Beat & Measure Tracking**
  - Powered by `beat_this` (CPJKU), enhanced with beat regularization, meter inference, and **1D Viterbi downbeat phase tracking** to eliminate irregular micro-bars while naturally handling orchestral rubato.
- **Chord, Inversion & Roman Numeral Analysis**
  - `BTC-Transformer` (170-class large vocabulary, with CQT-HMM fallback) + **Bass-Aware Inversion & Slash Chord Detection** on the separated bass stem (detecting 1st/2nd/3rd inversions & slash chords such as `B/D#`, `F#7/E`, `Dm/F`) + Krumhansl-Schmuckler key estimation and `music21` Roman numerals.
- **Specialized Multi-Part Transcription & Clean MusicXML Engraving**
  - **Vocals & Strings**: `FCPE` (`torchfcpe`) 10ms F0 tracking with silence masking, vibrato-resistant median smoothing, octave-jump suppression, and legato phrase bridging.
  - **Piano Grand Staff**: `Transkun V2` piano transcription with chord-constrained right-hand homophonic voicings (treble clef) and left-hand root/fifth/octave bass skeleton (bass clef).
  - **Engraving-Grade MusicXML**: Automatic mid-measure (beat-3 in 4/4) and chord-boundary duration splitting with explicit metric beaming (`music21`), exporting both individual parts and a combined multi-part Lead Sheet.
- **Interactive Web Practice UI (Bilingual: EN / 中文)**
  - **Sheet Music View**: OSMD SVG rendering with consistent **4 measures per line**, baseline-aligned non-overlapping chord symbols, part switcher (**Full Score / Vocals / Strings / Piano**), live cursor sync, zoom, and MusicXML export.
  - **Chord Grid View**: 4-bars-per-row progression grid highlighting slash bass notes and inversion badges, click-to-seek, and `Shift + Click` A-B loop selection.
  - **Multi-Stem Practice Player**: Seamless switching across **Original / Vocals / Strings / Piano / Backing** + pitch-preserved `0.5x–1.0x` playback speed and A-B looping.

## Pipeline Architecture

```text
Audio Input (FLAC / MP3 / WAV / M4A)
   │
   ├─► Stage 1: BS-RoFormer (CUDA) + Noise Gate ──► Vocals Stem & Clean Instrumental
   ├─► Stage 2: BS-RoFormer-SW 6-stem (CUDA)    ──► Strings, Piano, Bass Stems
   ├─► Rhythm:  Beat This! + 1D Viterbi Phase   ──► Beats, Downbeats, Measures, BPM
   ├─► Chords:  BTC-Transformer + Bass CQT      ──► Chords, Inversions/Slashes, Key, Roman Numerals
   ├─► Melody:  FCPE (Vocals/Strings) + Transkun V2 (Piano Grand Staff)
   └─► Engraver: music21 (Metric Splitting + Beaming) ──► MusicXML ──► OSMD Web Viewer
```

## Prerequisites

- **Python 3.11+** (managed via [`uv`](https://docs.astral.sh/uv/))
- **NVIDIA GPU with CUDA** (8 GB+ VRAM recommended; verified on RTX 4070 Ti SUPER 16 GB)
- **Node.js 20+** & **FFmpeg** available on `PATH`

## Quick Start

### 1. Install Dependencies

```bash
# Backend
cd backend
uv sync

# Frontend
cd ../frontend
npm install
```

### 2. Start Backend Server (FastAPI on port `8010`)

```bash
cd backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload
```

### 3. Start Frontend Dev Server (Vite React on port `5173`)

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173` in your browser. Place sample audio files into `data/` or upload any audio file directly in the web UI.

### 4. CLI Analysis (Optional)

```bash
cd backend
uv run python scripts/run_cli.py ../data/your_song.flac
```

## Tech Stack

- **Backend**: FastAPI, PyTorch (CUDA), `audio-separator` (`BS-RoFormer`), `demucs` (`htdemucs_6s`), `beat_this`, `transformers` (`puar-playground/btc-chord`), `torchfcpe`, `transkun`, `music21`, `librosa`
- **Frontend**: React 18, TypeScript, Vite 5, `opensheetmusicdisplay` (OSMD), `lucide-react`

## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see the [LICENSE](./LICENSE) file for details.
