from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import DEVICE

_BEAT_MODEL = None


@dataclass
class MeasureSlot:
    measure: int  # 1-indexed
    start: float
    end: float
    beats: list[float]  # len == beats_per_measure (or rare transition bar)


@dataclass
class RhythmResult:
    bpm: float
    beats_per_measure: int
    beat_unit: int  # 4 for 4/4, 3/4; 8 for 6/8
    time_signature: str
    beats: list[float]
    downbeats: list[float]
    measures: list[MeasureSlot]

    def time_to_measure_beat(self, t: float) -> tuple[int, float]:
        """Map an audio timestamp (seconds) onto (measure_1idx, beat_offset_0idx)."""
        if not self.measures:
            return 1, 0.0
        if t <= self.measures[0].start:
            return 1, 0.0
        for m in self.measures:
            if m.start <= t < m.end:
                beat_times = m.beats + [m.end]
                for b_idx in range(len(m.beats)):
                    b_start = beat_times[b_idx]
                    b_end = beat_times[b_idx + 1]
                    if b_start <= t <= b_end:
                        frac = (t - b_start) / max(b_end - b_start, 1e-6)
                        return m.measure, float(b_idx) + min(max(frac, 0.0), 0.999)
                return m.measure, float(len(m.beats) - 1)
        last = self.measures[-1]
        return last.measure, float(self.beats_per_measure)


def _get_beat_model():
    global _BEAT_MODEL
    if _BEAT_MODEL is None:
        from beat_this.inference import File2Beats

        _BEAT_MODEL = File2Beats(checkpoint_path="final0", device=DEVICE, dbn=False)
    return _BEAT_MODEL


def _regularize_beats(raw_beats: list[float], duration: float) -> tuple[list[float], float]:
    """
    Clean raw beat timestamps:
      1. Drop glitch double-triggers closer than 0.55 * median_ibi.
      2. Fill missing beats across silent/rubato gaps > 1.65 * median_ibi.
      3. Extend cleanly to near track start/end if needed.
    """
    if len(raw_beats) < 4:
        ibi = 0.5
        return list(np.arange(0.0, duration, ibi)), ibi

    raw_ibis = np.diff(raw_beats)
    valid_ibis = raw_ibis[(raw_ibis >= 0.22) & (raw_ibis <= 1.8)]
    median_ibi = float(np.median(valid_ibis)) if len(valid_ibis) > 0 else 0.5

    # Step 1: Drop glitch triggers too close to the previous accepted beat
    deduped = [raw_beats[0]]
    for b in raw_beats[1:]:
        if b - deduped[-1] >= median_ibi * 0.55:
            deduped.append(b)

    # Recompute median_ibi after glitch removal
    ibis2 = np.diff(deduped)
    valid_ibis2 = ibis2[(ibis2 >= 0.22) & (ibis2 <= 1.8)]
    if len(valid_ibis2) > 0:
        median_ibi = float(np.median(valid_ibis2))

    # Step 2: Fill gaps where beats were missed (e.g. quiet intro / fermata)
    filled = [deduped[0]]
    for b in deduped[1:]:
        gap = b - filled[-1]
        if gap > median_ibi * 1.65:
            n_steps = max(2, int(round(gap / median_ibi)))
            for k in range(1, n_steps):
                filled.append(filled[-1] + gap / n_steps)
        filled.append(b)

    return filled, median_ibi


def _infer_meter(
    clean_beats: list[float],
    raw_downbeats: list[float],
    median_ibi: float,
) -> tuple[int, int, str]:
    """Infer beats_per_measure robustly, avoiding 2/4 mis-detection on 4/4 tracks."""
    if len(raw_downbeats) < 2 or len(clean_beats) < 8:
        return 4, 4, "4/4"

    beats_np = np.array(clean_beats)
    # Snap raw downbeats to nearest clean beat index
    db_indices: list[int] = []
    tol = median_ibi * 0.35
    for db in raw_downbeats:
        idx = int(np.argmin(np.abs(beats_np - db)))
        if abs(beats_np[idx] - db) <= tol:
            if not db_indices or idx != db_indices[-1]:
                db_indices.append(idx)

    diffs = [db_indices[i + 1] - db_indices[i] for i in range(len(db_indices) - 1)]
    diffs = [d for d in diffs if 2 <= d <= 8]
    if not diffs:
        return 4, 4, "4/4"

    counts = Counter(diffs)
    total = sum(counts.values())

    # Common beat_this artifact: marking both beat 1 and beat 3 as downbeats on 4/4 pieces
    # -> counts has lots of 2s and 4s. If 4-beat spans are >= 28% of total, prefer 4/4.
    if counts.get(4, 0) / total >= 0.28 and counts.most_common(1)[0][0] in (2, 4):
        return 4, 4, "4/4"

    top_meter = counts.most_common(1)[0][0]
    if top_meter == 6:
        return 6, 8, "6/8"
    if top_meter == 3:
        return 3, 4, "3/4"
    if top_meter == 2:
        # Even when top_meter is 2, check if 4-beat grouping is cleaner when BPM > 110
        if (60.0 / median_ibi) >= 105.0 and counts.get(4, 0) > 0:
            return 4, 4, "4/4"
        return 2, 4, "2/4"
    return 4, 4, "4/4"


def _track_downbeat_phases_viterbi(
    clean_beats: list[float],
    raw_downbeats: list[float],
    beats_per_measure: int,
    median_ibi: float,
) -> list[int]:
    """
    Use Viterbi decoding over beat positions [0 .. B-1] so measures strictly stay
    full length (B beats) without random 0.1s/1-beat/2-beat jumps, while still
    allowing genuine phase shifts if strong multi-bar downbeat evidence demands it.
    """
    n = len(clean_beats)
    B = beats_per_measure
    if n == 0:
        return []

    raw_db_np = np.array(raw_downbeats) if raw_downbeats else np.array([])
    tol = median_ibi * 0.30

    # Emission score: +1.0 for state 0 when a raw downbeat aligns with this beat
    has_db = np.zeros(n, dtype=np.float32)
    if len(raw_db_np) > 0:
        for i, bt in enumerate(clean_beats):
            if np.min(np.abs(raw_db_np - bt)) <= tol:
                has_db[i] = 1.0

    # Viterbi DP
    # Normal step: (s -> (s+1)%B) costs 0.
    # Irregular phase jump (e.g. a genuine 2/4 bar inside 4/4) costs -4.5,
    # meaning it requires ~5 consecutive bars of consistent downbeat disagreement to shift phase.
    jump_penalty = -4.5

    dp = np.full((n, B), -1e9, dtype=np.float32)
    back = np.zeros((n, B), dtype=np.int32)

    for s in range(B):
        dp[0, s] = 1.0 if (s == 0 and has_db[0] > 0) else 0.0

    for i in range(1, n):
        for s in range(B):
            emit = 1.0 if (s == 0 and has_db[i] > 0) else (-0.15 if (s != 0 and has_db[i] > 0) else 0.0)
            prev_normal = (s - 1) % B
            best_score = dp[i - 1, prev_normal]
            best_prev = prev_normal
            for p in range(B):
                if p == prev_normal:
                    continue
                cand = dp[i - 1, p] + jump_penalty
                if cand > best_score:
                    best_score = cand
                    best_prev = p
            dp[i, s] = best_score + emit
            back[i, s] = best_prev

    phases = [0] * n
    phases[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        phases[i] = int(back[i + 1, phases[i + 1]])

    return phases


def analyze_rhythm(wav_path: Path, duration: float) -> RhythmResult:
    model = _get_beat_model()
    beats_arr, downbeats_arr = model(str(wav_path))

    raw_beats = sorted(float(x) for x in beats_arr if 0.0 <= x <= duration)
    raw_downbeats = sorted(float(x) for x in downbeats_arr if 0.0 <= x <= duration)

    clean_beats, median_ibi = _regularize_beats(raw_beats, duration)
    bpm = round(60.0 / median_ibi, 1)

    beats_per_measure, beat_unit, time_signature = _infer_meter(
        clean_beats, raw_downbeats, median_ibi
    )

    phases = _track_downbeat_phases_viterbi(
        clean_beats, raw_downbeats, beats_per_measure, median_ibi
    )

    # Find indices where a new measure starts (phase == 0)
    bar_start_indices = [i for i, ph in enumerate(phases) if ph == 0]
    if not bar_start_indices:
        bar_start_indices = list(range(0, len(clean_beats), beats_per_measure))

    # Build clean, full-beat MeasureSlots
    measures: list[MeasureSlot] = []
    regular_downbeats: list[float] = []

    for b_idx, start_i in enumerate(bar_start_indices):
        if b_idx + 1 < len(bar_start_indices):
            end_i = bar_start_indices[b_idx + 1]
            m_beats = clean_beats[start_i:end_i]
            m_end = clean_beats[end_i]
        else:
            m_beats = clean_beats[start_i:]
            m_end = min(duration, m_beats[-1] + median_ibi)

        # Skip tiny trailing fragment (< half a bar)
        if len(m_beats) < max(1, beats_per_measure // 2):
            continue

        # Pad or normalize beat list to exact beats_per_measure for clean MusicXML alignment
        m_start = m_beats[0]
        if len(m_beats) != beats_per_measure:
            m_beats = [
                float(m_start + (m_end - m_start) * (k / beats_per_measure))
                for k in range(beats_per_measure)
            ]

        regular_downbeats.append(round(m_start, 4))
        measures.append(
            MeasureSlot(
                measure=len(measures) + 1,
                start=round(m_start, 4),
                end=round(m_end, 4),
                beats=[round(b, 4) for b in m_beats],
            )
        )

    return RhythmResult(
        bpm=bpm,
        beats_per_measure=beats_per_measure,
        beat_unit=beat_unit,
        time_signature=time_signature,
        beats=[round(b, 4) for b in clean_beats],
        downbeats=regular_downbeats,
        measures=measures,
    )
