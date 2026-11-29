from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
from music21 import harmony as m21_harmony
from music21 import key as m21_key
from music21 import roman as m21_roman

from app.pipeline.rhythm import RhythmResult
from app.schemas import ChordEvent

_BTC_MODEL = None
_BTC_FAILED = False

PITCH_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PITCH_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

NOTE_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

# Semitone intervals (relative to root) for inversion identification
QUALITY_INTERVALS: dict[str, list[tuple[int, str]]] = {
    "": [(4, "1st"), (7, "2nd")],
    "m": [(3, "1st"), (7, "2nd")],
    "dim": [(3, "1st"), (6, "2nd")],
    "aug": [(4, "1st"), (8, "2nd")],
    "sus2": [(2, "1st"), (7, "2nd")],
    "sus4": [(5, "1st"), (7, "2nd")],
    "7": [(4, "1st"), (7, "2nd"), (10, "3rd")],
    "maj7": [(4, "1st"), (7, "2nd"), (11, "3rd")],
    "m7": [(3, "1st"), (7, "2nd"), (10, "3rd")],
    "mMaj7": [(3, "1st"), (7, "2nd"), (11, "3rd")],
    "dim7": [(3, "1st"), (6, "2nd"), (9, "3rd")],
    "m7b5": [(3, "1st"), (6, "2nd"), (10, "3rd")],
    "6": [(4, "1st"), (7, "2nd"), (9, "3rd")],
    "m6": [(3, "1st"), (7, "2nd"), (9, "3rd")],
}

# Standard chord templates (12-bin chroma) for robust HMM fallback
_TEMPLATES = {
    "": [1.0, 0, 0, 0, 0.85, 0, 0, 0.9, 0, 0, 0, 0],
    "m": [1.0, 0, 0, 0.85, 0, 0, 0, 0.9, 0, 0, 0, 0],
    "7": [1.0, 0, 0, 0, 0.8, 0, 0, 0.85, 0, 0, 0.65, 0],
    "maj7": [1.0, 0, 0, 0, 0.8, 0, 0, 0.85, 0, 0, 0, 0.65],
    "m7": [1.0, 0, 0, 0.8, 0, 0, 0, 0.85, 0, 0, 0.65, 0],
}


@dataclass
class RawChordSpan:
    start: float
    end: float
    symbol: str  # normalized display symbol, e.g. "Am7", "C", "G7", "N"


@dataclass
class ChordAnalysisResult:
    chords: list[ChordEvent]
    key_signature: str  # e.g. "C major", "A minor"
    key_tonic: str
    key_mode: str  # "major" or "minor"
    use_flats: bool
    model_used: str


def _normalize_btc_label(raw: str) -> str:
    """Convert Harte/BTC chord labels like 'A#:min7', 'C:maj', 'G:7', 'N' to clean display symbols."""
    label = raw.strip()
    if not label or label.upper() in ("N", "X", "NONE", "NC"):
        return "N"

    bass = ""
    if "/" in label:
        label, bass_part = label.split("/", 1)
        if bass_part and bass_part[0].upper() in "ABCDEFG":
            bass = "/" + bass_part

    if ":" not in label:
        return label + bass

    root, qual = label.split(":", 1)
    qual_lower = qual.lower()
    if qual_lower in ("maj", ""):
        q = ""
    elif qual_lower == "min":
        q = "m"
    elif qual_lower == "min7":
        q = "m7"
    elif qual_lower == "maj7":
        q = "maj7"
    elif qual_lower == "7":
        q = "7"
    elif qual_lower == "dim":
        q = "dim"
    elif qual_lower == "dim7":
        q = "dim7"
    elif qual_lower == "hdim7":
        q = "m7b5"
    elif qual_lower == "aug":
        q = "aug"
    elif qual_lower == "sus4":
        q = "sus4"
    elif qual_lower == "sus2":
        q = "sus2"
    elif qual_lower == "minmaj7":
        q = "mMaj7"
    elif qual_lower == "maj6":
        q = "6"
    elif qual_lower == "min6":
        q = "m6"
    else:
        q = qual_lower

    return f"{root}{q}{bass}"


def _parse_root_and_quality(symbol: str) -> tuple[str, str]:
    base = symbol.split("/", 1)[0]
    if len(base) >= 2 and base[1] in ("#", "b"):
        return base[:2], base[2:]
    return base[:1], base[1:]


def _respell_note_for_key(note_name: str, use_flats: bool) -> str:
    pc = NOTE_TO_PC.get(note_name)
    if pc is None:
        return note_name
    return (PITCH_NAMES_FLAT if use_flats else PITCH_NAMES_SHARP)[pc]


def _respell_chord_for_key(symbol: str, use_flats: bool) -> str:
    """Prefer Bb/Eb/Ab in flat keys and F#/C#/G# in sharp keys."""
    if symbol == "N" or not symbol:
        return "N"

    def _convert_part(part: str) -> str:
        if len(part) >= 2 and part[1] in ("#", "b"):
            return _respell_note_for_key(part[:2], use_flats) + part[2:]
        return part

    if "/" in symbol:
        main, bass = symbol.split("/", 1)
        return f"{_convert_part(main)}/{_convert_part(bass)}"
    return _convert_part(symbol)


def _predict_btc(wav_path: Path) -> list[RawChordSpan] | None:
    global _BTC_MODEL, _BTC_FAILED
    if _BTC_FAILED:
        return None
    try:
        if _BTC_MODEL is None:
            from transformers import AutoModel

            _BTC_MODEL = AutoModel.from_pretrained(
                "puar-playground/btc-chord", trust_remote_code=True
            )
        preds = _BTC_MODEL.predict(str(wav_path))
        spans: list[RawChordSpan] = []
        for item in preds:
            start = float(item.get("start", 0.0))
            end = float(item.get("end", start))
            raw_chord = str(item.get("chord", "N"))
            spans.append(RawChordSpan(start=start, end=end, symbol=_normalize_btc_label(raw_chord)))
        return spans
    except Exception as exc:
        print(f"[chords] BTC model unavailable ({exc}), falling back to CQT-HMM chord recognizer.")
        _BTC_FAILED = True
        return None


def _predict_cqt_hmm(wav_path: Path) -> list[RawChordSpan]:
    """Robust HPSS + CQT Chroma + Viterbi HMM chord recognizer (60 chord classes)."""
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    y_harm = librosa.effects.harmonic(y, margin=3.0)
    hop_length = 2048
    chroma = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=36,
        norm=2,
    )

    labels: list[str] = []
    template_mat = []
    for root_idx, root_name in enumerate(PITCH_NAMES_SHARP):
        for qual, vec in _TEMPLATES.items():
            rotated = np.roll(np.array(vec, dtype=np.float32), root_idx)
            rotated = rotated / (np.linalg.norm(rotated) + 1e-8)
            weight = 1.0 if qual in ("", "m") else 0.94
            template_mat.append(rotated * weight)
            labels.append(f"{root_name}{qual}")

    W = np.stack(template_mat, axis=0)
    scores = W @ chroma

    temp = 0.08
    exp_s = np.exp((scores - np.max(scores, axis=0, keepdims=True)) / temp)
    probs = exp_s / (np.sum(exp_s, axis=0, keepdims=True) + 1e-8)

    k_states = len(labels)
    self_trans = 0.92
    trans = np.full((k_states, k_states), (1.0 - self_trans) / (k_states - 1), dtype=np.float32)
    np.fill_diagonal(trans, self_trans)

    path = librosa.sequence.viterbi(probs, trans)
    times = librosa.frames_to_time(np.arange(len(path) + 1), sr=sr, hop_length=hop_length)

    spans: list[RawChordSpan] = []
    cur_idx = int(path[0])
    cur_start = float(times[0])
    for t_idx in range(1, len(path)):
        if int(path[t_idx]) != cur_idx:
            spans.append(RawChordSpan(start=cur_start, end=float(times[t_idx]), symbol=labels[cur_idx]))
            cur_idx = int(path[t_idx])
            cur_start = float(times[t_idx])
    spans.append(RawChordSpan(start=cur_start, end=float(times[-1]), symbol=labels[cur_idx]))
    return spans


def _compute_bass_profile(
    wav_path: Path,
    bass_wav_path: Optional[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute low-frequency (C1..B3, 32.7Hz..247Hz) pitch-class energy over time
    from Demucs bass stem (blended lightly with full mix low-end for orchestral bassoons/cellos).
    Returns (bass_pc_matrix [12, T], frame_energy [T], frame_times [T]).
    """
    sr = 22050
    hop_length = 1024

    def _low_cqt_pc(path: Path) -> tuple[np.ndarray, np.ndarray]:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        # 36 semitones starting at C1 (32.703 Hz) up to B3 (246.94 Hz)
        cqt = np.abs(
            librosa.cqt(
                y=y,
                sr=sr,
                hop_length=hop_length,
                fmin=float(librosa.note_to_hz("C1")),
                n_bins=36,
                bins_per_octave=12,
            )
        )
        # Weight lower octaves stronger so true bass fundamental dominates over overtones:
        # Octave 1 (C1-B1): 1.0, Octave 2 (C2-B2): 0.9, Octave 3 (C3-B3): 0.35
        oct_weights = np.concatenate(
            [np.full(12, 1.0), np.full(12, 0.9), np.full(12, 0.35)]
        )[:, None]
        weighted = (cqt ** 1.5) * oct_weights
        # Fold 3 octaves into 12 pitch classes (C=0 .. B=11)
        pc = weighted[0:12] + weighted[12:24] + weighted[24:36]
        energy = np.sum(pc, axis=0)
        return pc, energy

    if bass_wav_path and bass_wav_path.exists():
        pc_bass, e_bass = _low_cqt_pc(bass_wav_path)
        pc_mix, e_mix = _low_cqt_pc(wav_path)
        n_frames = min(pc_bass.shape[1], pc_mix.shape[1])
        pc_bass = pc_bass[:, :n_frames]
        pc_mix = pc_mix[:, :n_frames]
        # Normalize each before blending so Demucs bass stem dominates (75%),
        # while orchestral low strings/winds in full mix still contribute (25%)
        scale_b = float(np.median(e_bass[:n_frames]) + 1e-8)
        scale_m = float(np.median(e_mix[:n_frames]) + 1e-8)
        pc = 0.75 * (pc_bass / scale_b) + 0.25 * (pc_mix / scale_m)
    else:
        pc, e_mix = _low_cqt_pc(wav_path)
        pc = pc / float(np.median(e_mix) + 1e-8)

    frame_energy = np.sum(pc, axis=0)
    frame_times = librosa.frames_to_time(np.arange(pc.shape[1]), sr=sr, hop_length=hop_length)
    return pc, frame_energy, frame_times


def _detect_inversion_for_slot(
    chord_symbol: str,
    s_start: float,
    s_end: float,
    bass_pc_mat: np.ndarray,
    bass_energy: np.ndarray,
    bass_times: np.ndarray,
    global_median_energy: float,
    use_flats: bool,
) -> tuple[str, str, str]:
    """
    Inspect the bass register in [s_start, s_end] and determine whether the chord
    is in root position, an inversion (1st/2nd/3rd), or a slash-bass chord.
    Returns (final_symbol, bass_note, inversion_tag).
    """
    if not chord_symbol or chord_symbol == "N" or "/" in chord_symbol:
        return chord_symbol, "", ""

    root_name, qual = _parse_root_and_quality(chord_symbol)
    root_pc = NOTE_TO_PC.get(root_name)
    if root_pc is None:
        return chord_symbol, "", ""

    mask = (bass_times >= s_start) & (bass_times < s_end)
    if not np.any(mask):
        return chord_symbol, "", ""

    slot_energy = float(np.mean(bass_energy[mask]))
    # Skip inversion detection on quiet / a-cappella / high-register-only passages
    if slot_energy < global_median_energy * 0.35:
        return chord_symbol, "", ""

    vec = np.mean(bass_pc_mat[:, mask], axis=1)  # (12,)
    total = float(np.sum(vec) + 1e-8)
    probs = vec / total

    best_pc = int(np.argmax(probs))
    if best_pc == root_pc:
        return chord_symbol, "", ""

    best_p = float(probs[best_pc])
    root_p = float(probs[root_pc])

    # Check if best_pc is a chord tone (true inversion) vs non-chord tone (slash bass)
    interval = (best_pc - root_pc) % 12
    inv_map = dict(QUALITY_INTERVALS.get(qual, [(4, "1st"), (3, "1st"), (7, "2nd")]))

    bass_name = (PITCH_NAMES_FLAT if use_flats else PITCH_NAMES_SHARP)[best_pc]

    if interval in inv_map:
        # True chord inversion (e.g. 1st inv B/D#, 2nd inv B/F#, 3rd inv G7/F)
        # Be slightly stricter on 2nd inversion (5th in bass) because the 5th is the 3rd harmonic of root!
        is_fifth = interval == 7
        ratio_thresh = 1.55 if is_fifth else 1.25
        min_prob = 0.28 if is_fifth else 0.22
        if best_p >= min_prob and best_p >= root_p * ratio_thresh:
            return f"{chord_symbol}/{bass_name}", bass_name, inv_map[interval]
    else:
        # Non-chord-tone slash bass (e.g. C/B, E/F#, Dm/C) — require high confidence
        if best_p >= 0.30 and best_p >= root_p * 1.70:
            return f"{chord_symbol}/{bass_name}", bass_name, "slash"

    return chord_symbol, "", ""


def _estimate_key_from_audio(wav_path: Path) -> tuple[str, str, bool]:
    """Estimate musical key using Krumhansl-Schmuckler correlation on harmonic chroma."""
    y, sr = librosa.load(str(wav_path), sr=22050, mono=True)
    y_harm = librosa.effects.harmonic(y, margin=2.0)
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, bins_per_octave=36)
    profile = np.mean(chroma, axis=1)
    profile = profile / (np.sum(profile) + 1e-8)

    maj_prof = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    min_prof = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    maj_prof = (maj_prof - maj_prof.mean()) / maj_prof.std()
    min_prof = (min_prof - min_prof.mean()) / min_prof.std()
    p_norm = (profile - profile.mean()) / (profile.std() + 1e-8)

    best_score = -1e9
    best_tonic_idx = 0
    best_mode = "major"
    for i in range(12):
        s_maj = float(np.dot(p_norm, np.roll(maj_prof, i)))
        if s_maj > best_score:
            best_score = s_maj
            best_tonic_idx = i
            best_mode = "major"
        s_min = float(np.dot(p_norm, np.roll(min_prof, i)))
        if s_min > best_score:
            best_score = s_min
            best_tonic_idx = i
            best_mode = "minor"

    flat_major_indices = {1, 3, 5, 8, 10}
    flat_minor_indices = {0, 2, 5, 7, 10}
    use_flats = (
        best_tonic_idx in flat_major_indices
        if best_mode == "major"
        else best_tonic_idx in flat_minor_indices
    )
    names = PITCH_NAMES_FLAT if use_flats else PITCH_NAMES_SHARP
    tonic = names[best_tonic_idx]
    return tonic, best_mode, use_flats


def _to_m21_symbol(symbol: str) -> str:
    """Convert display chord symbol (e.g. Bbm7/F) to music21 ChordSymbol figure (B-m7/F)."""
    if not symbol or symbol == "N":
        return ""
    parts = symbol.split("/", 1)
    converted = []
    for p in parts:
        if len(p) >= 2 and p[1] == "b":
            converted.append(p[0] + "-" + p[2:])
        else:
            converted.append(p)
    return "/".join(converted)


def _compute_roman(symbol: str, tonic: str, mode: str) -> str:
    if not symbol or symbol == "N":
        return ""
    try:
        m21_tonic = tonic.replace("b", "-")
        k_obj = m21_key.Key(m21_tonic, mode)
        cs = m21_harmony.ChordSymbol(_to_m21_symbol(symbol))
        rn = m21_roman.romanNumeralFromChord(cs, k_obj)
        return str(rn.figure)
    except Exception:
        return ""


def analyze_chords(
    wav_path: Path,
    rhythm: RhythmResult,
    bass_wav_path: Optional[Path] = None,
    max_chords_per_measure: int = 2,
) -> ChordAnalysisResult:
    """
    Recognize chords (BTC-Transformer + Bass-Aware Inversion/Slash Detector),
    align them cleanly to beat/half-measure slots, and compute key + Roman numerals.
    """
    raw_spans = _predict_btc(wav_path)
    if raw_spans is not None and len(raw_spans) > 0:
        model_used = "BTC-Transformer + Bass-Inversion"
    else:
        raw_spans = _predict_cqt_hmm(wav_path)
        model_used = "CQT-HMM + Bass-Inversion"

    tonic, mode, use_flats = _estimate_key_from_audio(wav_path)
    key_sig_str = f"{tonic} {mode}"

    bass_pc_mat, bass_energy, bass_times = _compute_bass_profile(wav_path, bass_wav_path)
    global_median_energy = float(np.median(bass_energy)) if len(bass_energy) > 0 else 0.0

    raw_events: list[ChordEvent] = []
    for m in rhythm.measures:
        n_beats = len(m.beats)
        if n_beats == 4 and max_chords_per_measure >= 2:
            slot_ranges = [(0, m.beats[0], m.beats[2]), (2, m.beats[2], m.end)]
        elif n_beats == 6 and max_chords_per_measure >= 2:
            slot_ranges = [(0, m.beats[0], m.beats[3]), (3, m.beats[3], m.end)]
        else:
            slot_ranges = [(0, m.start, m.end)]

        for beat_0idx, s_start, s_end in slot_ranges:
            dur_by_chord: Counter[str] = Counter()
            for sp in raw_spans:
                ov_start = max(sp.start, s_start)
                ov_end = min(sp.end, s_end)
                if ov_end > ov_start:
                    dur_by_chord[sp.symbol] += ov_end - ov_start

            if not dur_by_chord:
                best_chord = "N"
            else:
                non_n = {k: v for k, v in dur_by_chord.items() if k != "N"}
                slot_len = max(s_end - s_start, 1e-6)
                if non_n:
                    top_c, top_d = max(non_n.items(), key=lambda kv: kv[1])
                    best_chord = top_c if (top_d / slot_len) >= 0.35 else "N"
                else:
                    best_chord = "N"

            if best_chord != "N":
                best_chord = _respell_chord_for_key(best_chord, use_flats)
                final_symbol, bass_note, inv_tag = _detect_inversion_for_slot(
                    chord_symbol=best_chord,
                    s_start=s_start,
                    s_end=s_end,
                    bass_pc_mat=bass_pc_mat,
                    bass_energy=bass_energy,
                    bass_times=bass_times,
                    global_median_energy=global_median_energy,
                    use_flats=use_flats,
                )
                raw_events.append(
                    ChordEvent(
                        measure=m.measure,
                        beat=float(beat_0idx + 1),
                        start=round(s_start, 4),
                        end=round(s_end, 4),
                        symbol=final_symbol,
                        roman=_compute_roman(final_symbol, tonic, mode),
                        bass=bass_note,
                        inversion=inv_tag,
                    )
                )

    # Merge consecutive identical chords within the same measure
    merged: list[ChordEvent] = []
    for ev in raw_events:
        if (
            merged
            and merged[-1].symbol == ev.symbol
            and abs(ev.start - merged[-1].end) < 0.15
            and ev.measure == merged[-1].measure
        ):
            merged[-1].end = ev.end
        else:
            merged.append(ev)

    return ChordAnalysisResult(
        chords=merged,
        key_signature=key_sig_str,
        key_tonic=tonic,
        key_mode=mode,
        use_flats=use_flats,
        model_used=model_used,
    )
