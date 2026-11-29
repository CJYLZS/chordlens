from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import median_filter, uniform_filter1d

from app.config import DEVICE

_FCPE_MODEL = None
_TRANSKUN_MODEL = None


@dataclass
class NoteEvent:
    start: float  # seconds
    end: float  # seconds
    midi: int  # MIDI pitch 0-127
    confidence: float  # 0.0-1.0


@dataclass
class ChordalNoteEvent:
    start: float  # seconds
    end: float  # seconds
    midis: list[int]  # sorted ascending MIDI pitches (1 to 3 notes)
    confidence: float


@dataclass
class PianoGrandStaffNotes:
    right_hand: list[ChordalNoteEvent]
    left_hand: list[ChordalNoteEvent]
    lead_notes: list[NoteEvent]  # monophonic RH lead for combined score


def _get_fcpe_model():
    global _FCPE_MODEL
    if _FCPE_MODEL is None:
        import torchfcpe

        _FCPE_MODEL = torchfcpe.spawn_bundled_infer_model(device=DEVICE)
    return _FCPE_MODEL


def _get_transkun_model():
    global _TRANSKUN_MODEL
    if _TRANSKUN_MODEL is None:
        import moduleconf

        pretrained_dir = resources.files("transkun").joinpath("pretrained")
        weight_path = str(pretrained_dir.joinpath("2.0.pt"))
        conf_path = str(pretrained_dir.joinpath("2.0.conf"))

        conf_manager = moduleconf.parseFromFile(conf_path)
        TransKun = conf_manager["Model"].module.TransKun
        conf = conf_manager["Model"].config

        checkpoint = torch.load(weight_path, map_location=DEVICE, weights_only=False)
        model = TransKun(conf=conf).to(DEVICE)
        state = checkpoint.get("best_state_dict", checkpoint.get("state_dict"))
        model.load_state_dict(state, strict=False)
        model.eval()
        _TRANSKUN_MODEL = model
    return _TRANSKUN_MODEL


def _extract_with_fcpe(
    wav_path: Path,
    f0_min: float,
    f0_max: float,
    min_midi: int,
    max_midi: int,
    min_note_sec: float = 0.11,
    same_pitch_gap: float = 0.15,
    legato_gap: float = 0.22,
    median_win: int = 7,
    fcpe_threshold: float = 0.008,
    adaptive_dynamic: bool = False,
) -> list[NoteEvent]:
    """
    High-precision monophonic singing/strings melody transcription using FCPE (CUDA).
    Eliminates vibrato jitter via median filtering, respects silence gates strictly
    (no ghost notes in quiet intros), and segments smooth musical phrases.
    """
    sr = 16000
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    if len(y) < sr * 0.2:
        return []

    model = _get_fcpe_model()
    hop_size = 160  # 10ms per frame at 16kHz
    frame_sec = hop_size / sr

    # Process in 60s chunks to keep VRAM super light even on long symphonies
    chunk_samples = sr * 60
    f0_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start_i in range(0, len(y), chunk_samples):
            chunk = y[start_i : start_i + chunk_samples]
            if len(chunk) < 400:
                continue
            wav_t = torch.from_numpy(chunk).float().unsqueeze(0).unsqueeze(-1).to(DEVICE)
            f0_t = model.infer(
                wav_t,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=fcpe_threshold,
                f0_min=f0_min,
                f0_max=f0_max,
                interp_uv=False,
                output_interp_target_length=int(np.ceil(len(chunk) / hop_size)),
            )
            f0_chunks.append(f0_t.squeeze().cpu().numpy())

    f0 = np.concatenate(f0_chunks, axis=0)
    n_frames = len(f0)

    # Energy mask aligned to 10ms frames (adaptive local window for wide-dynamic orchestral strings)
    rms = librosa.feature.rms(y=y, frame_length=hop_size * 4, hop_length=hop_size)[0]
    min_len = min(n_frames, len(rms))
    f0 = f0[:min_len]
    rms = rms[:min_len]

    nonzero_rms = rms[rms > 1e-4]
    if len(nonzero_rms) == 0:
        return []
    if adaptive_dynamic:
        # Local 6-second sliding energy floor so quiet pp orchestral passages are preserved
        local_env = uniform_filter1d(rms, size=600)
        global_floor = max(float(np.percentile(nonzero_rms, 8)) * 0.45, 6e-4)
        energy_thresh = np.maximum(local_env * 0.18, global_floor)
    else:
        energy_thresh = max(float(np.percentile(nonzero_rms, 15)) * 0.6, 1e-3)

    voiced = (f0 > f0_min * 0.95) & (f0 < f0_max * 1.05) & (rms >= energy_thresh)
    midi_float = np.zeros(min_len, dtype=np.float32)
    midi_float[voiced] = librosa.hz_to_midi(f0[voiced])

    # Vibrato-resistant median smoothing within voiced segments
    midi_int = np.full(min_len, -1, dtype=int)
    i = 0
    while i < min_len:
        if voiced[i]:
            j = i
            while j < min_len and voiced[j]:
                j += 1
            seg = midi_float[i:j]
            if len(seg) >= 3:
                w = min(median_win, len(seg) if len(seg) % 2 == 1 else len(seg) - 1)
                if w >= 3:
                    seg = median_filter(seg, size=w)
            rounded = np.round(seg).astype(int)
            rounded = np.where((rounded >= min_midi) & (rounded <= max_midi), rounded, -1)
            midi_int[i:j] = rounded
            i = j
        else:
            i += 1

    # Reconstruct note events from stabilized semitone sequence
    notes: list[NoteEvent] = []
    cur_m = -1
    cur_start = 0
    for idx in range(min_len):
        m = int(midi_int[idx])
        if m != cur_m:
            if cur_m != -1:
                dur = (idx - cur_start) * frame_sec
                if dur >= 0.06:
                    notes.append(
                        NoteEvent(
                            start=cur_start * frame_sec,
                            end=idx * frame_sec,
                            midi=cur_m,
                            confidence=0.9,
                        )
                    )
            cur_m = m
            cur_start = idx
    if cur_m != -1 and (min_len - cur_start) * frame_sec >= 0.06:
        notes.append(
            NoteEvent(
                start=cur_start * frame_sec,
                end=min_len * frame_sec,
                midi=cur_m,
                confidence=0.9,
            )
        )

    return _polish_melody_phrases(
        notes,
        min_note_sec=min_note_sec,
        same_pitch_gap=same_pitch_gap,
        legato_gap=legato_gap,
        max_legato_interval=9,
    )


def _run_transkun_raw(wav_path: Path) -> list[NoteEvent]:
    """Run Transkun V2 once on GPU and return all raw piano notes across the full keyboard."""
    import soxr

    model = _get_transkun_model()
    audio, fs = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=-1)

    if fs != model.fs:
        audio = soxr.resample(audio, fs, model.fs)

    with torch.no_grad():
        x = torch.from_numpy(audio.astype(np.float32)).to(DEVICE)
        notes_est = model.transcribe(x, discardSecondHalf=False)

    raw_notes: list[NoteEvent] = []
    for n in notes_est:
        pitch = int(n.pitch)
        vel = float(getattr(n, "velocity", 64))
        start_t = float(n.start)
        end_t = float(n.end)
        if 28 <= pitch <= 103 and vel >= 20 and (end_t - start_t) >= 0.055:
            raw_notes.append(
                NoteEvent(
                    start=start_t,
                    end=end_t,
                    midi=pitch,
                    confidence=min(vel / 100.0, 1.0),
                )
            )
    return raw_notes


def _chord_allowed_pcs(chord_symbol: str) -> tuple[set[int], int | None, int | None]:
    """
    Return (allowed_pitch_classes, root_pc, bass_pc) for a chord symbol like 'B/D#', 'G#m7'.
    """
    from app.pipeline.chords import NOTE_TO_PC, QUALITY_INTERVALS, _parse_root_and_quality

    if not chord_symbol or chord_symbol == "N":
        return set(), None, None

    main_part = chord_symbol.split("/", 1)[0]
    bass_part = chord_symbol.split("/", 1)[1] if "/" in chord_symbol else ""
    root_name, qual = _parse_root_and_quality(main_part)
    root_pc = NOTE_TO_PC.get(root_name)
    if root_pc is None:
        return set(), None, None

    bass_pc = NOTE_TO_PC.get(bass_part, root_pc) if bass_part else root_pc
    intervals = [0] + [iv for iv, _ in QUALITY_INTERVALS.get(qual, [(4, "1st"), (7, "2nd")])]
    pcs = {(root_pc + iv) % 12 for iv in intervals}
    pcs.add(bass_pc)
    return pcs, root_pc, bass_pc


def _extract_piano_with_transkun(wav_path: Path) -> list[NoteEvent]:
    """Extract monophonic right-hand melody line via Transkun V2."""
    all_notes = _run_transkun_raw(wav_path)
    rh_raw = [n for n in all_notes if 60 <= n.midi <= 96 and n.confidence >= 0.28]
    if not rh_raw:
        return []
    mono = _skyline_select(rh_raw)
    return _polish_melody_phrases(
        mono,
        min_note_sec=0.11,
        same_pitch_gap=0.14,
        legato_gap=0.18,
        max_legato_interval=9,
    )


def extract_piano_grand_staff(
    wav_path: Path,
    rhythm,
    chord_res,
) -> PianoGrandStaffNotes:
    """
    Build a clean, playable Piano Grand Staff from Transkun V2:
      - Right Hand (Treble): Lead melody enriched with chord-constrained homophonic
        harmony tones (max 3 notes per chord, <= 1 octave span, no 2nd clashes).
      - Left Hand (Bass): Clean root/inversion bass skeleton aligned to chord slots
        (whole/half notes), emitted only when piano is actually active in that slot.
    """
    try:
        all_notes = _run_transkun_raw(wav_path)
    except Exception as exc:
        print(f"[melody] Transkun V2 unavailable for Grand Staff ({exc}), falling back to FCPE.")
        lead = extract_melody(wav_path, part_id="piano")
        return PianoGrandStaffNotes(
            right_hand=[ChordalNoteEvent(n.start, n.end, [n.midi], n.confidence) for n in lead],
            left_hand=[],
            lead_notes=lead,
        )

    rh_raw = [n for n in all_notes if 57 <= n.midi <= 96 and n.confidence >= 0.22]
    lh_raw = [n for n in all_notes if 36 <= n.midi <= 59 and n.confidence >= 0.22]

    # 1. Right Hand: extract polished lead melody, then attach chord-constrained harmony tones
    rh_lead = _polish_melody_phrases(
        _skyline_select(rh_raw) if rh_raw else [],
        min_note_sec=0.06,
        same_pitch_gap=0.14,
        legato_gap=0.18,
        max_legato_interval=9,
    )

    def _find_chord_at(t: float) -> str:
        for c in chord_res.chords:
            if c.start <= t < c.end:
                return c.symbol
        return "N"

    rh_chordal: list[ChordalNoteEvent] = []
    for lead_n in rh_lead:
        sym = _find_chord_at((lead_n.start + lead_n.end) * 0.5)
        allowed_pcs, _, _ = _chord_allowed_pcs(sym)

        voicing = [lead_n.midi]
        if allowed_pcs:
            # Find strong supporting piano tones sounding at lead_n's onset within 1 octave below
            cands: list[NoteEvent] = []
            for r in rh_raw:
                if r.midi >= lead_n.midi - 2 or r.midi < lead_n.midi - 12:
                    continue
                if r.confidence < 0.36:
                    continue
                # Simultaneous onset (±70ms) or sustained across onset
                onset_close = abs(r.start - lead_n.start) <= 0.07
                sustaining = r.start <= lead_n.start + 0.04 and r.end >= lead_n.start + 0.10
                if (onset_close or sustaining) and (r.midi % 12) in allowed_pcs:
                    cands.append(r)

            # Pick up to 2 strongest distinct pitches that don't clash by minor/major 2nd
            cands.sort(key=lambda x: (-x.confidence, -x.midi))
            for c in cands:
                if len(voicing) >= 3:
                    break
                if all(abs(c.midi - existing) >= 3 for existing in voicing):
                    voicing.append(c.midi)

        voicing.sort()
        rh_chordal.append(
            ChordalNoteEvent(
                start=lead_n.start,
                end=lead_n.end,
                midis=voicing,
                confidence=lead_n.confidence,
            )
        )

    # 2. Left Hand: clean bass skeleton aligned strictly to chord slots (half/whole notes)
    lh_chordal: list[ChordalNoteEvent] = []
    for c in chord_res.chords:
        allowed_pcs, root_pc, bass_pc = _chord_allowed_pcs(c.symbol)
        if bass_pc is None:
            continue

        # Check if piano is genuinely playing in this chord slot (either LH or RH active)
        slot_lh = [
            n for n in lh_raw if min(n.end, c.end) - max(n.start, c.start) >= 0.05
        ]
        slot_rh = [
            n for n in rh_raw if min(n.end, c.end) - max(n.start, c.start) >= 0.05
        ]
        if not slot_lh and not slot_rh:
            continue

        # Choose natural bass octave (C2=36 .. B3=59) closest to detected LH register (default ~45 = A2)
        target_center = float(np.median([n.midi for n in slot_lh])) if slot_lh else 45.0
        octave_cands = [p for p in range(36, 56) if p % 12 == bass_pc]
        if not octave_cands:
            continue
        bass_midi = min(octave_cands, key=lambda p: abs(p - target_center))
        lh_voicing = [bass_midi]

        # Optionally add a clean fifth (or octave) if Transkun detected harmonic support in LH
        fifth_midi = bass_midi + 7
        if (
            fifth_midi <= 59
            and (fifth_midi % 12) in allowed_pcs
            and any(n.midi % 12 == fifth_midi % 12 for n in slot_lh)
        ):
            lh_voicing.append(fifth_midi)
        elif bass_midi + 12 <= 59 and any(n.midi == bass_midi + 12 for n in slot_lh):
            lh_voicing.append(bass_midi + 12)

        lh_chordal.append(
            ChordalNoteEvent(
                start=c.start,
                end=c.end,
                midis=sorted(lh_voicing),
                confidence=0.9,
            )
        )

    return PianoGrandStaffNotes(
        right_hand=rh_chordal,
        left_hand=lh_chordal,
        lead_notes=rh_lead,
    )


def _skyline_select(notes: list[NoteEvent]) -> list[NoteEvent]:
    notes = sorted(notes, key=lambda n: (n.start, -n.midi))
    max_t = max(n.end for n in notes)
    step = 0.04
    n_frames = int(np.ceil(max_t / step)) + 1

    frame_cands: list[list[NoteEvent]] = [[] for _ in range(n_frames)]
    for n in notes:
        i0 = max(0, int(n.start / step))
        i1 = min(n_frames - 1, int(n.end / step))
        for idx in range(i0, i1 + 1):
            frame_cands[idx].append(n)

    sel_midi = np.full(n_frames, -1, dtype=int)
    sel_conf = np.zeros(n_frames, dtype=np.float32)
    prev_midi = -1

    for i in range(n_frames):
        cands = frame_cands[i]
        if not cands:
            continue
        if len(cands) == 1:
            best = cands[0]
        else:
            def _score(n: NoteEvent) -> float:
                pitch_norm = (n.midi - 55) / 36.0
                s = 0.58 * pitch_norm + 0.42 * n.confidence
                if prev_midi != -1:
                    dist = abs(n.midi - prev_midi)
                    if dist == 0:
                        s += 0.45
                    elif dist <= 5:
                        s += 0.20
                    elif dist > 12:
                        s -= 0.35
                return s

            best = max(cands, key=_score)
        sel_midi[i] = best.midi
        sel_conf[i] = best.confidence
        prev_midi = best.midi

    mono: list[NoteEvent] = []
    cur_m = -1
    cur_start = 0.0
    confs: list[float] = []
    for i in range(n_frames):
        m = int(sel_midi[i])
        t = i * step
        if m != cur_m:
            if cur_m != -1 and (t - cur_start) >= 0.08:
                mono.append(NoteEvent(cur_start, t, cur_m, float(np.mean(confs))))
            cur_m = m
            cur_start = t
            confs = [float(sel_conf[i])] if m != -1 else []
        elif m != -1:
            confs.append(float(sel_conf[i]))
    if cur_m != -1 and (n_frames * step - cur_start) >= 0.08:
        mono.append(NoteEvent(cur_start, n_frames * step, cur_m, float(np.mean(confs))))
    return mono


def _polish_melody_phrases(
    notes: list[NoteEvent],
    min_note_sec: float,
    same_pitch_gap: float,
    legato_gap: float,
    max_legato_interval: int,
) -> list[NoteEvent]:
    if not notes:
        return []

    # 1. Suppress isolated short octave-jump glitches
    for i in range(1, len(notes) - 1):
        prev_n, cur_n, next_n = notes[i - 1], notes[i], notes[i + 1]
        if (cur_n.end - cur_n.start) <= 0.35 and abs(prev_n.midi - next_n.midi) <= 5:
            if cur_n.midi - prev_n.midi >= 10 and cur_n.midi - next_n.midi >= 10:
                cur_n.midi -= 12
            elif cur_n.midi - prev_n.midi <= -10 and cur_n.midi - next_n.midi <= -10:
                cur_n.midi += 12

    # 2. Merge consecutive same-pitch notes across short breaths/dips
    merged: list[NoteEvent] = []
    for n in notes:
        if merged and merged[-1].midi == n.midi and (n.start - merged[-1].end) <= same_pitch_gap:
            merged[-1].end = n.end
            merged[-1].confidence = max(merged[-1].confidence, n.confidence)
        else:
            merged.append(n)

    # 3. Drop micro-fragments shorter than min_note_sec
    pruned = [n for n in merged if (n.end - n.start) >= min_note_sec]

    # 4. Legato gap bridging inside smooth phrases
    for i in range(len(pruned) - 1):
        cur_n, nxt_n = pruned[i], pruned[i + 1]
        gap = nxt_n.start - cur_n.end
        if 0.0 < gap <= legato_gap and abs(nxt_n.midi - cur_n.midi) <= max_legato_interval:
            cur_n.end = nxt_n.start

    return pruned


def extract_melody(
    wav_path: Path,
    part_id: Literal["vocals", "strings", "piano"] = "vocals",
) -> list[NoteEvent]:
    """
    Dispatch each stem to its specialized SOTA transcription model on GPU:
      - vocals  -> FCPE (high-precision singing voice F0 + vibrato smoothing)
      - piano   -> Transkun V2 (SOTA Neural Semi-CRF piano transcription)
      - strings -> FCPE (smooth bowed-string lead melody tracking)
    """
    if part_id == "piano":
        try:
            return _extract_piano_with_transkun(wav_path)
        except Exception as exc:
            print(f"[melody] Transkun V2 failed ({exc}), falling back to FCPE.")
            return _extract_with_fcpe(
                wav_path,
                f0_min=261.6,  # C4
                f0_max=2093.0,  # C7
                min_midi=60,
                max_midi=96,
                min_note_sec=0.11,
                same_pitch_gap=0.14,
                legato_gap=0.18,
                median_win=5,
            )

    if part_id == "strings":
        return _extract_with_fcpe(
            wav_path,
            f0_min=196.0,  # G3
            f0_max=2093.0,  # C7
            min_midi=55,
            max_midi=96,
            min_note_sec=0.09,
            same_pitch_gap=0.18,
            legato_gap=0.24,
            median_win=7,
            fcpe_threshold=0.005,
            adaptive_dynamic=True,
        )

    # Default: vocals
    return _extract_with_fcpe(
        wav_path,
        f0_min=110.0,  # A2
        f0_max=1046.5,  # C6
        min_midi=48,
        max_midi=84,
        min_note_sec=0.11,
        same_pitch_gap=0.16,
        legato_gap=0.22,
        median_win=9,
    )
