from pathlib import Path

from music21 import chord as m21_chord
from music21 import clef, harmony, instrument, key, layout, metadata, meter, note, pitch, stream, tempo, tie

from app.pipeline.chords import ChordAnalysisResult, _to_m21_symbol
from app.pipeline.melody import ChordalNoteEvent, NoteEvent, PianoGrandStaffNotes
from app.pipeline.rhythm import RhythmResult
from app.schemas import ChordEvent

PART_META = {
    "vocals": ("Vocals", instrument.Vocalist),
    "strings": ("Strings", instrument.Violin),
    "piano": ("Piano", instrument.Piano),
}


def _spell_pitch(midi_num: int, use_flats: bool) -> pitch.Pitch:
    p = pitch.Pitch(midi=midi_num)
    if p.accidental is not None:
        if use_flats and p.accidental.name == "sharp":
            p = p.getEnharmonic()
        elif not use_flats and p.accidental.name == "flat":
            p = p.getEnharmonic()
    return p


def _split_duration_to_readable_chunks(slots: int, slots_per_beat: int) -> list[int]:
    if slots_per_beat == 4:
        allowed = [16, 12, 8, 6, 4, 3, 2, 1]
    elif slots_per_beat == 2:
        allowed = [8, 6, 4, 3, 2, 1]
    else:
        allowed = [4, 3, 2, 1]

    chunks: list[int] = []
    rem = slots
    while rem > 0:
        for a in allowed:
            if a <= rem:
                chunks.append(a)
                rem -= a
                break
    return chunks


def _split_run_with_metric_boundaries(
    start_slot: int,
    run_len: int,
    slots_per_measure: int,
    slots_per_beat: int,
    force_split_slots: set[int] | None = None,
) -> list[int]:
    """
    Split a contiguous run of slots into standard readable durations while respecting
    the half-measure boundary (invisible barline in 4/4) and any mid-bar chord-change slots.
    """
    end_slot = start_slot + run_len
    split_points: set[int] = set()

    # Keep a full-bar single event intact unless a mid-bar chord requires a clean anchor
    is_full_bar = start_slot == 0 and run_len == slots_per_measure
    if slots_per_measure % 2 == 0 and not is_full_bar:
        half = slots_per_measure // 2
        if start_slot < half < end_slot:
            split_points.add(half)

    if force_split_slots:
        for sp in force_split_slots:
            if start_slot < sp < end_slot:
                split_points.add(sp)

    boundaries = [start_slot] + sorted(split_points) + [end_slot]
    chunks: list[int] = []
    for a, b in zip(boundaries, boundaries[1:]):
        chunks.extend(_split_duration_to_readable_chunks(b - a, slots_per_beat))
    return chunks


def _apply_clean_beams(part: stream.Part) -> None:
    """Explicitly generate metric beams per measure so OSMD renders compact beamed groups."""
    for meas in part.getElementsByClass(stream.Measure):
        for elem in meas.notes:
            elem.beams = None
    try:
        part.makeBeams(inPlace=True)
    except Exception:
        pass


def _build_part_stream(
    part_id: str,
    rhythm: RhythmResult,
    chord_res: ChordAnalysisResult,
    melody_notes: list[NoteEvent],
    include_chords: bool,
    slots_per_beat: int = 2,
) -> stream.Part:
    part_name, inst_cls = PART_META.get(part_id, ("Lead Melody", instrument.Piano))
    part = stream.Part()
    part.id = part_id
    part.partName = part_name
    part.insert(0, inst_cls())

    beat_ql = 4.0 / rhythm.beat_unit
    slot_ql = beat_ql / slots_per_beat
    slots_per_measure = rhythm.beats_per_measure * slots_per_beat

    chords_by_measure: dict[int, list[ChordEvent]] = {}
    if include_chords:
        for c in chord_res.chords:
            chords_by_measure.setdefault(c.measure, []).append(c)

    total_measures = len(rhythm.measures)
    total_slots = total_measures * slots_per_measure
    grid_midi = [-1] * total_slots
    grid_onset = [False] * total_slots

    for n in melody_notes:
        m_start, b_start = rhythm.time_to_measure_beat(n.start)
        m_end, b_end = rhythm.time_to_measure_beat(n.end)

        s0 = int(round(((m_start - 1) * rhythm.beats_per_measure + b_start) * slots_per_beat))
        s1 = int(round(((m_end - 1) * rhythm.beats_per_measure + b_end) * slots_per_beat))
        s0 = max(0, min(total_slots - 1, s0))
        s1 = max(s0 + 1, min(total_slots, s1))

        grid_onset[s0] = True
        for s in range(s0, s1):
            grid_midi[s] = n.midi

    # Grid-level phrase cleanup:
    # 1. Absorb isolated 1-slot rests between two nearby melodic notes (makes phrases sing!)
    for s in range(1, total_slots - 1):
        if grid_midi[s] == -1 and grid_midi[s - 1] != -1 and grid_midi[s + 1] != -1:
            if abs(grid_midi[s - 1] - grid_midi[s + 1]) <= 9:
                grid_midi[s] = grid_midi[s - 1]
                grid_onset[s] = False

    # 2. Remove isolated 1-slot blip surrounded by rests on both sides (choppy noise)
    for s in range(1, total_slots - 1):
        if grid_midi[s] != -1 and grid_midi[s - 1] == -1 and grid_midi[s + 1] == -1:
            grid_midi[s] = -1
            grid_onset[s] = False

    m21_tonic = chord_res.key_tonic.replace("b", "-")
    key_obj = key.Key(m21_tonic, chord_res.key_mode)

    for m_idx in range(total_measures):
        m_num = m_idx + 1
        meas = stream.Measure(number=m_num)

        if m_num == 1:
            meas.insert(0, clef.TrebleClef())
            meas.insert(0, key_obj)
            meas.insert(0, meter.TimeSignature(rhythm.time_signature))
            if include_chords:
                meas.insert(0, tempo.MetronomeMark(number=round(rhythm.bpm)))
        elif m_idx % 4 == 0:
            meas.insert(0, layout.SystemLayout(isNew=True))

        meas_chords = chords_by_measure.get(m_num, []) if include_chords else []
        chord_split_slots: set[int] = set()
        for c in meas_chords:
            c_slot = int(round((c.beat - 1.0) * slots_per_beat))
            if 0 < c_slot < slots_per_measure:
                chord_split_slots.add(c_slot)

        base = m_idx * slots_per_measure
        s = 0
        while s < slots_per_measure:
            cur_pitch = grid_midi[base + s]
            run_len = 1
            while (
                s + run_len < slots_per_measure
                and grid_midi[base + s + run_len] == cur_pitch
                and not grid_onset[base + s + run_len]
            ):
                run_len += 1

            chunks = _split_run_with_metric_boundaries(
                start_slot=s,
                run_len=run_len,
                slots_per_measure=slots_per_measure,
                slots_per_beat=slots_per_beat,
                force_split_slots=chord_split_slots if cur_pitch == -1 else None,
            )
            cur_slot = s
            for c_idx, ch_slots in enumerate(chunks):
                ql = ch_slots * slot_ql
                if cur_pitch == -1:
                    elem = note.Rest(quarterLength=ql)
                else:
                    elem = note.Note(_spell_pitch(cur_pitch, chord_res.use_flats), quarterLength=ql)
                    if len(chunks) > 1:
                        if c_idx == 0:
                            elem.tie = tie.Tie("start")
                        elif c_idx == len(chunks) - 1:
                            elem.tie = tie.Tie("stop")
                        else:
                            elem.tie = tie.Tie("continue")
                meas.insert(cur_slot * slot_ql, elem)
                cur_slot += ch_slots

            s += run_len

        # Insert chord symbols AFTER notes/rests so meas.highestTime is never polluted
        for c in meas_chords:
            offset_ql = (c.beat - 1.0) * beat_ql
            try:
                m21_sym = _to_m21_symbol(c.symbol)
                cs = harmony.ChordSymbol(m21_sym)
                cs.figure = m21_sym
                meas.insert(offset_ql, cs)
            except Exception:
                pass

        part.append(meas)

    _apply_clean_beams(part)
    return part


def build_lead_sheet_musicxml(
    title: str,
    rhythm: RhythmResult,
    chord_res: ChordAnalysisResult,
    melody_notes: list[NoteEvent],
    output_xml_path: Path,
    part_id: str = "vocals",
    slots_per_beat: int = 2,
) -> Path:
    """Build a clean single-part Lead Sheet MusicXML with chord symbols above the staff."""
    score = stream.Score()
    score.insert(0, metadata.Metadata())
    part_label = PART_META.get(part_id, ("Lead", None))[0]
    score.metadata.title = f"{title} ({part_label})"
    score.metadata.composer = f"{chord_res.key_signature} · {rhythm.bpm} BPM"

    part = _build_part_stream(
        part_id=part_id,
        rhythm=rhythm,
        chord_res=chord_res,
        melody_notes=melody_notes,
        include_chords=True,
        slots_per_beat=slots_per_beat,
    )
    score.append(part)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(output_xml_path))
    return output_xml_path


def _build_chordal_part_stream(
    part_id: str,
    part_name: str,
    clef_cls,
    rhythm: RhythmResult,
    chord_res: ChordAnalysisResult,
    events: list[ChordalNoteEvent],
    include_chords: bool,
    slots_per_beat: int = 2,
    absorb_single_rests: bool = True,
) -> stream.Part:
    part = stream.Part()
    part.id = part_id
    part.partName = part_name
    part.insert(0, instrument.Piano())

    beat_ql = 4.0 / rhythm.beat_unit
    slot_ql = beat_ql / slots_per_beat
    slots_per_measure = rhythm.beats_per_measure * slots_per_beat

    chords_by_measure: dict[int, list[ChordEvent]] = {}
    if include_chords:
        for c in chord_res.chords:
            chords_by_measure.setdefault(c.measure, []).append(c)

    total_measures = len(rhythm.measures)
    total_slots = total_measures * slots_per_measure
    grid_midis: list[tuple[int, ...] | None] = [None] * total_slots
    grid_onset = [False] * total_slots

    for ev in events:
        if not ev.midis:
            continue
        m_start, b_start = rhythm.time_to_measure_beat(ev.start)
        m_end, b_end = rhythm.time_to_measure_beat(ev.end)

        s0 = int(round(((m_start - 1) * rhythm.beats_per_measure + b_start) * slots_per_beat))
        s1 = int(round(((m_end - 1) * rhythm.beats_per_measure + b_end) * slots_per_beat))
        s0 = max(0, min(total_slots - 1, s0))
        s1 = max(s0 + 1, min(total_slots, s1))

        tup = tuple(sorted(set(ev.midis)))
        grid_onset[s0] = True
        for s in range(s0, s1):
            grid_midis[s] = tup

    if absorb_single_rests:
        for s in range(1, total_slots - 1):
            if grid_midis[s] is None and grid_midis[s - 1] is not None and grid_midis[s + 1] is not None:
                if abs(grid_midis[s - 1][-1] - grid_midis[s + 1][-1]) <= 9:
                    grid_midis[s] = grid_midis[s - 1]
                    grid_onset[s] = False
        for s in range(1, total_slots - 1):
            if grid_midis[s] is not None and grid_midis[s - 1] is None and grid_midis[s + 1] is None:
                grid_midis[s] = None
                grid_onset[s] = False

    m21_tonic = chord_res.key_tonic.replace("b", "-")
    key_obj = key.Key(m21_tonic, chord_res.key_mode)

    for m_idx in range(total_measures):
        m_num = m_idx + 1
        meas = stream.Measure(number=m_num)

        if m_num == 1:
            meas.insert(0, clef_cls())
            meas.insert(0, key_obj)
            meas.insert(0, meter.TimeSignature(rhythm.time_signature))
            if include_chords:
                meas.insert(0, tempo.MetronomeMark(number=round(rhythm.bpm)))
        elif m_idx % 4 == 0:
            meas.insert(0, layout.SystemLayout(isNew=True))

        meas_chords = chords_by_measure.get(m_num, []) if include_chords else []
        chord_split_slots: set[int] = set()
        for c in meas_chords:
            c_slot = int(round((c.beat - 1.0) * slots_per_beat))
            if 0 < c_slot < slots_per_measure:
                chord_split_slots.add(c_slot)

        base = m_idx * slots_per_measure
        s = 0
        while s < slots_per_measure:
            cur_tup = grid_midis[base + s]
            run_len = 1
            while (
                s + run_len < slots_per_measure
                and grid_midis[base + s + run_len] == cur_tup
                and not grid_onset[base + s + run_len]
            ):
                run_len += 1

            chunks = _split_run_with_metric_boundaries(
                start_slot=s,
                run_len=run_len,
                slots_per_measure=slots_per_measure,
                slots_per_beat=slots_per_beat,
                force_split_slots=chord_split_slots if cur_tup is None else None,
            )
            cur_slot = s
            for c_idx, ch_slots in enumerate(chunks):
                ql = ch_slots * slot_ql
                if cur_tup is None:
                    elem = note.Rest(quarterLength=ql)
                elif len(cur_tup) == 1:
                    elem = note.Note(_spell_pitch(cur_tup[0], chord_res.use_flats), quarterLength=ql)
                else:
                    pitches = [_spell_pitch(m, chord_res.use_flats) for m in cur_tup]
                    elem = m21_chord.Chord(pitches, quarterLength=ql)

                if cur_tup is not None and len(chunks) > 1:
                    if c_idx == 0:
                        elem.tie = tie.Tie("start")
                    elif c_idx == len(chunks) - 1:
                        elem.tie = tie.Tie("stop")
                    else:
                        elem.tie = tie.Tie("continue")
                meas.insert(cur_slot * slot_ql, elem)
                cur_slot += ch_slots

            s += run_len

        # Insert chord symbols AFTER notes/rests so meas.highestTime is never polluted
        for c in meas_chords:
            offset_ql = (c.beat - 1.0) * beat_ql
            try:
                m21_sym = _to_m21_symbol(c.symbol)
                cs = harmony.ChordSymbol(m21_sym)
                cs.figure = m21_sym
                meas.insert(offset_ql, cs)
            except Exception:
                pass

        part.append(meas)

    _apply_clean_beams(part)
    return part


def build_piano_grand_staff_musicxml(
    title: str,
    rhythm: RhythmResult,
    chord_res: ChordAnalysisResult,
    grand_notes: PianoGrandStaffNotes,
    output_xml_path: Path,
    slots_per_beat: int = 2,
) -> Path:
    """
    Build a 2-staff Piano Grand Staff MusicXML (Treble RH chordal + Bass LH root skeleton)
    joined by a brace StaffGroup with chord symbols above the treble staff.
    """
    score = stream.Score()
    score.insert(0, metadata.Metadata())
    score.metadata.title = f"{title} (Piano Grand Staff)"
    score.metadata.composer = f"{chord_res.key_signature} · {rhythm.bpm} BPM"

    rh_part = _build_chordal_part_stream(
        part_id="piano_rh",
        part_name="Piano (R.H.)",
        clef_cls=clef.TrebleClef,
        rhythm=rhythm,
        chord_res=chord_res,
        events=grand_notes.right_hand,
        include_chords=True,
        slots_per_beat=slots_per_beat,
        absorb_single_rests=True,
    )
    lh_part = _build_chordal_part_stream(
        part_id="piano_lh",
        part_name="Piano (L.H.)",
        clef_cls=clef.BassClef,
        rhythm=rhythm,
        chord_res=chord_res,
        events=grand_notes.left_hand,
        include_chords=False,
        slots_per_beat=slots_per_beat,
        absorb_single_rests=False,
    )

    score.append(rh_part)
    score.append(lh_part)
    score.insert(
        0,
        layout.StaffGroup(
            [rh_part, lh_part],
            name="Piano",
            abbreviation="Pno.",
            symbol="brace",
            barTogether=True,
        ),
    )

    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(output_xml_path))
    return output_xml_path


def build_multi_part_musicxml(
    title: str,
    rhythm: RhythmResult,
    chord_res: ChordAnalysisResult,
    parts_notes: list[tuple[str, list[NoteEvent]]],
    output_xml_path: Path,
    piano_grand_notes: PianoGrandStaffNotes | None = None,
    slots_per_beat: int = 2,
) -> Path:
    """
    Build a combined multi-part Lead Sheet MusicXML (e.g., Vocals + Strings + Piano Grand Staff)
    with chord symbols cleanly above the top staff.
    """
    score = stream.Score()
    score.insert(0, metadata.Metadata())
    score.metadata.title = title
    score.metadata.composer = f"{chord_res.key_signature} · {rhythm.bpm} BPM"

    staff_idx = 0
    for part_id, notes in parts_notes:
        if part_id == "piano" and piano_grand_notes is not None:
            rh_part = _build_chordal_part_stream(
                part_id="piano_rh",
                part_name="Piano (R.H.)",
                clef_cls=clef.TrebleClef,
                rhythm=rhythm,
                chord_res=chord_res,
                events=piano_grand_notes.right_hand,
                include_chords=(staff_idx == 0),
                slots_per_beat=slots_per_beat,
                absorb_single_rests=True,
            )
            lh_part = _build_chordal_part_stream(
                part_id="piano_lh",
                part_name="Piano (L.H.)",
                clef_cls=clef.BassClef,
                rhythm=rhythm,
                chord_res=chord_res,
                events=piano_grand_notes.left_hand,
                include_chords=False,
                slots_per_beat=slots_per_beat,
                absorb_single_rests=False,
            )
            score.append(rh_part)
            score.append(lh_part)
            score.insert(
                0,
                layout.StaffGroup(
                    [rh_part, lh_part],
                    name="Piano",
                    abbreviation="Pno.",
                    symbol="brace",
                    barTogether=True,
                ),
            )
            staff_idx += 2
        else:
            part = _build_part_stream(
                part_id=part_id,
                rhythm=rhythm,
                chord_res=chord_res,
                melody_notes=notes,
                include_chords=(staff_idx == 0),
                slots_per_beat=slots_per_beat,
            )
            score.append(part)
            staff_idx += 1

    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(output_xml_path))
    return output_xml_path
