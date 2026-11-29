from pathlib import Path
from typing import Callable, Literal, Optional

from app.pipeline.audio_io import prepare_audio
from app.pipeline.chords import analyze_chords
from app.pipeline.engraver import (
    build_lead_sheet_musicxml,
    build_multi_part_musicxml,
    build_piano_grand_staff_musicxml,
)
from app.pipeline.melody import NoteEvent, extract_melody, extract_piano_grand_staff
from app.pipeline.rhythm import analyze_rhythm
from app.pipeline.separation import separate_and_route
from app.schemas import AnalysisMetadata, AnalysisResult, AudioUrls, MeasureTiming, PartInfo

ProgressCallback = Callable[[int, str], None]


def run_analysis_pipeline(
    job_id: str,
    input_audio_path: Path,
    title: str,
    work_dir: Path,
    mode: Literal["auto", "vocal", "instrumental"] = "auto",
    slots_per_beat: int = 2,
    on_progress: Optional[ProgressCallback] = None,
) -> AnalysisResult:
    def report(pct: int, stage: str) -> None:
        if on_progress:
            on_progress(pct, stage)

    work_dir.mkdir(parents=True, exist_ok=True)

    report(5, "预处理音频格式 (FFmpeg)")
    wav_44k, _, duration = prepare_audio(input_audio_path, work_dir)

    report(20, "高精度声部分离 (BS-RoFormer 人声 + HTDemucs-6s 乐器 + 静音门控)")
    sep = separate_and_route(wav_44k, work_dir, mode=mode)

    report(42, "节拍与小节规整分析 (Beat This! GPU)")
    rhythm = analyze_rhythm(wav_44k, duration)

    report(58, "和弦、转位低音与调性级数分析 (BTC + Bass)")
    chord_wav = (
        sep.accompaniment_wav_path
        if (sep.has_vocals and sep.accompaniment_wav_path)
        else wav_44k
    )
    chord_res = analyze_chords(
        chord_wav,
        rhythm,
        bass_wav_path=sep.bass_wav_path,
        max_chords_per_measure=2,
    )

    # Extract melodies per separated stem (Vocals / Strings / Piano)
    part_infos: list[PartInfo] = []
    active_parts_notes: list[tuple[str, list[NoteEvent]]] = []
    piano_grand_notes = None

    for idx, stem in enumerate(sep.stems):
        pct = 68 + idx * 8
        if stem.active:
            part_xml_name = f"part_{stem.part_id}.musicxml"
            if stem.part_id == "piano":
                report(pct, "提取「钢琴」双手大谱表 (Transkun V2 + 和弦约束)")
                piano_grand_notes = extract_piano_grand_staff(stem.wav_path, rhythm, chord_res)
                build_piano_grand_staff_musicxml(
                    title=title,
                    rhythm=rhythm,
                    chord_res=chord_res,
                    grand_notes=piano_grand_notes,
                    output_xml_path=work_dir / part_xml_name,
                    slots_per_beat=slots_per_beat,
                )
                notes = piano_grand_notes.lead_notes
                note_count = len(piano_grand_notes.right_hand) + len(piano_grand_notes.left_hand)
            else:
                report(pct, f"提取「{stem.label}」声部旋律 (FCPE)")
                notes = extract_melody(stem.wav_path, part_id=stem.part_id)
                build_lead_sheet_musicxml(
                    title=title,
                    rhythm=rhythm,
                    chord_res=chord_res,
                    melody_notes=notes,
                    output_xml_path=work_dir / part_xml_name,
                    part_id=stem.part_id,
                    slots_per_beat=slots_per_beat,
                )
                note_count = len(notes)
            active_parts_notes.append((stem.part_id, notes))
            part_infos.append(
                PartInfo(
                    id=stem.part_id,
                    label=stem.label,
                    active=True,
                    energy_ratio=stem.energy_ratio,
                    note_count=note_count,
                    musicxml_url=f"/api/files/{job_id}/{part_xml_name}",
                    audio_url=f"/api/files/{job_id}/{stem.part_id}.mp3",
                )
            )
        else:
            part_infos.append(
                PartInfo(
                    id=stem.part_id,
                    label=stem.label,
                    active=False,
                    energy_ratio=stem.energy_ratio,
                    note_count=0,
                    musicxml_url=None,
                    audio_url=f"/api/files/{job_id}/{stem.part_id}.mp3",
                )
            )

    report(93, "生成多声部合谱五线谱 Lead Sheet (MusicXML)")
    xml_path = work_dir / "lead_sheet.musicxml"
    if active_parts_notes:
        build_multi_part_musicxml(
            title=title,
            rhythm=rhythm,
            chord_res=chord_res,
            parts_notes=active_parts_notes,
            output_xml_path=xml_path,
            piano_grand_notes=piano_grand_notes,
            slots_per_beat=slots_per_beat,
        )
    else:
        build_lead_sheet_musicxml(
            title=title,
            rhythm=rhythm,
            chord_res=chord_res,
            melody_notes=[],
            output_xml_path=xml_path,
            part_id="vocals",
            slots_per_beat=slots_per_beat,
        )

    chords_by_measure = {}
    for c in chord_res.chords:
        chords_by_measure.setdefault(c.measure, []).append(c)

    measures_payload = [
        MeasureTiming(
            measure=m.measure,
            start=m.start,
            end=m.end,
            beats=m.beats,
            chords=chords_by_measure.get(m.measure, []),
        )
        for m in rhythm.measures
    ]

    result = AnalysisResult(
        job_id=job_id,
        metadata=AnalysisMetadata(
            title=title,
            duration=round(duration, 2),
            bpm=rhythm.bpm,
            time_signature=rhythm.time_signature,
            key_signature=chord_res.key_signature,
            has_vocals=sep.has_vocals,
            vocal_ratio=sep.vocal_ratio,
            melody_source=sep.melody_source,
            measure_count=len(rhythm.measures),
            chord_model=chord_res.model_used,
        ),
        measures=measures_payload,
        chords=chord_res.chords,
        parts=part_infos,
        musicxml_url=f"/api/files/{job_id}/lead_sheet.musicxml",
        audio_urls=AudioUrls(
            original=f"/api/files/{job_id}/original.mp3",
            vocals=f"/api/files/{job_id}/vocals.mp3" if sep.vocals_mp3_path else None,
            strings=f"/api/files/{job_id}/strings.mp3" if sep.strings_mp3_path else None,
            piano=f"/api/files/{job_id}/piano.mp3" if sep.piano_mp3_path else None,
            accompaniment=f"/api/files/{job_id}/accompaniment.mp3" if sep.accompaniment_mp3_path else None,
        ),
    )

    (work_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    report(100, "分析完成")
    return result
