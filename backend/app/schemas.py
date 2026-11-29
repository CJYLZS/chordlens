from typing import Literal, Optional
from pydantic import BaseModel


class ChordEvent(BaseModel):
    measure: int
    beat: float  # 1-indexed beat inside measure
    start: float  # seconds
    end: float  # seconds
    symbol: str  # e.g. "Cmaj7", "B/D#", "Dm/F"
    roman: str = ""  # e.g. "Imaj7", "I6", "i64"
    bass: str = ""  # non-root bass note if inverted/slash, e.g. "D#"
    inversion: str = ""  # "", "1st", "2nd", "3rd", "slash"


class MeasureTiming(BaseModel):
    measure: int  # 1-indexed
    start: float
    end: float
    beats: list[float]  # beat timestamps in seconds
    chords: list[ChordEvent]


class AnalysisMetadata(BaseModel):
    title: str
    duration: float
    bpm: float
    time_signature: str
    key_signature: str
    has_vocals: bool
    vocal_ratio: float
    melody_source: Literal["vocals", "full_mix", "other"]
    measure_count: int
    chord_model: str


class AudioUrls(BaseModel):
    original: str
    vocals: Optional[str] = None
    strings: Optional[str] = None
    piano: Optional[str] = None
    accompaniment: Optional[str] = None


class PartInfo(BaseModel):
    id: Literal["vocals", "strings", "piano"]
    label: str
    active: bool
    energy_ratio: float
    note_count: int
    musicxml_url: Optional[str] = None
    audio_url: Optional[str] = None


class AnalysisResult(BaseModel):
    job_id: str
    metadata: AnalysisMetadata
    measures: list[MeasureTiming]
    chords: list[ChordEvent]
    parts: list[PartInfo] = []
    musicxml_url: str
    audio_urls: AudioUrls


class JobStatus(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: int  # 0-100
    stage: str
    error: Optional[str] = None
    result: Optional[AnalysisResult] = None
