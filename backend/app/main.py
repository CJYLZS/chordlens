import re
import shutil
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import DATA_DIR, DEVICE, OUTPUT_DIR, UPLOAD_DIR
from app.jobs import job_manager
from app.schemas import JobStatus

app = FastAPI(title="Chord & Melody Lead Sheet Analyzer", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIO_EXTS = {".flac", ".mp3", ".wav", ".m4a", ".ogg", ".aac"}


@app.get("/api/health")
def health():
    return {"status": "ok", "device": DEVICE}


@app.get("/api/samples")
def list_samples():
    """List test audio files placed in workspace data/ directory."""
    samples = []
    if DATA_DIR.exists():
        for p in sorted(DATA_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                samples.append(
                    {
                        "filename": p.name,
                        "title": p.stem,
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                    }
                )
    return {"samples": samples}


@app.post("/api/analyze/sample", response_model=JobStatus)
def analyze_sample(
    filename: str = Form(...),
    mode: Literal["auto", "vocal", "instrumental"] = Form("auto"),
    slots_per_beat: int = Form(2),
    force: bool = Form(False),
):
    target = (DATA_DIR / filename).resolve()
    if not target.exists() or target.parent != DATA_DIR.resolve():
        raise HTTPException(status_code=404, detail="Sample file not found")

    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", target.stem.lower())
    job_id = f"sample_{slug}_{mode}_{slots_per_beat}"
    if force:
        res_file = OUTPUT_DIR / job_id / "result.json"
        if res_file.exists():
            res_file.unlink()

    return job_manager.submit(
        input_audio_path=target,
        title=target.stem,
        mode=mode,
        slots_per_beat=slots_per_beat,
        job_id=job_id,
    )


@app.post("/api/analyze/upload", response_model=JobStatus)
async def analyze_upload(
    file: UploadFile = File(...),
    mode: Literal["auto", "vocal", "instrumental"] = Form("auto"),
    slots_per_beat: int = Form(2),
):
    suffix = Path(file.filename or "audio.mp3").suffix.lower()
    if suffix not in AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {suffix}")

    jid = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{jid}{suffix}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    title = Path(file.filename or "Untitled").stem
    return job_manager.submit(
        input_audio_path=dest,
        title=title,
        mode=mode,
        slots_per_beat=slots_per_beat,
        job_id=jid,
    )


@app.get("/api/jobs", response_model=list[JobStatus])
def list_jobs():
    return job_manager.list_jobs()


@app.get("/api/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/files/{job_id}/{filename}")
def get_output_file(job_id: str, filename: str):
    allowed = {
        "lead_sheet.musicxml",
        "part_vocals.musicxml",
        "part_strings.musicxml",
        "part_piano.musicxml",
        "original.mp3",
        "vocals.mp3",
        "strings.mp3",
        "piano.mp3",
        "accompaniment.mp3",
        "result.json",
    }
    if filename not in allowed:
        raise HTTPException(status_code=403, detail="File not allowed")
    path = (OUTPUT_DIR / job_id / filename).resolve()
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = "application/xml" if filename.endswith(".musicxml") else None
    return FileResponse(path, media_type=media_type, filename=filename)
