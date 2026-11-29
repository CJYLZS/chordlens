import json
import threading
import uuid
from pathlib import Path
from typing import Literal

from app.config import OUTPUT_DIR
from app.pipeline.orchestrator import run_analysis_pipeline
from app.schemas import AnalysisResult, JobStatus


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, JobStatus] = {}
        self._lock = threading.Lock()
        self._load_cached_jobs()

    def _load_cached_jobs(self) -> None:
        for child in OUTPUT_DIR.iterdir():
            res_file = child / "result.json"
            if child.is_dir() and res_file.exists():
                try:
                    res = AnalysisResult.model_validate_json(res_file.read_text(encoding="utf-8"))
                    self._jobs[res.job_id] = JobStatus(
                        job_id=res.job_id,
                        status="completed",
                        progress=100,
                        stage="分析完成",
                        result=res,
                    )
                except Exception:
                    pass

    def list_jobs(self) -> list[JobStatus]:
        with self._lock:
            return list(self._jobs.values())

    def get_job(self, job_id: str) -> JobStatus | None:
        with self._lock:
            return self._jobs.get(job_id)

    def submit(
        self,
        input_audio_path: Path,
        title: str,
        mode: Literal["auto", "vocal", "instrumental"] = "auto",
        slots_per_beat: int = 2,
        job_id: str | None = None,
    ) -> JobStatus:
        jid = job_id or uuid.uuid4().hex[:12]
        work_dir = OUTPUT_DIR / jid
        res_file = work_dir / "result.json"

        # If a deterministic job_id (like preset sample) already succeeded, return cached immediately
        if job_id and res_file.exists():
            try:
                cached = AnalysisResult.model_validate_json(res_file.read_text(encoding="utf-8"))
                status = JobStatus(
                    job_id=jid,
                    status="completed",
                    progress=100,
                    stage="已加载缓存结果",
                    result=cached,
                )
                with self._lock:
                    self._jobs[jid] = status
                return status
            except Exception:
                pass

        status = JobStatus(
            job_id=jid,
            status="queued",
            progress=0,
            stage="任务排队中...",
        )
        with self._lock:
            self._jobs[jid] = status

        def _worker() -> None:
            def _on_progress(pct: int, stage: str) -> None:
                with self._lock:
                    j = self._jobs[jid]
                    j.status = "processing"
                    j.progress = pct
                    j.stage = stage

            try:
                result = run_analysis_pipeline(
                    job_id=jid,
                    input_audio_path=input_audio_path,
                    title=title,
                    work_dir=work_dir,
                    mode=mode,
                    slots_per_beat=slots_per_beat,
                    on_progress=_on_progress,
                )
                with self._lock:
                    self._jobs[jid] = JobStatus(
                        job_id=jid,
                        status="completed",
                        progress=100,
                        stage="分析完成",
                        result=result,
                    )
            except Exception as exc:
                with self._lock:
                    self._jobs[jid] = JobStatus(
                        job_id=jid,
                        status="failed",
                        progress=0,
                        stage="分析失败",
                        error=str(exc),
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return status


job_manager = JobManager()
