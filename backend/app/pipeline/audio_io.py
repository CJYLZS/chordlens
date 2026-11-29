import subprocess
from pathlib import Path
import soundfile as sf


def prepare_audio(input_path: Path, work_dir: Path) -> tuple[Path, Path, float]:
    """
    Convert arbitrary audio (flac/mp3/wav/m4a) to:
      1. 44.1kHz stereo WAV for Demucs / MIR models
      2. 192kbps MP3 for fast browser playback
    Returns (wav_44k_path, mp3_path, duration_seconds).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    wav_path = work_dir / "original_44k.wav"
    mp3_path = work_dir / "original.mp3"

    if not wav_path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(input_path),
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    if not mp3_path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-b:a",
                "192k",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    info = sf.info(str(wav_path))
    return wav_path, mp3_path, float(info.duration)


def wav_to_mp3(wav_path: Path, mp3_path: Path) -> Path:
    if not mp3_path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(wav_path),
                "-b:a",
                "192k",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return mp3_path
