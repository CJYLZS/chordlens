from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import binary_closing, binary_dilation, uniform_filter1d

from app.config import DEVICE, OUTPUT_DIR
from app.pipeline.audio_io import wav_to_mp3

_DEMUCS_MODEL = None
_ROFORMER_SEP = None
_ROFORMER_6S_BUNDLE = None
ROFORMER_MODEL_FILE = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
ROFORMER_6S_CKPT = "BS-Rofo-SW-Fixed.ckpt"
ROFORMER_6S_YAML = "BS-Rofo-SW-Fixed.yaml"
ROFORMER_6S_REPO = "FractalSurfer/BS-RoFormer-SW-6stem"
MODEL_CACHE_DIR = OUTPUT_DIR / "_models" / "audio-separator"
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class StemInfo:
    part_id: Literal["vocals", "strings", "piano"]
    label: str
    wav_path: Path
    mp3_path: Path
    energy_ratio: float
    active: bool


@dataclass
class SeparationOutput:
    has_vocals: bool
    vocal_ratio: float
    melody_source: Literal["vocals", "full_mix", "other"]
    melody_wav_path: Path
    vocals_wav_path: Optional[Path]
    strings_wav_path: Optional[Path]
    piano_wav_path: Optional[Path]
    accompaniment_wav_path: Optional[Path]
    bass_wav_path: Optional[Path]
    vocals_mp3_path: Optional[Path]
    strings_mp3_path: Optional[Path]
    piano_mp3_path: Optional[Path]
    accompaniment_mp3_path: Optional[Path]
    stems: list[StemInfo]


def _get_roformer_separator(output_dir: Path):
    global _ROFORMER_SEP
    from audio_separator.separator import Separator

    if _ROFORMER_SEP is None:
        sep = Separator(
            model_file_dir=str(MODEL_CACHE_DIR),
            output_dir=str(output_dir),
            output_format="WAV",
            normalization_threshold=0.95,
        )
        sep.load_model(model_filename=ROFORMER_MODEL_FILE)
        _ROFORMER_SEP = sep
    else:
        _ROFORMER_SEP.output_dir = str(output_dir)
    return _ROFORMER_SEP


def _get_roformer_6s_model():
    """
    Load BS-RoFormer-SW 6-stem model (MVSEP Piano SDR ~7.8 dB vs HTDemucs-6s ~2.2 dB).
    Outputs ['bass', 'drums', 'other', 'vocals', 'guitar', 'piano'] in memory.
    """
    global _ROFORMER_6S_BUNDLE
    if _ROFORMER_6S_BUNDLE is None:
        import inspect
        import yaml
        from audio_separator.separator.uvr_lib_v5.roformer.bs_roformer import BSRoformer

        ckpt_path = MODEL_CACHE_DIR / ROFORMER_6S_CKPT
        yaml_path = MODEL_CACHE_DIR / ROFORMER_6S_YAML

        if not ckpt_path.exists() or not yaml_path.exists():
            from huggingface_hub import hf_hub_download

            hf_hub_download(ROFORMER_6S_REPO, ROFORMER_6S_YAML, local_dir=str(MODEL_CACHE_DIR))
            hf_hub_download(ROFORMER_6S_REPO, ROFORMER_6S_CKPT, local_dir=str(MODEL_CACHE_DIR))

        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)

        valid_params = set(inspect.signature(BSRoformer.__init__).parameters.keys())
        model_cfg = {k: v for k, v in cfg["model"].items() if k in valid_params}
        model = BSRoformer(**model_cfg)

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=True)
        model.to(DEVICE).eval()

        instruments = list(cfg["training"]["instruments"])
        chunk_size = int(cfg["audio"].get("chunk_size", 588800))
        _ROFORMER_6S_BUNDLE = (model, instruments, chunk_size)

    return _ROFORMER_6S_BUNDLE


def _separate_6stem_bs_roformer(inst_audio: np.ndarray) -> dict[str, np.ndarray]:
    """
    Run Hamming-windowed overlap-add 6-stem separation with BS-RoFormer-SW on GPU.
    Input: (T, 2) float32 stereo audio at 44.1 kHz.
    Returns dict mapping stem name -> (T, 2) float32 numpy array.
    """
    from scipy import signal

    model, instruments, chunk_size = _get_roformer_6s_model()
    mix = torch.from_numpy(inst_audio.T.astype(np.float32))  # (2, T)
    orig_len = mix.shape[1]

    # Pad if track is shorter than one chunk
    if orig_len < chunk_size:
        pad = chunk_size - orig_len
        mix = torch.nn.functional.pad(mix, (0, pad))

    total_len = mix.shape[1]
    step = chunk_size // 2  # overlap = 2
    window = torch.tensor(signal.windows.hamming(chunk_size), dtype=torch.float32)

    n_stems = len(instruments)
    result = torch.zeros((n_stems, 2, total_len), dtype=torch.float32)
    counter = torch.zeros((1, 1, total_len), dtype=torch.float32)

    starts = list(range(0, max(1, total_len - chunk_size + 1), step))
    if starts[-1] + chunk_size < total_len:
        starts.append(total_len - chunk_size)

    with torch.inference_mode():
        for start in starts:
            part = mix[:, start : start + chunk_size].unsqueeze(0).to(DEVICE)
            out = model(part)[0].float().cpu()  # (n_stems, 2, chunk_size)
            result[:, :, start : start + chunk_size] += out * window
            counter[:, :, start : start + chunk_size] += window

    separated = (result / counter.clamp(min=1e-8))[:, :, :orig_len].numpy()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {name: separated[i].T for i, name in enumerate(instruments)}


def _get_demucs_model():
    global _DEMUCS_MODEL
    if _DEMUCS_MODEL is None:
        from demucs.pretrained import get_model

        model = get_model("htdemucs_6s")
        model.eval()
        model.to(DEVICE)
        _DEMUCS_MODEL = model
    return _DEMUCS_MODEL


def _apply_noise_gate(
    audio: np.ndarray,
    sr: int,
    mix_rms: float,
    rel_mix_db: float = -26.0,
    rel_peak_db: float = -26.0,
    min_active_sec: float = 0.14,
    hangover_sec: float = 0.16,
) -> np.ndarray:
    """
    Smooth frame-level activity gate that silences residual instrumental bleed
    in quiet intros / interludes while preserving natural vocal/instrument phrasing.
    """
    mono = audio.mean(axis=1) if audio.ndim > 1 else audio
    hop = int(sr * 0.02)  # 20ms frames
    frame_len = hop * 2
    rms = librosa.feature.rms(y=mono, frame_length=frame_len, hop_length=hop)[0]

    p95 = float(np.percentile(rms, 95)) if len(rms) > 0 else 0.0
    thresh_mix = mix_rms * (10.0 ** (rel_mix_db / 20.0))
    thresh_peak = p95 * (10.0 ** (rel_peak_db / 20.0))
    thresh = max(thresh_mix, thresh_peak, 1e-5)

    active = rms >= thresh

    # Close tiny gaps (< 120ms) inside phrases, then remove isolated short blips (< min_active_sec)
    close_frames = max(1, int(0.12 / 0.02))
    active = binary_closing(active, structure=np.ones(close_frames))

    min_frames = max(1, int(min_active_sec / 0.02))
    cleaned = np.zeros_like(active, dtype=bool)
    i = 0
    n = len(active)
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            if (j - i) >= min_frames:
                cleaned[i:j] = True
            i = j
        else:
            i += 1

    # Add smooth hangover around active segments so attacks and tails aren't clipped
    hang_frames = max(1, int(hangover_sec / 0.02))
    gated_frames = binary_dilation(cleaned, structure=np.ones(hang_frames * 2 + 1)).astype(np.float32)

    # Smooth fade-in/out (~60ms)
    env_frames = uniform_filter1d(gated_frames, size=3)

    # Upsample envelope to sample rate
    sample_idx = np.linspace(0, len(env_frames) - 1, num=len(mono))
    env = np.interp(sample_idx, np.arange(len(env_frames)), env_frames).astype(np.float32)

    if audio.ndim > 1:
        return audio * env[:, None]
    return audio * env


def _measure_stem_activity(stem_audio: np.ndarray, mix_rms: float) -> tuple[float, float]:
    mono = stem_audio.mean(axis=1) if stem_audio.ndim > 1 else stem_audio
    stem_rms = float(np.sqrt(np.mean(mono**2)))
    rms_ratio = stem_rms / (mix_rms + 1e-8)
    frames = librosa.feature.rms(y=mono, frame_length=2048, hop_length=1024)[0]
    active_ratio = float(np.mean(frames > (mix_rms * 0.10)))
    return rms_ratio, active_ratio


def separate_and_route(
    wav_44k_path: Path,
    work_dir: Path,
    mode: Literal["auto", "vocal", "instrumental"] = "auto",
) -> SeparationOutput:
    """
    Two-stage high-precision separation pipeline on GPU:
      Stage 1: BS-RoFormer (SDR 12.97 dB) cleanly isolates vocals vs pure instrumental,
               plus smooth vocal activity gate to eliminate intro/interlude bleed.
      Stage 2: HTDemucs-6s runs on the clean instrumental (zero vocal contamination!)
               to extract strings (other), piano, and bass stems.
    """
    from demucs.apply import apply_model

    vocals_wav = work_dir / "vocals_v2.wav"
    accomp_wav = work_dir / "accompaniment_v2.wav"
    strings_wav = work_dir / "strings_v3.wav"
    piano_wav = work_dir / "piano_v3.wav"
    bass_wav = work_dir / "bass_v3.wav"

    audio_np, sr = sf.read(str(wav_44k_path), dtype="float32")
    if audio_np.ndim == 1:
        audio_np = np.stack([audio_np, audio_np], axis=-1)
    mix_mono = audio_np.mean(axis=1)
    mix_rms = float(np.sqrt(np.mean(mix_mono**2)) + 1e-8)

    stage1_exist = vocals_wav.exists() and accomp_wav.exists()
    stage2_exist = strings_wav.exists() and piano_wav.exists() and bass_wav.exists()

    if not stage1_exist:
        # --- Stage 1: BS-RoFormer vocal/instrumental separation ---
        roformer_dir = work_dir / "_roformer_tmp"
        roformer_dir.mkdir(parents=True, exist_ok=True)
        sep = _get_roformer_separator(roformer_dir)
        out_files = sep.separate(str(wav_44k_path))

        raw_voc_path = None
        raw_inst_path = None
        for f in out_files:
            fp = Path(f)
            if not fp.is_absolute():
                fp = roformer_dir / fp
            low = fp.name.lower()
            if "(vocals)" in low:
                raw_voc_path = fp
            elif "(instrumental)" in low:
                raw_inst_path = fp

        if raw_voc_path is None or raw_inst_path is None:
            raise RuntimeError(f"BS-RoFormer failed to produce expected stems: {out_files}")

        vocals_raw, voc_sr = sf.read(str(raw_voc_path), dtype="float32")
        inst_audio, inst_sr = sf.read(str(raw_inst_path), dtype="float32")
        if vocals_raw.ndim == 1:
            vocals_raw = np.stack([vocals_raw, vocals_raw], axis=-1)
        if inst_audio.ndim == 1:
            inst_audio = np.stack([inst_audio, inst_audio], axis=-1)

        # Apply smooth vocal noise gate to silence intro/interlude bleed
        vocals_audio = _apply_noise_gate(
            vocals_raw,
            sr=voc_sr,
            mix_rms=mix_rms,
            rel_mix_db=-24.0,
            rel_peak_db=-24.0,
            min_active_sec=0.16,
            hangover_sec=0.18,
        )

        sf.write(str(vocals_wav), vocals_audio, voc_sr, subtype="PCM_16")
        sf.write(str(accomp_wav), inst_audio, inst_sr, subtype="PCM_16")

        # Clean up large temporary roformer WAVs
        for f in (raw_voc_path, raw_inst_path):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass
    else:
        vocals_audio, _ = sf.read(str(vocals_wav), dtype="float32")
        inst_audio, inst_sr = sf.read(str(accomp_wav), dtype="float32")
        if inst_audio.ndim == 1:
            inst_audio = np.stack([inst_audio, inst_audio], axis=-1)

    if not stage2_exist:
        # --- Stage 2: BS-RoFormer-SW 6-stem on pure instrumental (fallback to HTDemucs-6s) ---
        try:
            stems_6s = _separate_6stem_bs_roformer(inst_audio)
            strings_raw = stems_6s["other"]
            piano_raw = stems_6s["piano"]
            bass_audio = stems_6s["bass"]
        except Exception as exc:
            print(f"[separation] BS-RoFormer-SW unavailable ({exc}), falling back to HTDemucs-6s.")
            demucs_model = _get_demucs_model()
            wav_tensor = torch.from_numpy(inst_audio.T).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                sources = apply_model(
                    demucs_model,
                    wav_tensor,
                    device=DEVICE,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                )[0]
            source_names = list(demucs_model.sources)
            sources_np = sources.cpu().numpy()
            strings_raw = sources_np[source_names.index("other")].T
            piano_raw = sources_np[source_names.index("piano")].T
            bass_audio = sources_np[source_names.index("bass")].T

        # Gentle gate on strings/piano to preserve quiet pp orchestral passages and piano attacks
        strings_audio = _apply_noise_gate(
            strings_raw,
            sr=inst_sr,
            mix_rms=mix_rms,
            rel_mix_db=-32.0,
            rel_peak_db=-32.0,
            min_active_sec=0.10,
            hangover_sec=0.18,
        )
        piano_audio = _apply_noise_gate(
            piano_raw,
            sr=inst_sr,
            mix_rms=mix_rms,
            rel_mix_db=-30.0,
            rel_peak_db=-30.0,
            min_active_sec=0.08,
            hangover_sec=0.16,
        )

        sf.write(str(strings_wav), strings_audio, inst_sr, subtype="PCM_16")
        sf.write(str(piano_wav), piano_audio, inst_sr, subtype="PCM_16")
        sf.write(str(bass_wav), bass_audio, inst_sr, subtype="PCM_16")
    else:
        strings_audio, _ = sf.read(str(strings_wav), dtype="float32")
        piano_audio, _ = sf.read(str(piano_wav), dtype="float32")

    voc_ratio, voc_act = _measure_stem_activity(vocals_audio, mix_rms)
    str_ratio, str_act = _measure_stem_activity(strings_audio, mix_rms)
    pia_ratio, pia_act = _measure_stem_activity(piano_audio, mix_rms)

    # With BS-RoFormer, pure orchestral tracks have near-zero vocal ratio (< 0.03)
    detected_vocals = (voc_ratio >= 0.10 and voc_act >= 0.14) or (voc_ratio >= 0.16)
    if mode == "vocal":
        has_vocals = True
    elif mode == "instrumental":
        has_vocals = False
    else:
        has_vocals = detected_vocals

    strings_active = (str_ratio >= 0.10 and str_act >= 0.12) or (str_ratio >= 0.16)
    piano_active = (pia_ratio >= 0.09 and pia_act >= 0.10) or (pia_ratio >= 0.16)

    if not (has_vocals or strings_active or piano_active):
        strings_active = True

    # Always refresh MP3s when v2 WAVs are created
    def _ensure_mp3(w: Path, m: Path) -> Path:
        if m.exists() and m.stat().st_mtime < w.stat().st_mtime:
            m.unlink(missing_ok=True)
        return wav_to_mp3(w, m)

    vocals_mp3 = _ensure_mp3(vocals_wav, work_dir / "vocals.mp3")
    strings_mp3 = _ensure_mp3(strings_wav, work_dir / "strings.mp3")
    piano_mp3 = _ensure_mp3(piano_wav, work_dir / "piano.mp3")
    accomp_mp3 = _ensure_mp3(accomp_wav, work_dir / "accompaniment.mp3")

    stems = [
        StemInfo(
            part_id="vocals",
            label="人声",
            wav_path=vocals_wav,
            mp3_path=vocals_mp3,
            energy_ratio=round(voc_ratio, 4),
            active=has_vocals,
        ),
        StemInfo(
            part_id="strings",
            label="弦乐",
            wav_path=strings_wav,
            mp3_path=strings_mp3,
            energy_ratio=round(str_ratio, 4),
            active=strings_active,
        ),
        StemInfo(
            part_id="piano",
            label="钢琴",
            wav_path=piano_wav,
            mp3_path=piano_mp3,
            energy_ratio=round(pia_ratio, 4),
            active=piano_active,
        ),
    ]

    if has_vocals:
        melody_source: Literal["vocals", "full_mix", "other"] = "vocals"
        melody_wav_path = vocals_wav
    else:
        melody_source = "other"
        melody_wav_path = strings_wav

    return SeparationOutput(
        has_vocals=has_vocals,
        vocal_ratio=round(voc_ratio, 4),
        melody_source=melody_source,
        melody_wav_path=melody_wav_path,
        vocals_wav_path=vocals_wav,
        strings_wav_path=strings_wav,
        piano_wav_path=piano_wav,
        accompaniment_wav_path=accomp_wav,
        bass_wav_path=bass_wav,
        vocals_mp3_path=vocals_mp3,
        strings_mp3_path=strings_mp3,
        piano_mp3_path=piano_mp3,
        accompaniment_mp3_path=accomp_mp3,
        stems=stems,
    )
