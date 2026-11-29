import argparse
import sys
import time
from pathlib import Path

# Allow running directly as `python scripts/run_cli.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DATA_DIR, DEVICE, OUTPUT_DIR
from app.pipeline.orchestrator import run_analysis_pipeline


def main():
    parser = argparse.ArgumentParser(description="Run MIR Lead Sheet analysis on an audio file")
    parser.add_argument("audio", help="Path to audio file or filename inside data/")
    parser.add_argument("--mode", choices=["auto", "vocal", "instrumental"], default="auto")
    parser.add_argument("--slots", type=int, default=2, help="Quantization slots per beat (2=8th, 4=16th)")
    args = parser.parse_args()

    p = Path(args.audio)
    if not p.exists():
        p = DATA_DIR / args.audio
    if not p.exists():
        print(f"Error: file not found: {args.audio}")
        sys.exit(1)

    job_id = f"sample_{p.stem.lower()}_{args.mode}_{args.slots}"
    work_dir = OUTPUT_DIR / job_id

    print(f"=== Analyzing: {p.name} on {DEVICE} ===")
    t0 = time.time()
    result = run_analysis_pipeline(
        job_id=job_id,
        input_audio_path=p,
        title=p.stem,
        work_dir=work_dir,
        mode=args.mode,
        slots_per_beat=args.slots,
        on_progress=lambda pct, stage: print(f"[{pct:3d}%] {stage}"),
    )
    elapsed = time.time() - t0
    m = result.metadata
    print(f"\nDone in {elapsed:.1f}s!")
    print(f"  Title:          {m.title}")
    print(f"  Duration:       {m.duration}s")
    print(f"  BPM / Meter:    {m.bpm} BPM | {m.time_signature} ({m.measure_count} measures)")
    print(f"  Key:            {m.key_signature}")
    print(f"  Vocals:         {m.has_vocals} (vocal_ratio={m.vocal_ratio}, melody_source={m.melody_source})")
    print(f"  Chord model:    {m.chord_model}")
    print(f"  First 16 chords: {[f'M{c.measure}:{c.symbol}({c.roman})' for c in result.chords[:16]]}")
    print(f"  MusicXML:       {work_dir / 'lead_sheet.musicxml'}")


if __name__ == "__main__":
    main()
