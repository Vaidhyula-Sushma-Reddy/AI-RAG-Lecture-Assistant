#!/usr/bin/env python3
"""
Stage 1 - Lecture video  ->  timestamped transcript

What this does:
  1. Pulls the audio track out of the video with ffmpeg (16 kHz mono, what Whisper wants)
  2. Runs faster-whisper speech-to-text on it
  3. Saves every spoken segment with its start and end time to transcript.json

Why the timestamps matter:
  They are the whole point of this project. Later, when retrieval picks a piece
  of transcript, the timestamp attached to it becomes the "jump to 20:47" link.
  Without them you just have a text RAG over a subtitle file.

Usage:
  python stage1_transcribe.py --video lectures/lecture08.mp4
  python stage1_transcribe.py --video lectures/lecture08.mp4 --model small --language en
"""

import argparse
import json
import shutil
import subprocess
import math
import os
import sys
import time
from pathlib import Path


def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        sys.exit(
            "ffmpeg not found.\n"
            "  Ubuntu/Colab : sudo apt-get install -y ffmpeg\n"
            "  Mac          : brew install ffmpeg\n"
            "  Windows      : download from ffmpeg.org and add it to PATH"
        )


def extract_audio(video_path: Path, out_wav: Path) -> Path:
    """Strip the video, keep mono 16 kHz audio. Whisper is trained on exactly this."""
    print(f"[1/3] extracting audio -> {out_wav.name}")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn",              # drop the video stream
        "-ac", "1",         # mono
        "-ar", "16000",     # 16 kHz
        "-f", "wav",
        str(out_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:])
        sys.exit("ffmpeg failed - is the video file valid?")
    return out_wav


def pick_device():
    """Use the GPU if there is one. On CPU everything still works, just slower."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def transcribe(wav_path: Path, model_size: str, language):
    from faster_whisper import WhisperModel

    device, compute_type = pick_device()
    print(f"[2/3] loading whisper '{model_size}' on {device} ({compute_type})")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    print("[3/3] transcribing - this is the slow part, be patient")
    t0 = time.time()
    segments, info = model.transcribe(
        str(wav_path),
        language=language,          # None = auto-detect
        vad_filter=True,            # skip silence, big speed win on lectures
        vad_parameters={"min_silence_duration_ms": 500},
        beam_size=5,
    )

    out = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        out.append({
            "id": len(out),
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": text,
        })
        # live progress so you can see it working
        if len(out) % 20 == 0:
            print(f"      {len(out)} segments  (up to {fmt(seg.end)})")

    print(f"\ndetected language : {info.language} (confidence {info.language_probability:.2f})")
    print(f"took              : {time.time() - t0:.0f}s")
    return out


# --------------------------------------------------------------- groq api

CHUNK_SECONDS = 600      # 10 min per request. At 64kbps mono that is ~4.8MB,
                         # comfortably under the 25MB free-tier upload cap, and
                         # 3 requests for a 30-min lecture is nothing against
                         # the 2000/day allowance.


def _compress(wav_path: Path, start: float, dur: float, out_mp3: Path):
    """16 kHz mono mp3. Whisper downsamples to this anyway, so almost no loss."""
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(dur),
         "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-b:a", "64k",
         str(out_mp3)],
        check=True,
    )


def _audio_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def transcribe_groq(wav_path: Path, language, model="whisper-large-v3-turbo"):
    """
    Same Whisper, run on Groq's hardware at ~200x real time.

    A 30-minute lecture takes about 10 seconds instead of 20 minutes, uses the
    API key you already have, and downloads nothing. The only reason to run it
    locally is if you need to work offline or want to write about the
    local-vs-hosted tradeoff (which is worth a paragraph in your report).
    """
    import tempfile
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY not set. Put it in .env, or use --engine local")
    client = Groq(api_key=key)

    total = _audio_duration(wav_path)
    n_chunks = max(1, math.ceil(total / CHUNK_SECONDS))
    print(f"[3/3] transcribing via Groq '{model}' - {n_chunks} chunk(s), "
          f"{total/60:.1f} min of audio")

    segments = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n_chunks):
            offset = i * CHUNK_SECONDS
            dur = min(CHUNK_SECONDS, total - offset)
            piece = Path(tmp) / f"part{i}.mp3"
            _compress(wav_path, offset, dur, piece)
            size_mb = piece.stat().st_size / 1e6
            print(f"      chunk {i+1}/{n_chunks}  {size_mb:.1f}MB  "
                  f"offset {fmt(offset)}", flush=True)

            with open(piece, "rb") as fh:
                resp = client.audio.transcriptions.create(
                    file=(piece.name, fh.read()),
                    model=model,
                    response_format="verbose_json",
                    language=language,          # None = auto-detect
                )
            data = resp if isinstance(resp, dict) else resp.model_dump()
            for s in data.get("segments", []):
                # offset every timestamp back into whole-lecture time, or every
                # jump link after the first 10 minutes would be wrong
                segments.append({
                    "start": round(float(s["start"]) + offset, 2),
                    "end": round(float(s["end"]) + offset, 2),
                    "text": s["text"].strip(),
                })

    print(f"\ntook              : {time.time() - t0:.0f}s")
    return segments


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="path to the lecture video")
    ap.add_argument("--outdir", default="data", help="where to write results")
    ap.add_argument("--model", default="small",
                    help="tiny | base | small | medium | large-v3  (start with small)")
    ap.add_argument("--language", default=None,
                    help="force a language e.g. en, hi. omit to auto-detect")
    ap.add_argument("--engine", choices=["local", "groq"], default="local",
                    help="'groq' is ~200x faster and uses the key you already "
                         "have. 'local' works offline.")
    ap.add_argument("--api-model", default="whisper-large-v3-turbo",
                    help="groq engine only: whisper-large-v3-turbo or whisper-large-v3")
    args = ap.parse_args()

    check_ffmpeg()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"no such file: {video}")

    # each video gets its own folder under data/
    outdir = Path(args.outdir) / video.stem
    outdir.mkdir(parents=True, exist_ok=True)

    wav = outdir / "audio.wav"
    extract_audio(video, wav)

    if args.engine == "groq":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        segments = transcribe_groq(wav, args.language, args.api_model)
        model_used = f"groq:{args.api_model}"
    else:
        segments = transcribe(wav, args.model, args.language)
        model_used = f"local:{args.model}"

    payload = {
        "video": str(video),
        "video_id": video.stem,
        "model": model_used,
        "segments": segments,
    }
    out_json = outdir / "transcript.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # human-readable version, handy for eyeballing quality
    lines = [f"[{fmt(s['start'])} - {fmt(s['end'])}] {s['text']}" for s in segments]
    (outdir / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"\nwrote {len(segments)} segments")
    print(f"  {out_json}")
    print(f"  {outdir / 'transcript.txt'}")
    print("\nOpen transcript.txt and read a few lines. If the technical terms are")
    print("garbled, re-run with --model medium before moving to stage 2.")


if __name__ == "__main__":
    main()
