#!/usr/bin/env python3
"""
Stage 2 - Lecture video  ->  one image per slide, with the time it appeared

How it works (this is the bit you will be asked about in the viva):
  Sample one frame per second. Compare each frame against the frame that started
  the current slide, using SSIM (structural similarity - a score from 0 to 1
  where 1 means identical images). While the lecturer is just talking, the score
  stays near 1. The moment the slide flips, the score collapses. That drop is
  your slide boundary.

Why SSIM and not a plain pixel difference:
  A plain difference reacts to the lecturer's webcam bubble moving, the mouse
  cursor, a laser pointer, compression noise. SSIM compares local structure
  (edges, texture, layout) so it largely ignores small moving objects but fires
  hard when the whole layout changes. Try --metric absdiff to see the difference
  for yourself - that comparison is a free paragraph in your report.

Usage:
  python stage2_slides.py --video lectures/lecture08.mp4
  python stage2_slides.py --video lectures/lecture08.mp4 --threshold 0.80
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def preprocess(frame):
    """Small grayscale version - faster to compare and less sensitive to noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)


def similarity(a, b, metric: str) -> float:
    if metric == "ssim":
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b))
    # crude baseline, kept so you can compare the two in your report
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean()
    return float(1.0 - diff / 255.0)


def detect_slides(video_path: Path, outdir: Path, interval: float,
                  threshold: float, min_duration: float, metric: str):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"opencv could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if total else 0
    step = max(1, int(round(fps * interval)))
    print(f"video    : {fps:.1f} fps, {fmt(duration)} long")
    print(f"sampling : every {interval}s (every {step} frames), metric={metric}, threshold={threshold}")

    frames_dir = outdir / "slides"
    frames_dir.mkdir(parents=True, exist_ok=True)

    slides = []
    ref_small = None       # the small grayscale image that defines the current slide
    cur_start = 0.0
    cur_frame = None       # full-resolution frame to save for the current slide
    idx = 0

    while True:
        ok = cap.grab()                       # grab is cheap, retrieve is expensive
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break

        t = idx / fps
        small = preprocess(frame)

        if ref_small is None:
            ref_small, cur_start, cur_frame = small, t, frame.copy()
        else:
            score = similarity(ref_small, small, metric)
            long_enough = (t - cur_start) >= min_duration
            if score < threshold and long_enough:
                slides.append(save_slide(frames_dir, len(slides), cur_frame, cur_start, t))
                print(f"  slide {len(slides):>3}  {fmt(cur_start)} -> {fmt(t)}   (similarity dropped to {score:.2f})")
                ref_small, cur_start, cur_frame = small, t, frame.copy()

        idx += 1

    # close out the final slide
    if cur_frame is not None:
        end = duration if duration else cur_start + min_duration
        slides.append(save_slide(frames_dir, len(slides), cur_frame, cur_start, end))
        print(f"  slide {len(slides):>3}  {fmt(cur_start)} -> {fmt(end)}   (end of video)")

    cap.release()
    return slides, duration


def save_slide(frames_dir: Path, slide_id: int, frame, t_start: float, t_end: float):
    name = f"slide_{slide_id:03d}.jpg"
    cv2.imwrite(str(frames_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return {
        "slide_id": slide_id,
        "t_start": round(t_start, 2),
        "t_end": round(t_end, 2),
        "duration": round(t_end - t_start, 2),
        "image": f"slides/{name}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between sampled frames")
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="similarity below this = slide changed. lower = fewer slides")
    ap.add_argument("--min-duration", type=float, default=4.0,
                    help="ignore slide changes closer together than this (kills animation flicker)")
    ap.add_argument("--metric", choices=["ssim", "absdiff"], default="ssim")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        sys.exit(f"no such file: {video}")

    outdir = Path(args.outdir) / video.stem
    outdir.mkdir(parents=True, exist_ok=True)

    slides, duration = detect_slides(
        video, outdir, args.interval, args.threshold, args.min_duration, args.metric
    )

    payload = {
        "video": str(video),
        "video_id": video.stem,
        "duration": round(duration, 2),
        "params": {
            "interval": args.interval,
            "threshold": args.threshold,
            "min_duration": args.min_duration,
            "metric": args.metric,
        },
        "slides": slides,
    }
    (outdir / "slides.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\nfound {len(slides)} slides")
    print(f"  {outdir / 'slides.json'}")
    print(f"  {outdir / 'slides'}/  ({len(slides)} images)")
    print("\nNow open the slides folder and flip through the images.")
    print("  Too many near-identical images  -> lower --threshold (try 0.78)")
    print("  Slides being missed / merged    -> raise --threshold (try 0.90)")
    print("Write down the value that works and why. That tuning is a result in your report.")


if __name__ == "__main__":
    main()
