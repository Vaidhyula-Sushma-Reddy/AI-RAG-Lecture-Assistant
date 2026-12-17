#!/usr/bin/env python3
"""
Stage 0 - pull an NPTEL / YouTube lecture down to a local file

Everything downstream works on local files, so this just gets you one.
It also records the source URL, which stage 4 uses to build real
"jump to 20:47 on YouTube" links in the answer.

Usage:
  python fetch_lecture.py "https://www.youtube.com/watch?v=XXXXXXXX"
  python fetch_lecture.py "https://..." --name os_lec08
  python fetch_lecture.py "https://..." --audio-only     # faster, but stage 2 needs video

Note on --audio-only:
  If you only ever want transcript RAG, audio is ~50x smaller and much faster
  to download. But slide extraction needs the actual pixels, so for the real
  project grab the full video.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LECTURES = Path("lectures")


def need(tool: str):
    if shutil.which(tool) is None:
        sys.exit(f"'{tool}' not found. install it first:  pip install yt-dlp")


def slugify(text: str) -> str:
    """Turn a messy video title into a safe folder-friendly name."""
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[\s_-]+", "_", text)[:50] or "lecture"


def js_runtime_args() -> list:
    """
    YouTube now makes yt-dlp solve JavaScript challenges. Without a JS runtime
    you either get missing formats or a throttled stream that crawls along at
    a few KB/s.

    deno is yt-dlp's default and needs no flag. node/bun/quickjs work but must
    be enabled explicitly. Detect whatever is installed and pass the flag.
    """
    if shutil.which("deno"):
        return []                                  # default, nothing to pass
    for rt in ("node", "bun"):
        if shutil.which(rt):
            print(f"(using {rt} as the JavaScript runtime)")
            return ["--js-runtimes", rt]
    if shutil.which("qjs"):
        return ["--js-runtimes", "quickjs"]

    print("\n  WARNING: no JavaScript runtime found (deno / node / bun / qjs).")
    print("  YouTube downloads will be very slow or incomplete. Install one:")
    print("      sudo apt install -y nodejs      # needs v20+")
    print("      curl -fsSL https://deno.land/install.sh | sh\n")
    return []


def probe(url: str) -> dict:
    """Ask yt-dlp for metadata without downloading anything yet."""
    out = subprocess.run(
        ["yt-dlp", "--dump-json", "--no-playlist", *js_runtime_args(), url],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        print(out.stderr[-1500:])
        sys.exit("could not read that URL. is it public? is yt-dlp up to date? (pip install -U yt-dlp)")
    return json.loads(out.stdout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="YouTube / NPTEL video URL")
    ap.add_argument("--name", default=None,
                    help="short name for this lecture. defaults to a slug of the title")
    ap.add_argument("--audio-only", action="store_true",
                    help="skip video pixels (transcript pipeline only)")
    ap.add_argument("--preview", type=int, default=0, metavar="SECONDS",
                    help="download only the first N seconds. Use this to check "
                         "a lecture is slide-based before spending 20 minutes "
                         "on the full file. Try --preview 120")
    args = ap.parse_args()

    need("yt-dlp")
    LECTURES.mkdir(exist_ok=True)

    info = probe(args.url)
    # slugify the user's name too - spaces in filenames break every downstream
    # command that takes --video, so turn "which ai wins" into "which_ai_wins"
    name = slugify(args.name) if args.name else slugify(info.get("title", "lecture"))
    duration = info.get("duration") or 0

    print(f"title    : {info.get('title')}")
    print(f"duration : {duration // 60}m {duration % 60}s")
    print(f"saving as: {name}")

    if duration > 3600:
        print("\nheads up: that's over an hour. On a CPU laptop Whisper will take a while.")
        print("Consider a shorter lecture for your first run.\n")

    if args.audio_only:
        fmt = "bestaudio[ext=m4a]/bestaudio"
        target = LECTURES / f"{name}.m4a"
    else:
        # prefer avc1 (H.264). AV1 is smaller but decodes far slower on a CPU,
        # and stage 2 has to decode a frame every second of the lecture.
        # cap at 720p - you do not need 1080p to read slide text
        fmt = ("bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/"
               "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
               "best[height<=720]/best")
        target = LECTURES / f"{name}.mp4"

    if args.preview:
        name = f"{name}_preview{args.preview}s"
        target = target.with_name(f"{name}{target.suffix}")
        print(f"\npreview mode: first {args.preview}s only -> {target}")

    if target.exists():
        print(f"\nalready downloaded: {target}")
    else:
        cmd = ["yt-dlp", "-f", fmt, "--no-playlist",
               "--merge-output-format", "mp4",
               *js_runtime_args(),
               "-o", str(LECTURES / f"{name}.%(ext)s"), args.url]
        if args.preview:
            # needs ffmpeg, which you already have
            cmd[1:1] = ["--download-sections", f"*0-{args.preview}",
                        "--force-keyframes-at-cuts"]
        if subprocess.run(cmd).returncode != 0:
            sys.exit("download failed")

    # remember where this came from, so answers can link back to the real video
    (LECTURES / f"{name}.url.txt").write_text(args.url.strip(), encoding="utf-8")

    print(f"\ndone -> {target}")
    print(f"\nnext:\n  python3 stage1_transcribe.py --video {target}")


if __name__ == "__main__":
    main()
