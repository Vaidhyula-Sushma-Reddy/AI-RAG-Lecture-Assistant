#!/usr/bin/env python3
"""
Stage 3 - transcript (+ slides) -> searchable vector index

What this does:
  1. Cuts the transcript into chunks, each carrying a start and end time
  2. Turns every chunk into a vector using an embedding model
  3. Stores the vectors in a FAISS index you can search in milliseconds

The two chunking modes are the heart of your project:

  --chunking fixed   cut every ~130 words. This is the BASELINE. Dumb, but it
                     is what almost every RAG tutorial does, and you need it
                     to prove your idea is better.

  --chunking slide   cut at slide boundaries (needs stage 2). One chunk = one
                     slide + everything the lecturer said while it was up.
                     This is YOUR CONTRIBUTION.

Build both. Keep both. Comparing them is your results chapter.

Usage:
  python stage3_index.py --chunking fixed
  python stage3_index.py --chunking slide
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Two embedding models, chosen to fit a slow connection and a CPU laptop.
#
#   en    English only. 384-dim, ~130MB. Best English quality per megabyte.
#   multi 100+ languages including Hindi, Telugu, Tamil, Bengali. ~470MB.
#         This is what makes cross-lingual retrieval work: a Telugu question
#         and an English lecture chunk land near each other in the SAME
#         vector space, so no translation step is needed at query time.
#
# Note each model wants different prefixes. Get these wrong and retrieval
# quality drops measurably - worth testing yourself as an ablation.
EMBED_MODELS = {
    "en": {
        "name": "BAAI/bge-small-en-v1.5",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
    },
    "multi": {
        "name": "intfloat/multilingual-e5-small",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
    },
}


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_videos(data_dir: Path):
    """Find every video folder that stage 1 has already processed."""
    found = []
    for tj in sorted(data_dir.glob("*/transcript.json")):
        payload = json.loads(tj.read_text(encoding="utf-8"))
        vid = payload.get("video_id", tj.parent.name)

        slides = None
        sj = tj.parent / "slides.json"
        if sj.exists():
            slides = json.loads(sj.read_text(encoding="utf-8")).get("slides")

        # clean slide text from the lecture PDF, if stage10 has run. Far more
        # reliable than OCR of video frames - no transcription errors at all.
        pdf_pages = None
        pj = tj.parent / "pdf_pages.json"
        if pj.exists():
            pdf_pages = [pg for pg in json.loads(pj.read_text(encoding="utf-8"))["pages"]
                         if pg.get("t_start") is not None]

        # stage 0 leaves the original URL here so we can build real links later
        url = None
        url_file = Path("lectures") / f"{vid}.url.txt"
        if url_file.exists():
            url = url_file.read_text(encoding="utf-8").strip()

        found.append({"video_id": vid, "segments": payload["segments"],
                      "slides": slides, "pdf_pages": pdf_pages, "url": url})
    if not found:
        sys.exit(f"no transcripts under {data_dir}/. run stage1_transcribe.py first.")
    return found


def pdf_text_for(video, t_start, t_end):
    """The PDF page whose aligned time window overlaps this chunk."""
    best, best_overlap = None, 0.0
    for pg in (video.get("pdf_pages") or []):
        overlap = min(t_end, pg["t_end"]) - max(t_start, pg["t_start"])
        if overlap > best_overlap:
            best, best_overlap = pg, overlap
    return best["text"][:1200] if best else None


def make_chunk(video_id, url, segs, idx, slide_id=None, video=None):
    start, end = segs[0]["start"], segs[-1]["end"]
    return {
        "chunk_id": f"{video_id}__{idx:04d}",
        "video_id": video_id,
        "url": url,
        "start": start,
        "end": end,
        "slide_id": slide_id,
        "ocr_text": pdf_text_for(video, start, end) if video else None,
        "text": " ".join(s["text"] for s in segs).strip(),
    }


def chunk_fixed(video, target_words=130, overlap_segments=1):
    """Baseline: accumulate segments until we hit a word budget, then cut."""
    chunks, buf, words = [], [], 0
    for seg in video["segments"]:
        buf.append(seg)
        words += len(seg["text"].split())
        if words >= target_words:
            chunks.append(make_chunk(video["video_id"], video["url"], buf,
                                     len(chunks), video=video))
            # carry the last segment into the next chunk so an idea split across
            # the boundary is still findable from either side
            buf = buf[-overlap_segments:] if overlap_segments else []
            words = sum(len(s["text"].split()) for s in buf)
    if len(buf) > overlap_segments:
        chunks.append(make_chunk(video["video_id"], video["url"], buf,
                                     len(chunks), video=video))
    return chunks


def chunk_by_slide(video, min_words=60, max_words=320):
    """
    Your version: chunks follow slide boundaries rather than a word count.

    A transcript segment belongs to a slide if its midpoint falls inside that
    slide's time window. Midpoint, not start - a sentence that begins two
    seconds before the slide flips still belongs with the new slide.

    Two guards, because real slide detection is never clean:

      min_words  animated bullet builds and presenter insets make one real
                 slide look like eight. Merge consecutive slides until the
                 chunk is big enough to actually answer a question.

      max_words  a slide the lecturer talked over for six minutes is too big
                 for one chunk. Split it, keeping the slide reference.
    """
    slides = video["slides"]
    if not slides:
        sys.exit(f"{video['video_id']}: no slides.json. run stage2_slides.py, "
                 f"or use --chunking fixed")

    chunks = []

    def emit(segs, slide_ids):
        words = sum(len(g["text"].split()) for g in segs)
        groups = [segs]
        if words > max_words:
            n = -(-words // max_words)
            size = -(-len(segs) // n)
            groups = [segs[i:i + size] for i in range(0, len(segs), size)]
        for g in groups:
            if not g:
                continue
            c = make_chunk(video["video_id"], video["url"], g, len(chunks),
                           slide_id=slide_ids[0], video=video)
            c["slide_ids"] = slide_ids        # every slide this chunk spans
            chunks.append(c)

    buf_segs, buf_ids = [], []
    for sl in slides:
        s0, s1 = sl["t_start"], sl["t_end"]
        segs = [g for g in video["segments"] if s0 <= (g["start"] + g["end"]) / 2 < s1]
        if not segs:
            continue                          # slide shown in silence
        buf_segs.extend(segs)
        buf_ids.append(sl["slide_id"])

        if sum(len(g["text"].split()) for g in buf_segs) >= min_words:
            emit(buf_segs, buf_ids)
            buf_segs, buf_ids = [], []

    if buf_segs:                              # tail
        emit(buf_segs, buf_ids)
    return chunks


def build_index(chunks, outdir: Path, embed_key="en"):
    from sentence_transformers import SentenceTransformer
    import faiss

    cfg = EMBED_MODELS[embed_key]
    print(f"loading embedding model '{cfg['name']}' (first run downloads it)")
    model = SentenceTransformer(cfg["name"])

    # OCR text goes into the embedded text as well, so formulas and code
    # written on the slide are searchable even if never spoken aloud
    texts = [cfg["passage_prefix"] + c["text"]
             + (" " + c["ocr_text"] if c.get("ocr_text") else "")
             for c in chunks]
    print(f"embedding {len(texts)} chunks")
    vecs = model.encode(texts, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True)
    vecs = np.ascontiguousarray(vecs, dtype="float32")

    # vectors are normalised, so inner product == cosine similarity
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    outdir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(outdir / "index.faiss"))
    (outdir / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    (outdir / "meta.json").write_text(json.dumps({
        "embed_model": cfg["name"],
        "embed_key": embed_key,
        "query_prefix": cfg["query_prefix"],
        "passage_prefix": cfg["passage_prefix"],
        "dim": int(vecs.shape[1]),
        "n_chunks": len(chunks),
    }, indent=2), encoding="utf-8")
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--chunking", choices=["fixed", "slide"], default="fixed")
    ap.add_argument("--target-words", type=int, default=130,
                    help="fixed mode only. try 80 and 200 too, and report the difference")
    ap.add_argument("--min-words", type=int, default=60,
                    help="slide mode only. merge consecutive slides until a chunk "
                         "has at least this many words")
    ap.add_argument("--embed", choices=list(EMBED_MODELS), default="en",
                    help="'en' for English only, 'multi' for cross-lingual "
                         "(ask in Telugu, retrieve from English lectures)")
    ap.add_argument("--out", default=None, help="defaults to index_<chunking>/")
    args = ap.parse_args()

    suffix = "" if args.embed == "en" else f"_{args.embed}"
    outdir = Path(args.out or f"index_{args.chunking}{suffix}")
    videos = load_videos(Path(args.data))

    all_chunks = []
    for v in videos:
        if args.chunking == "fixed":
            ch = chunk_fixed(v, target_words=args.target_words)
        else:
            ch = chunk_by_slide(v, min_words=args.min_words)
        print(f"{v['video_id']:30s} {len(v['segments']):5d} segments -> {len(ch):4d} chunks")
        all_chunks.extend(ch)

    lengths = [c["end"] - c["start"] for c in all_chunks]
    print(f"\ntotal chunks   : {len(all_chunks)}")
    print(f"avg chunk span : {sum(lengths) / len(lengths):.0f}s")
    print(f"longest chunk  : {fmt(max(lengths))}")

    build_index(all_chunks, outdir, embed_key=args.embed)

    print(f"\nwrote {outdir}/")
    print(f"\nnext:\n  python stage4_ask.py --index {outdir}")


if __name__ == "__main__":
    main()
