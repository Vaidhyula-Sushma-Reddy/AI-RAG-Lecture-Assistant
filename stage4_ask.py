#!/usr/bin/env python3
"""
Stage 4 - ask a question from the terminal

Thin wrapper now. The real work lives in:
    retrieval.py   dense + BM25 + RRF + reranking
    llm.py         Groq / Ollama, answer length, output language

Usage:
  python3 stage4_ask.py --index index_slide
  python3 stage4_ask.py --index index_slide --mode hybrid --rerank
  python3 stage4_ask.py --index index_slide --backend ollama          # offline
  python3 stage4_ask.py --index index_slide_multi --language Telugu
  python3 stage4_ask.py --q "what is a deadlock?" --show-chunks
"""

import argparse
import sys

import llm
from retrieval import Retriever, merge_adjacent


def link(chunk) -> str:
    if chunk.get("url"):
        sep = "&" if "?" in chunk["url"] else "?"
        return f"{chunk['url']}{sep}t={int(chunk['start'])}s"
    return f"{chunk['video_id']} @ {llm.fmt(chunk['start'])}"


def ask_once(query, retr, args):
    hits = retr.search(query, k=args.k, mode=args.mode, rerank=args.rerank,
                       candidates=max(20, args.k))
    if not hits:
        print("nothing retrieved.")
        return
    hits = merge_adjacent(hits)

    if args.show_chunks:
        print("\n--- retrieved ---")
        for n, h in enumerate(hits, 1):
            sc = h.get("rerank_score", h["score"])
            print(f"[{n}] {sc:+.3f}  {llm.fmt(h['start'])}-{llm.fmt(h['end'])}"
                  f"  slide {h.get('slide_id')}")
            print(f"    {h['text'][:150]}...")

    print("\n--- answer ---")
    try:
        print(llm.answer(llm.build_prompt(query, hits), backend=args.backend,
                         model=args.model, detail=args.detail,
                         language=args.language))
    except Exception as e:
        print(f"generation failed: {e}")
        return

    print("\n--- sources ---")
    for n, h in enumerate(hits, 1):
        print(f"[{n}] {llm.fmt(h['start'])}  {link(h)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_fixed")
    ap.add_argument("--q", default=None, help="ask one question and exit")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--rerank", action="store_true",
                    help="cross-encoder rerank. slower, noticeably better")
    ap.add_argument("--backend", choices=["groq", "ollama", "auto"], default="auto",
                    help="auto = groq if online, local ollama if not")
    ap.add_argument("--model", default=None)
    ap.add_argument("--detail", choices=list(llm.DETAIL_PROMPTS), default="normal")
    ap.add_argument("--language", choices=list(llm.LANGUAGES), default="English")
    ap.add_argument("--show-chunks", action="store_true",
                    help="print what was retrieved. use this constantly")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    try:
        retr = Retriever(args.index)
    except FileNotFoundError as e:
        sys.exit(str(e))

    if args.q:
        ask_once(args.q, retr, args)
        return

    print("ask a question, or blank line to quit\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ask_once(q, retr, args)
        print()


if __name__ == "__main__":
    main()
