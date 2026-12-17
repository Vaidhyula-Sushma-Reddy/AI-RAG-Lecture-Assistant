#!/usr/bin/env python3
"""
Retrieval: dense + BM25, fused with RRF, optionally reranked.

Why three stages instead of one:

  DENSE      embeddings understand meaning. "circular wait" finds a chunk
             that says "cyclic dependency". But they blur exact terms -
             "Banker's algorithm" and "banker algorithm" and "bankers
             algorithm" all land in roughly the same fuzzy place, and so
             does half the rest of the lecture.

  BM25       keyword matching. Terrible at synonyms, excellent at exact
             technical terms and rare words. Also partly rescues garbled
             ASR: if Whisper wrote "semaphore" correctly even once, BM25
             finds it.

  RERANK     the first two are fast and approximate - they compare a query
             vector to a chunk vector independently. A cross-encoder reads
             the query AND the chunk together and scores the pair properly.
             Far more accurate, far too slow to run on everything, which is
             why it only sees the top ~20 candidates.

This is the standard production pattern: cheap wide net, expensive precise
filter. Say that in your viva.
"""

import json
import re
from pathlib import Path

import numpy as np

RRF_K = 60          # standard constant from the original RRF paper

# Tokenise by SPLITTING ON SEPARATORS, not by matching word characters.
#
# The obvious `re.findall(r"\w+")` is broken for Indian scripts: Python's \w
# excludes Unicode combining marks (the vowel signs), so "डेडलॉक" shatters
# into ['ड','डल','क'] - meaningless fragments. Splitting on punctuation and
# whitespace instead leaves every script intact, including the danda (।) used
# as a full stop in Devanagari.
_SEP = re.compile(
    r"[\s\.,;:!\?\(\)\[\]\{\}<>\"'`~@#\$%\^&\*\+=\|\\/…—–\-\u0964\u0965\u00AB\u00BB]+"
)


def tokenize(text: str):
    return [t for t in _SEP.split(text.lower()) if t]


def reciprocal_rank_fusion(ranked_lists, k=RRF_K):
    """
    Combine several ranked lists without needing their scores to be
    comparable. A chunk ranked 1st by BM25 and 3rd by dense search scores
    1/(60+1) + 1/(60+3).

    Why not just average the scores? Because a cosine similarity of 0.7 and
    a BM25 score of 14.2 are not on the same scale and never will be. RRF
    only uses POSITION, which sidesteps the problem entirely.
    """
    scores = {}
    for ranked in ranked_lists:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class Retriever:
    def __init__(self, index_dir, verbose=True):
        import faiss
        from sentence_transformers import SentenceTransformer

        d = Path(index_dir)
        for f in ("index.faiss", "chunks.json", "meta.json"):
            if not (d / f).exists():
                raise FileNotFoundError(f"{d / f} missing - run stage3_index.py")

        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text())
        self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(d / "index.faiss"))
        self.embedder = SentenceTransformer(self.meta["embed_model"])
        self.query_prefix = self.meta.get("query_prefix", "")

        # BM25 is rebuilt at load rather than persisted. For a few thousand
        # chunks this takes well under a second and avoids pickle files that
        # silently go stale when you re-index.
        from rank_bm25 import BM25Okapi
        self.bm25 = BM25Okapi([tokenize(c["text"] + " " + (c.get("ocr_text") or ""))
                               for c in self.chunks])

        self._reranker = None
        if verbose:
            print(f"loaded {len(self.chunks)} chunks | "
                  f"{self.meta['embed_model'].split('/')[-1]} | BM25 ready")

    # ------------------------------------------------------------ reranker

    def _load_reranker(self, model_name):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            print(f"loading reranker '{model_name}' (first run downloads it)")
            self._reranker = CrossEncoder(model_name, max_length=512)
        return self._reranker

    # ------------------------------------------------------------ searches

    def _dense(self, query, n):
        qv = self.embedder.encode([self.query_prefix + query],
                                  normalize_embeddings=True)
        qv = np.ascontiguousarray(qv, dtype="float32")
        _, ids = self.index.search(qv, min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i != -1]

    def _sparse(self, query, n):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(scores)[::-1][:n]
        return [int(i) for i in order if scores[i] > 0]

    def search(self, query, k=5, mode="hybrid", candidates=20,
               rerank=False, reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        mode: 'dense' | 'bm25' | 'hybrid'

        Keep all three switchable. Running the same questions through each is
        an ablation table you can put straight into your report, and it takes
        one afternoon.
        """
        if mode == "dense":
            ranked = [(i, 0.0) for i in self._dense(query, candidates)]
        elif mode == "bm25":
            ranked = [(i, 0.0) for i in self._sparse(query, candidates)]
        elif mode == "hybrid":
            ranked = reciprocal_rank_fusion([
                self._dense(query, candidates),
                self._sparse(query, candidates),
            ])
        else:
            raise ValueError(f"unknown mode: {mode}")

        hits = []
        for idx, score in ranked[:candidates]:
            h = dict(self.chunks[idx])
            h["score"] = float(score)
            h["_idx"] = idx
            hits.append(h)

        if rerank and hits:
            ce = self._load_reranker(reranker_model)
            pairs = [(query, h["text"]) for h in hits]
            ce_scores = ce.predict(pairs, show_progress_bar=False)
            for h, s in zip(hits, ce_scores):
                h["rerank_score"] = float(s)
            hits.sort(key=lambda h: -h["rerank_score"])

        return hits[:k]


def merge_adjacent(hits, gap=30.0):
    """
    Two retrieved chunks 10 seconds apart are one moment in the lecture.
    Merging gives the LLM continuous context instead of a jump cut.
    """
    key = "rerank_score" if hits and "rerank_score" in hits[0] else "score"
    ordered = sorted(hits, key=lambda h: (h["video_id"], h["start"]))
    merged = []
    for h in ordered:
        prev = merged[-1] if merged else None
        if prev and prev["video_id"] == h["video_id"] and h["start"] - prev["end"] <= gap:
            prev["end"] = max(prev["end"], h["end"])
            prev["text"] = prev["text"] + " " + h["text"]
            prev[key] = max(prev[key], h[key])
        else:
            merged.append(dict(h))
    return sorted(merged, key=lambda h: -h[key])
