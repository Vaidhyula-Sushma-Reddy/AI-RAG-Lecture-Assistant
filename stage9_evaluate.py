#!/usr/bin/env python3
"""
Stage 9 - measure it, or none of it counts.

Computes, over a question set:

  RETRIEVAL (needs a gold timestamp per question - cheap to annotate)
    hit@k                  did any retrieved chunk overlap the correct moment
    MRR                    1/rank of the first correct chunk
    temporal IoU           overlap between retrieved span and gold span
    grounding accuracy     top hit within +/- tolerance of the gold timestamp

  ANSWER QUALITY (LLM-as-judge, no gold answer needed)
    faithfulness           fraction of claims supported by the excerpts
    answer relevance       does it actually address the question
    context relevance      fraction of retrieved text that was useful

  COST
    retrieval latency, generation latency, total wall clock

The answer-quality metrics follow the RAGAS definitions but are implemented
directly here with a judge LLM, rather than via the ragas package. Two
reasons: ragas pulls in a large langchain dependency tree, and you should be
able to explain in your viva exactly what your numbers mean. Say this in your
report - "RAGAS-style metrics, independently implemented" - do not claim you
ran the ragas package if you did not.

Usage:
  python3 stage9_evaluate.py --make-template questions.json --index index_slide
  # ... fill in the questions and gold timestamps, then:
  python3 stage9_evaluate.py --questions questions.json --index index_slide --mode hybrid --rerank
  python3 stage9_evaluate.py --compare      # runs every configuration
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import llm
from retrieval import Retriever, merge_adjacent

JUDGE_MODEL = "llama-3.3-70b-versatile"


# ---------------------------------------------------------------- template

def make_template(path: Path, index_dir: str, n=20):
    r = Retriever(index_dir, verbose=False)
    vids = sorted({c["video_id"] for c in r.chunks})
    out = {
        "_readme": [
            "Write real questions a student would ask. Mix three kinds:",
            "  factual  - answer sits in one place",
            "  multihop - needs two different moments in the lecture",
            "  absent   - genuinely NOT in the lectures. These matter most:",
            "             they measure whether the system refuses honestly",
            "             instead of hallucinating. Aim for ~20% absent.",
            "gold_start/gold_end are seconds. Leave null for absent questions.",
            "Aim for 40-50 questions. Fewer than 20 and your numbers are noise.",
        ],
        "videos_in_index": vids,
        "questions": [
            {"id": f"q{i:03d}", "question": "", "type": "factual",
             "video_id": vids[0] if vids else "", "gold_start": None, "gold_end": None}
            for i in range(1, n + 1)
        ],
    }
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {path} - now fill it in by hand. This is the slow part of "
          f"the project, so start today.")


# ---------------------------------------------------------------- judging

def judge(prompt: str) -> str:
    return llm.answer(prompt, backend="groq", model=JUDGE_MODEL,
                      detail="brief", max_tokens=400)


def _first_float(text, lo=0.0, hi=1.0):
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if not m:
        return None
    return max(lo, min(hi, float(m.group(1))))


def faithfulness(question, answer_text, hits):
    if "wasn't covered" in answer_text:
        return None                     # refusals are scored separately
    ctx = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    p = (f"Excerpts:\n{ctx}\n\nAnswer:\n{answer_text}\n\n"
         f"Break the answer into individual factual claims. Count how many are "
         f"directly supported by the excerpts. Reply with ONLY a decimal between "
         f"0 and 1: supported claims divided by total claims. No other text.")
    return _first_float(judge(p))


def answer_relevance(question, answer_text):
    p = (f"Question: {question}\n\nAnswer: {answer_text}\n\n"
         f"How well does the answer address the question asked? Ignore whether "
         f"it is factually correct - judge only relevance. Reply with ONLY a "
         f"decimal between 0 and 1. No other text.")
    return _first_float(judge(p))


def context_relevance(question, hits):
    ctx = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    p = (f"Question: {question}\n\nRetrieved excerpts:\n{ctx}\n\n"
         f"What fraction of these excerpts are actually useful for answering "
         f"the question? Reply with ONLY a decimal between 0 and 1. No other text.")
    return _first_float(judge(p))


# ---------------------------------------------------------------- retrieval

def overlaps(h, gs, ge, tol=0.0):
    return h["start"] - tol < ge and h["end"] + tol > gs


def temporal_iou(h, gs, ge):
    inter = max(0.0, min(h["end"], ge) - max(h["start"], gs))
    union = max(h["end"], ge) - min(h["start"], gs)
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- one run

def evaluate(questions, retr, mode, rerank, k, backend, model,
             language="English", judge_answers=True, tolerance=15.0):
    rows = []
    for q in questions:
        if not q.get("question", "").strip():
            continue
        text, gs, ge = q["question"], q.get("gold_start"), q.get("gold_end")
        absent = q.get("type") == "absent"

        t0 = time.perf_counter()
        hits = retr.search(text, k=k, mode=mode, rerank=rerank, candidates=max(20, k))
        hits = merge_adjacent(hits)
        t_retr = time.perf_counter() - t0

        t1 = time.perf_counter()
        try:
            ans = llm.answer(llm.build_prompt(text, hits), backend=backend,
                             model=model, detail="normal", language=language)
        except Exception as e:
            ans = f"[generation failed: {e}]"
        t_gen = time.perf_counter() - t1

        row = {"id": q.get("id"), "question": text, "type": q.get("type"),
               "answer": ans, "t_retrieval": round(t_retr, 3),
               "t_generation": round(t_gen, 3),
               "n_hits": len(hits)}

        refused = "wasn't covered" in ans
        if absent:
            # for absent questions the ONLY correct behaviour is refusal
            row["correct_refusal"] = refused
        elif gs is not None and ge is not None:
            ranks = [i for i, h in enumerate(hits, 1) if overlaps(h, gs, ge)]
            row["hit"] = bool(ranks)
            row["mrr"] = 1.0 / ranks[0] if ranks else 0.0
            row["best_iou"] = round(max((temporal_iou(h, gs, ge) for h in hits),
                                        default=0.0), 3)
            row["grounded"] = bool(hits) and abs(hits[0]["start"] - gs) <= tolerance
            row["false_refusal"] = refused

        if judge_answers and not absent:
            row["faithfulness"] = faithfulness(text, ans, hits)
            row["answer_relevance"] = answer_relevance(text, ans)
            row["context_relevance"] = context_relevance(text, hits)

        rows.append(row)
        flag = "ok " if row.get("hit", row.get("correct_refusal", True)) else "MISS"
        print(f"  {flag} {row['id']}  retr {t_retr:.2f}s  gen {t_gen:.1f}s  {text[:52]}")
    return rows


def summarise(rows):
    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(statistics.mean(vals), 3) if vals else None

    def rate(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), bool)]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "n_questions": len(rows),
        "hit_rate": rate("hit"),
        "mrr": avg("mrr"),
        "temporal_iou": avg("best_iou"),
        "grounding_accuracy": rate("grounded"),
        "correct_refusal_rate": rate("correct_refusal"),
        "false_refusal_rate": rate("false_refusal"),
        "faithfulness": avg("faithfulness"),
        "answer_relevance": avg("answer_relevance"),
        "context_relevance": avg("context_relevance"),
        "avg_retrieval_s": avg("t_retrieval"),
        "avg_generation_s": avg("t_generation"),
    }


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="index_slide")
    ap.add_argument("--questions", default="questions.json")
    ap.add_argument("--make-template", metavar="PATH")
    ap.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--backend", choices=["groq", "ollama", "auto"], default="auto",
                    help="auto = groq if online, local ollama if not")
    ap.add_argument("--model", default=None)
    ap.add_argument("--language", default="English")
    ap.add_argument("--no-judge", action="store_true",
                    help="skip LLM-judged metrics (much faster, retrieval only)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--compare", action="store_true",
                    help="run every retrieval configuration and print the table")
    args = ap.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if args.make_template:
        make_template(Path(args.make_template), args.index)
        return

    qs = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    qs = [q for q in qs if q.get("question", "").strip()]
    if not qs:
        raise SystemExit(f"{args.questions} has no filled-in questions yet.")
    print(f"{len(qs)} questions\n")

    outdir = Path(args.out)
    outdir.mkdir(exist_ok=True)
    retr = Retriever(args.index)

    configs = ([{"mode": m, "rerank": rr}
                for m in ("dense", "bm25", "hybrid") for rr in (False, True)]
               if args.compare else
               [{"mode": args.mode, "rerank": args.rerank}])

    table = {}
    for cfg in configs:
        label = f"{cfg['mode']}{'+rerank' if cfg['rerank'] else ''}"
        print(f"\n=== {label} ===")
        rows = evaluate(qs, retr, cfg["mode"], cfg["rerank"], args.k,
                        args.backend, args.model, args.language,
                        judge_answers=not args.no_judge)
        s = summarise(rows)
        table[label] = s
        (outdir / f"raw_{label.replace('+', '_')}.json").write_text(
            json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    (outdir / "summary.json").write_text(
        json.dumps(table, indent=2), encoding="utf-8")

    # markdown table, paste straight into your report
    keys = ["hit_rate", "mrr", "grounding_accuracy", "faithfulness",
            "answer_relevance", "context_relevance", "avg_retrieval_s"]
    lines = ["", "| config | " + " | ".join(keys) + " |",
             "|" + "---|" * (len(keys) + 1)]
    for label, s in table.items():
        lines.append("| " + label + " | "
                     + " | ".join(str(s.get(k, "-")) for k in keys) + " |")
    md = "\n".join(lines)
    print(md)
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    print(f"\nwrote {outdir}/summary.md and per-question raw results")


if __name__ == "__main__":
    main()
