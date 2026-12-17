# Lecture RAG — multilingual question answering over lecture videos

Ask a question in English, Hindi, Telugu, Tamil or seven other languages. Get
an answer grounded in real lecture recordings, with the slide that was on
screen and a jump-to-timestamp link.

Runs entirely on a CPU-only laptop. No GPU. Free models. Optional fully
offline mode.

---

## Files

| File | What it is |
|---|---|
| `setup.sh` | one-shot Ubuntu 24.04 installer |
| `fetch_lecture.py` | download an NPTEL / YouTube lecture |
| `stage1_transcribe.py` | audio → timestamped transcript (Whisper) |
| `stage2_slides.py` | video → slide images + time ranges (SSIM) |
| `stage3_index.py` | chunk + embed + build FAISS index |
| `retrieval.py` | dense + BM25 + RRF fusion + cross-encoder rerank |
| `llm.py` | Groq / Ollama backends, answer length, output language |
| `stage4_ask.py` | terminal Q&A |
| `app.py` | Streamlit web app |
| `stage9_evaluate.py` | metrics: retrieval, answer quality, latency |

`retrieval.py` and `llm.py` are shared libraries, not scripts — the terminal
app, the web app and the evaluator all call the same code, so a fix in one
place fixes all three.

---

## Setup

Ubuntu 24.04, CPU only. Detail in **RUNNING_LOCALLY.md**.

```bash
chmod +x setup.sh && ./setup.sh
source venv/bin/activate
```

Paste your free Groq key (https://console.groq.com) into `.env`.

---

## Run it

```bash
# 0-2. get a lecture and preprocess it
python3 fetch_lecture.py "<youtube url>" --name os_lec01
python3 stage1_transcribe.py --video lectures/os_lec01.mp4 --model small
python3 stage2_slides.py     --video lectures/os_lec01.mp4 --threshold 0.6 --min-duration 15

# 3. build indexes - build BOTH, the comparison is your result
python3 stage3_index.py --chunking fixed
python3 stage3_index.py --chunking slide

# 4. ask
python3 stage4_ask.py --index index_slide --mode hybrid --rerank --show-chunks

# or the web app
streamlit run app.py
```

---

## The four things that make this a project, not a tutorial

**1. Slide-aware chunking.** A chunk is one slide plus everything the
lecturer said while it was on screen — not a fixed word count. Both are
implemented so you can measure the difference.

```bash
python3 stage3_index.py --chunking fixed    # baseline everyone builds
python3 stage3_index.py --chunking slide    # yours
```

**2. Hybrid retrieval.** Dense embeddings understand meaning; BM25 nails
exact technical terms like "Banker's algorithm". Both run, results fused with
Reciprocal Rank Fusion, optionally reranked by a cross-encoder.

```bash
--mode dense | bm25 | hybrid        --rerank
```

**3. Cross-lingual retrieval.** Lectures stay in English. Questions can be in
an Indian language. A Telugu question and an English chunk land near each
other in the same vector space, so no translation step is needed.

```bash
python3 stage3_index.py --chunking slide --embed multi
python3 stage4_ask.py --index index_slide_multi --language Telugu
```

**4. It is measured.** Nothing above counts until `stage9_evaluate.py` gives
you numbers.

```bash
python3 stage9_evaluate.py --make-template questions.json --index index_slide
# fill in 40-50 questions with gold timestamps, then:
python3 stage9_evaluate.py --questions questions.json --index index_slide --compare
```

Writes `results/summary.md` — a markdown table you can paste into your report.

---

## Offline mode

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b-instruct
python3 stage4_ask.py --index index_slide --backend ollama
```

No internet, no API key. Slower, but your demo survives the college wifi.

---

## Roadmap

| Stage | | Status |
|---|---|---|
| 0 | Fetch lecture | done |
| 1 | Whisper transcription | done |
| 2 | SSIM slide detection | done |
| 3 | Chunking + FAISS index | done |
| 4 | Retrieval + grounded answers | done |
| 5 | Hybrid BM25 + dense + RRF | done |
| 6 | Cross-encoder reranking | done |
| 7 | Cross-lingual (11 languages) | done |
| 8 | Streamlit web app | done |
| 9 | Evaluation harness | done |
| 10 | OCR the slides into chunks | todo |
| 11 | Crop presenter inset before SSIM | todo |

---

## Related work — cite this, do not skip it

Slide-aware chunking for lecture RAG is established:

> Hemmat, A., Vadaei, K., Shirian, M., Heydari, M. H., & Fatemi, A. (2025).
> *Adaptive Chunking for VideoRAG Pipelines with a Newly Gathered Bilingual
> Educational Dataset.* 29th International Computer Conference, Computer
> Society of Iran (CSICC), pp. 1-7. DOI: 10.1109/CSICC65765.2025.10967455

They used CLIP+SSIM hybrid boundary detection, OpenAI embeddings and GPT-4o.
Their dataset (EduViQA) is on HuggingFace, and their RAGAS scores are
published — so you can benchmark directly against them.

What this project does differently: CPU-only with free models, Indian-accented
NPTEL content, animated slide decks, Indic-script tokenization, and a
compute-free mitigation for over-segmentation (word-budget merging) instead of
running CLIP on every sampled frame.

Be honest about this in your report. A reviewer who finds the prior work in
your related-work section thinks you were thorough. One who finds it
themselves thinks you did not look.

---

## Notes for a 4-core CPU laptop

- Whisper `small` runs ~1.5-2x faster than real time. A 30-minute lecture is
  15-25 minutes. Use `--model tiny` when testing the pipeline.
- Embedding model: 130MB (English) or 470MB (multilingual). One-time download.
- Reranker: MiniLM is 90MB. The multilingual `bge-reranker-v2-m3` is 2.2GB —
  only pull it if you need it.
- `IndexFlatIP` does exact search. At a few thousand chunks that is instant
  and you do not need an approximate index. Knowing why is a good viva answer.
