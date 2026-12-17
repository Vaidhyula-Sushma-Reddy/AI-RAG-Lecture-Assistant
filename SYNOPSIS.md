# Project Synopsis

**Title (pick one)**

1. Multilingual Multimodal Retrieval-Augmented Question Answering over
   Lecture Videos with Temporal Grounding
2. LectureRAG: A Free, CPU-Only Question Answering System for NPTEL Lectures
   with Indian-Language Support
3. Slide-Aware Retrieval-Augmented Generation for Cross-Lingual Lecture
   Video Question Answering

**Domain** — Natural Language Processing, Information Retrieval, Multimodal AI

**Team** — [names, roll numbers]
**Guide** — [name]

---

## 1. Problem statement

Recorded lectures are the primary learning resource for Indian engineering
students, with NPTEL alone hosting tens of thousands of hours. But video is
not searchable. A student who wants to revise one concept must scrub through
a 50-minute timeline guessing where it was discussed.

Two further barriers make this worse in the Indian context. NPTEL lectures are
delivered in English, while many students are more comfortable formulating
questions in their regional language. And existing lecture-search products are
institutional commercial licences, while published research pipelines assume
paid embedding APIs or GPU hardware — neither available to a typical student.

## 2. Objectives

1. Build a system that answers natural-language questions about lecture videos
   using only content from those lectures, with no hallucination.
2. Return the exact timestamp and the slide that was on screen, so every answer
   is verifiable against the source.
3. Accept questions in Indian languages and answer in the same language, while
   retaining English technical terminology.
4. Run entirely on commodity CPU hardware with freely available models.
5. Evaluate quantitatively and compare against published results.

## 3. Existing work and identified gap

Slide-aware chunking for lecture RAG is established prior work:

> Hemmat, A., Vadaei, K., Shirian, M., Heydari, M. H., & Fatemi, A. (2025).
> Adaptive Chunking for VideoRAG Pipelines with a Newly Gathered Bilingual
> Educational Dataset. *29th International Computer Conference, Computer
> Society of Iran (CSICC)*, 1-7. DOI: 10.1109/CSICC65765.2025.10967455

Their system used CLIP+SSIM boundary detection, OpenAI embeddings and GPT-4o,
evaluated on Persian and English lectures. Commercial systems (Panopto,
Kaltura) offer similar features under licence.

**Gap.** No existing work addresses this task under the constraints that
matter for Indian students: CPU-only commodity hardware with free models,
Indian-accented English speech, animated slide decks, and Indian-language
querying. Each of these produces measurable failures we intend to quantify.

## 4. Proposed methodology

| Stage | Method | Tools |
|---|---|---|
| Transcription | timestamped ASR | Whisper (local + hosted) |
| Slide detection | SSIM frame comparison | OpenCV, scikit-image |
| Chunking | one slide + speech over it, with word-budget merging | Python |
| Indexing | dense embeddings + sparse keyword index | BGE, multilingual-E5, FAISS, BM25 |
| Retrieval | Reciprocal Rank Fusion, cross-encoder reranking | sentence-transformers |
| Generation | grounded answering with citations | Llama 3.3 via Groq; Ollama offline |
| Interface | web application | Streamlit |
| Evaluation | retrieval, answer quality, latency | RAGAS-style metrics |

## 5. Expected contributions

Four measurable findings, not assertions:

1. **Over-segmentation of animated slides.** Single-threshold SSIM detection
   produced 116 boundaries on a 29-minute lecture containing roughly 18 real
   slides. We propose word-budget chunk merging as a compute-free mitigation
   and quantify the effect, in contrast to the CLIP-based approach of prior
   work, which is expensive on CPU.
2. **ASR error propagation.** Whisper transcribes *javac* as "Java C"; the
   error survives into generated answers even when the model is explicitly
   instructed to correct transcription errors. We measure the rate and
   evaluate a domain-glossary correction step.
3. **Indic tokenization for sparse retrieval.** Standard `\w+` tokenization
   splits Devanagari and Telugu words at combining vowel marks, silently
   degrading BM25 for those scripts. We identify and correct this.
4. **Romanized versus native-script queries.** Students type "java program
   ela compile cheyali", not native script. Multilingual embedding models are
   trained on native script. We evaluate both.

## 6. Evaluation plan

A question set of 40-50 items per lecture: factual, multi-hop, and ~20%
deliberately absent questions that test honest refusal. Each carries a gold
timestamp.

Metrics — retrieval: hit@k, MRR, temporal IoU, grounding accuracy within
±15s. Answer quality: faithfulness, answer relevance, context relevance
(RAGAS definitions, independently implemented). Cost: preprocessing time per
lecture-minute, query latency, monetary cost per query.

Six retrieval configurations compared (dense / BM25 / hybrid, each with and
without reranking) against a fixed-size chunking baseline. Results reported
alongside the published scores of Hemmat et al. (0.87 / 0.82 / 0.91).

## 7. Deliverables

1. Working system: preprocessing pipeline, retrieval library, web application
2. Annotated evaluation dataset for NPTEL lectures
3. Results with ablation tables and comparison to published work
4. Project report and a paper draft

## 8. Current status

A functioning prototype exists. Transcription, slide detection, slide-aware
chunking, hybrid retrieval with reranking, cross-lingual answering in 11
languages, offline fallback, and the web application are implemented and
running on CPU-only hardware. Remaining work is the annotated evaluation set
and the quantitative study.

## 9. Feasibility

Hardware: one 4-core laptop, no GPU. Software: entirely free and open source;
the hosted LLM is used within a free tier. Data: publicly available NPTEL
lectures. The highest-effort item is manual question annotation, which is
already underway.

## 10. Key references

1. Hemmat et al. (2025), CSICC — DOI 10.1109/CSICC65765.2025.10967455
2. Lewis et al. (2020), *Retrieval-Augmented Generation*, NeurIPS
3. Jeong et al. (2025), *VideoRAG*, Findings of ACL
4. Radford et al. (2023), *Whisper*, ICML
5. Es et al. (2024), *RAGAS*, EACL
6. Bhogale et al. (2023), *Vistaar*, Interspeech, 4384-4388
7. Cormack et al. (2009), *Reciprocal Rank Fusion*, SIGIR
8. Wang et al. (2004), *SSIM*, IEEE TIP 13(4)

Full BibTeX in `references.bib`. Verify each entry on Google Scholar before
submission.
