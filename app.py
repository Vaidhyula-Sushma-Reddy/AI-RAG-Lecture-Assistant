#!/usr/bin/env python3
"""
Lecture RAG - web application

    streamlit run app.py

Four tabs:
    Ask       question -> grounded answer, video at the timestamp, slide
    Compare   same question, two configurations, side by side (your ablation)
    Lectures  browse slides and transcript, and bootstrap your question set
    System    what is actually running, for the viva

Everything is switchable at runtime on purpose. A panel is far more convinced
by watching you flip slide-aware chunking off and seeing the answer degrade
than by reading a number in a table.
"""

import json
import random
import re
import time
from pathlib import Path

import streamlit as st

import llm
from retrieval import Retriever, merge_adjacent

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

st.set_page_config(page_title="Lecture RAG", page_icon="🎓", layout="wide")

RERANKERS = {
    "MiniLM · English · 90MB": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "BGE-m3 · multilingual · 2.2GB": "BAAI/bge-reranker-v2-m3",
}


# ---------------------------------------------------------------- helpers

def index_dirs():
    return sorted(p.name for p in Path(".").glob("index_*")
                  if (p / "index.faiss").exists())


def fingerprint(d):
    p = Path(d)
    return tuple(sorted((f.name, f.stat().st_mtime_ns)
                        for f in p.glob("*") if f.is_file()))


@st.cache_resource(show_spinner="Loading index and models...")
def get_retriever(index_dir, fp):
    return Retriever(index_dir, verbose=False)


@st.cache_data
def load_slides(video_id):
    p = Path("data") / video_id / "slides.json"
    if not p.exists():
        return []
    return json.loads(p.read_text()).get("slides", [])


def slide_path(video_id, slide_id):
    if slide_id is None:
        return None
    p = Path("data") / video_id / "slides" / f"slide_{slide_id:03d}.jpg"
    return p if p.exists() else None


def yt_id(url):
    if not url:
        return None
    m = re.search(r"(?:v=|youtu\.be/|embed/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def play(chunk, key=None):
    """Embedded player seeking to the retrieved moment."""
    vid = yt_id(chunk.get("url"))
    local = Path("lectures") / f"{chunk['video_id']}.mp4"
    if vid:
        st.video(f"https://youtu.be/{vid}", start_time=int(chunk["start"]))
    elif local.exists():
        st.video(str(local), start_time=int(chunk["start"]))
    else:
        st.info(f"No playable file. Add `lectures/{chunk['video_id']}.mp4` "
                f"or `lectures/{chunk['video_id']}.url.txt`.")


def run_query(retr, question, cfg):
    t0 = time.perf_counter()
    hits = retr.search(question, k=cfg["k"], mode=cfg["mode"],
                       rerank=cfg["rerank"], candidates=max(20, cfg["k"]),
                       reranker_model=cfg["reranker"])
    hits = merge_adjacent(hits)
    t_r = time.perf_counter() - t0

    t1 = time.perf_counter()
    try:
        ans = llm.answer(llm.build_prompt(question, hits),
                         backend=cfg["backend"], model=cfg["model"] or None,
                         detail=cfg["detail"], language=cfg["language"])
        err = None
    except Exception as e:
        ans, err = None, str(e)
    return hits, ans, err, t_r, time.perf_counter() - t1


def source_row(n, h, show_text=True):
    c1, c2 = st.columns([1, 4])
    with c1:
        img = slide_path(h["video_id"], h.get("slide_id"))
        if img:
            st.image(str(img))
        else:
            st.markdown(f"### [{n}]")
    with c2:
        stamp = f"{llm.fmt(h['start'])} – {llm.fmt(h['end'])}"
        score = h.get("rerank_score", h.get("score", 0))
        if h.get("url"):
            sep = "&" if "?" in h["url"] else "?"
            st.markdown(f"**[{n}] {h['video_id']}** · "
                        f"[▶ {stamp}]({h['url']}{sep}t={int(h['start'])}s) · "
                        f"`{score:+.3f}`")
        else:
            st.markdown(f"**[{n}] {h['video_id']}** · {stamp} · `{score:+.3f}`")
        if show_text:
            st.caption(h["text"][:350] + ("..." if len(h["text"]) > 350 else ""))


# ---------------------------------------------------------------- sidebar

st.sidebar.title("⚙️ Configuration")

available = index_dirs()
if not available:
    st.error("No index found. Build one:\n\n"
             "`python3 stage3_index.py --chunking slide`")
    st.stop()

index_dir = st.sidebar.selectbox("Index", available)

st.sidebar.subheader("Retrieval")
mode = st.sidebar.radio("Search mode", ["hybrid", "dense", "bm25"],
                        help="dense = meaning · bm25 = exact terms · "
                             "hybrid = both, fused with RRF")
rerank = st.sidebar.checkbox("Cross-encoder rerank")
reranker = RERANKERS[st.sidebar.selectbox("Reranker model", list(RERANKERS),
                                          disabled=not rerank)]
k = st.sidebar.slider("Chunks used (k)", 1, 15, 5)

st.sidebar.subheader("Answer")
backend = st.sidebar.radio("Backend", ["auto", "groq", "ollama"],
                           help="auto falls back to local Ollama if offline")
model = st.sidebar.text_input("Model", llm.DEFAULT_MODELS.get(backend, ""))
detail = st.sidebar.select_slider("Length", list(llm.DETAIL_PROMPTS),
                                  value="normal")

st.sidebar.divider()
if st.sidebar.button("🔄 Reload index"):
    st.cache_resource.clear()
    st.cache_data.clear()
    st.rerun()

retr = get_retriever(index_dir, fingerprint(index_dir))
videos = sorted({c["video_id"] for c in retr.chunks})

st.sidebar.caption(f"**{retr.meta['n_chunks']}** chunks · "
                   f"{retr.meta['embed_model'].split('/')[-1]}")
for v in videos:
    st.sidebar.caption(f"• {v} ({sum(1 for c in retr.chunks if c['video_id']==v)})")


# ---------------------------------------------------------------- header

st.title("🎓 Lecture RAG")
st.caption("Ask in your own language. Get an answer grounded in the "
           "recordings, with the slide and the exact moment it came from.")

tab_ask, tab_cmp, tab_lec, tab_sys = st.tabs(
    ["🔍 Ask", "⚖️ Compare", "📚 Lectures", "🛠️ System"])


# ================================================================ ASK

with tab_ask:
    c1, c2 = st.columns([3, 1])
    with c1:
        question = st.text_input(
            "Your question", key="q_ask",
            placeholder="ask in English, Hindi, Telugu, Tamil...")
    with c2:
        language = st.selectbox("Answer in", list(llm.LANGUAGES), key="lang_ask")

    if language != "English" and "multi" not in index_dir:
        st.info("This index is English-only, so the answer will be translated "
                "but a question written in another language will retrieve "
                "poorly. For true cross-lingual search build "
                "`stage3_index.py --chunking slide --embed multi`.")

    a1, a2, a3 = st.columns([1, 1, 3])
    go = a1.button("Ask", type="primary", use_container_width=True)
    compare_norag = a2.checkbox("Show no-RAG baseline",
                                help="Same question with retrieval switched "
                                     "off. This is what your project adds.")

    cfg = dict(mode=mode, rerank=rerank, reranker=reranker, k=k,
               backend=backend, model=model, detail=detail, language=language)

    if go and question.strip():
        with st.spinner("Searching lectures..."):
            hits, ans, err, t_r, t_g = run_query(retr, question, cfg)

        if err:
            st.error(err)
        elif not hits:
            st.warning("Nothing retrieved.")
        else:
            st.session_state.setdefault("history", []).insert(
                0, {"q": question, "a": ans, "hits": hits, "cfg": dict(cfg)})

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval", f"{t_r*1000:.0f} ms")
            m2.metric("Generation", f"{t_g:.1f} s")
            m3.metric("Chunks used", len(hits))
            m4.metric("Top score",
                      f"{hits[0].get('rerank_score', hits[0].get('score',0)):+.3f}")

            left, right = st.columns([3, 2])
            with left:
                st.subheader("Answer")
                st.write(ans)
                st.download_button(
                    "⬇ Save as notes",
                    data=f"# {question}\n\n{ans}\n\n## Sources\n" + "\n".join(
                        f"- {h['video_id']} {llm.fmt(h['start'])}" for h in hits),
                    file_name="revision_note.md", mime="text/markdown")
            with right:
                st.subheader("Watch it")
                play(hits[0])
                st.caption(f"{hits[0]['video_id']} · from "
                           f"{llm.fmt(hits[0]['start'])}")
                img = slide_path(hits[0]["video_id"], hits[0].get("slide_id"))
                if img:
                    st.image(str(img),
                             caption=f"Slide at {llm.fmt(hits[0]['start'])}")

            if compare_norag:
                st.divider()
                st.subheader("Without retrieval")
                with st.spinner("Asking the same model with no context..."):
                    try:
                        st.warning(llm.raw_answer(question, backend=backend,
                                                  model=model or None,
                                                  language=language))
                        st.caption("Same model, no lecture context. Compare "
                                   "with the answer above — the difference is "
                                   "the entire contribution of this project.")
                    except Exception as e:
                        st.error(str(e))

            st.divider()
            st.subheader("Sources")
            for n, h in enumerate(hits, 1):
                source_row(n, h)

            with st.expander("🔬 Retrieval inspector — exactly what the LLM saw"):
                st.caption("If an answer is wrong, look here first. Usually the "
                           "retrieved text simply does not contain the answer, "
                           "and no LLM could have got it right.")
                st.code(llm.build_prompt(question, hits), language="text")

    if st.session_state.get("history"):
        with st.expander(f"🕘 This session ({len(st.session_state['history'])})"):
            for item in st.session_state["history"][:10]:
                st.markdown(f"**{item['q']}**")
                st.caption((item["a"] or "")[:220] + "...")
                st.divider()


# ================================================================ COMPARE

with tab_cmp:
    st.subheader("Run one question through two configurations")
    st.caption("This is your ablation, live. Fixed vs slide-aware chunking, "
               "dense vs hybrid, with vs without reranking — whatever you need "
               "to defend.")

    cq = st.text_input("Question", key="q_cmp",
                       placeholder="the same question, two pipelines")

    cA, cB = st.columns(2)
    with cA:
        st.markdown("**Configuration A**")
        iA = st.selectbox("Index", available, key="iA")
        mA = st.radio("Mode", ["hybrid", "dense", "bm25"], key="mA",
                      horizontal=True)
        rA = st.checkbox("Rerank", key="rA")
    with cB:
        st.markdown("**Configuration B**")
        iB = st.selectbox("Index", available,
                          index=min(1, len(available) - 1), key="iB")
        mB = st.radio("Mode", ["hybrid", "dense", "bm25"], key="mB",
                      horizontal=True, index=1)
        rB = st.checkbox("Rerank", key="rB", value=True)

    if st.button("Compare", type="primary") and cq.strip():
        results = []
        for label, idx, md, rr in [("A", iA, mA, rA), ("B", iB, mB, rB)]:
            r = get_retriever(idx, fingerprint(idx))
            c = dict(mode=md, rerank=rr, reranker=reranker, k=k,
                     backend=backend, model=model, detail=detail,
                     language="English")
            with st.spinner(f"Running {label}..."):
                results.append((label, idx, md, rr) + run_query(r, cq, c))

        for col, (label, idx, md, rr, hits, ans, err, t_r, t_g) in zip(
                st.columns(2), results):
            with col:
                st.markdown(f"### {label} — `{idx}` · {md}"
                            f"{' + rerank' if rr else ''}")
                st.caption(f"retrieval {t_r*1000:.0f} ms · generation {t_g:.1f} s")
                if err:
                    st.error(err)
                    continue
                st.write(ans)
                st.markdown("**Retrieved**")
                for n, h in enumerate(hits, 1):
                    sc = h.get("rerank_score", h.get("score", 0))
                    st.caption(f"[{n}] {llm.fmt(h['start'])}–{llm.fmt(h['end'])} "
                               f"`{sc:+.3f}` slide {h.get('slide_id')}")

        st.info("Do the two retrieve the same moment? If yes, the "
                "configurations are equivalent for this question. If no, note "
                "which one found the right chunk — that is a data point for "
                "your results chapter.")


# ================================================================ LECTURES

with tab_lec:
    vid = st.selectbox("Lecture", videos, key="lec_pick")
    slides = load_slides(vid)
    vchunks = [c for c in retr.chunks if c["video_id"] == vid]

    m1, m2, m3 = st.columns(3)
    m1.metric("Slides detected", len(slides))
    m2.metric("Chunks", len(vchunks))
    if vchunks:
        m3.metric("Length", llm.fmt(max(c["end"] for c in vchunks)))

    sub1, sub2, sub3, sub4 = st.tabs(
        ["Slides", "Transcript", "Question generator", "Revision notes"])

    with sub1:
        if not slides:
            st.info(f"No slides. Run `python3 stage2_slides.py "
                    f"--video lectures/{vid}.mp4`")
        else:
            per_row = 4
            for i in range(0, len(slides), per_row):
                for col, sl in zip(st.columns(per_row), slides[i:i + per_row]):
                    with col:
                        p = slide_path(vid, sl["slide_id"])
                        if p:
                            st.image(str(p))
                        st.caption(f"#{sl['slide_id']} · "
                                   f"{llm.fmt(sl['t_start'])} "
                                   f"({sl.get('duration', 0):.0f}s)")

    with sub2:
        needle = st.text_input("Find in transcript", key="tsearch")
        for c in sorted(vchunks, key=lambda x: x["start"]):
            if needle and needle.lower() not in c["text"].lower():
                continue
            with st.expander(f"{llm.fmt(c['start'])} – {llm.fmt(c['end'])}"
                             f"   · slide {c.get('slide_id')}"):
                cc1, cc2 = st.columns([1, 3])
                p = slide_path(vid, c.get("slide_id"))
                if p:
                    cc1.image(str(p))
                cc2.write(c["text"])

    with sub3:
        st.caption("Annotating 40-50 questions by hand is the slowest part of "
                   "your project. This drafts them from real chunks, with the "
                   "gold timestamp already filled in. You still edit and "
                   "verify every one — but editing beats writing from scratch.")
        n_q = st.slider("How many", 5, 30, 10)
        if st.button("Draft questions"):
            picks = random.sample(vchunks, min(n_q, len(vchunks)))
            drafted = []
            bar = st.progress(0.0)
            for i, c in enumerate(picks):
                try:
                    q = llm.answer(
                        f"Lecture excerpt:\n{c['text'][:900]}\n\n"
                        f"Write ONE exam-style question a student could ask "
                        f"that this excerpt answers. Output only the question.",
                        backend=backend, model=model or None, detail="brief")
                except Exception as e:
                    st.error(str(e))
                    break
                drafted.append({"id": f"q{i+1:03d}", "question": q.strip(),
                                "type": "factual", "video_id": vid,
                                "gold_start": c["start"], "gold_end": c["end"]})
                bar.progress((i + 1) / len(picks))
            if drafted:
                st.session_state["drafted"] = drafted
        if st.session_state.get("drafted"):
            st.json(st.session_state["drafted"][:3])
            st.download_button(
                "⬇ questions.json seed",
                data=json.dumps({"questions": st.session_state["drafted"]},
                                indent=2, ensure_ascii=False),
                file_name="questions.json", mime="application/json")
            st.warning("Add ~20% 'absent' questions by hand — ones genuinely "
                       "NOT in the lectures. They measure whether the system "
                       "refuses honestly instead of hallucinating, and an "
                       "auto-generator cannot invent them.")


    with sub4:
        st.caption("A study sheet for this lecture where every point links "
                   "back to the moment it was taught. Click a timestamp and "
                   "the professor explains it.")
        nc1, nc2 = st.columns([1, 1])
        note_lang = nc1.selectbox("Notes language", list(llm.LANGUAGES),
                                  key="note_lang")
        if nc2.button("Generate notes", type="primary"):
            import stage11_notes
            with st.spinner("Reading the lecture section by section..."):
                try:
                    st.session_state["notes"] = stage11_notes.make_notes(
                        retr, vid, backend, model or None, note_lang,
                        verbose=False)
                except Exception as e:
                    st.error(str(e))
        if st.session_state.get("notes"):
            st.download_button("⬇ Download notes",
                               data=st.session_state["notes"],
                               file_name=f"{vid}_notes.md",
                               mime="text/markdown")
            st.markdown(st.session_state["notes"])


# ================================================================ SYSTEM

with tab_sys:
    st.subheader("What is actually running")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown(f"""
**Pipeline**

1. Whisper → timestamped transcript
2. SSIM frame comparison → slide boundaries
3. Slide-aware chunking (one slide + what was said over it)
4. Embedding → FAISS, plus a BM25 index
5. Dense + BM25 retrieval fused with RRF `1/(60+rank)`
6. Optional cross-encoder rerank
7. LLM answers from retrieved excerpts only

**Live configuration**

- Index `{index_dir}` · {retr.meta['n_chunks']} chunks
- Embeddings `{retr.meta['embed_model']}`
- Mode `{mode}`{' + rerank' if rerank else ''} · k={k}
- Backend `{backend}` · `{model}`
""")
    with s2:
        spans = [c["end"] - c["start"] for c in retr.chunks]
        words = [len(c["text"].split()) for c in retr.chunks]
        st.markdown(f"""
**Chunk statistics**

- Mean span `{sum(spans)/len(spans):.0f}s` · longest `{llm.fmt(max(spans))}`
- Mean length `{sum(words)/len(words):.0f}` words
- With a slide reference `{sum(1 for c in retr.chunks if c.get('slide_id') is not None)}`

**Offline capability**

Embedding, BM25, FAISS and reranking all run locally. Only text generation
needs the network, and `auto` falls back to Ollama when it is unavailable.
So the system degrades rather than fails.
""")
    st.divider()
    st.caption(
        "Prior work: Hemmat et al. (2025), *Adaptive Chunking for VideoRAG "
        "Pipelines with a Newly Gathered Bilingual Educational Dataset*, "
        "CSICC, DOI 10.1109/CSICC65765.2025.10967455. This project "
        "reimplements slide-aware chunking under CPU-only constraints with "
        "free models, on Indian-accented lecture content.")
