#!/usr/bin/env python3
"""
One interface, two backends.

  groq    fast, free tier, needs internet
  ollama  runs on your laptop, no internet, no API key, slower

Having both is not just insurance against the college wifi dying during your
demo - it lets you claim the system is model-agnostic and can run fully
offline, which matters for institutions that cannot send lecture content to
a third-party API.
"""

import os

SYSTEM_PROMPT = """You are a teaching assistant answering questions about recorded lectures.

Rules:
- Answer using ONLY the numbered lecture excerpts given to you.
- If the excerpts do not contain the answer, say exactly: "That wasn't covered in the indexed lectures."
- Do not add outside knowledge, even if you are confident it is correct.
- Cite the excerpt number in square brackets after each claim, like [2].
- The excerpts come from automatic speech recognition and may contain
  transcription errors. Interpret obvious errors sensibly and use the correct
  technical term."""

DETAIL_PROMPTS = {
    "brief": "Be direct and concise. Two or three sentences.",
    "normal": "Explain properly in one or two paragraphs. Define any technical "
              "term you use.",
    "detailed": "Explain thoroughly, as if writing revision notes. Use two to "
                "four paragraphs. Define technical terms, give the reasoning "
                "behind each point, and include any example the lecturer used.",
}

# The lectures stay in English. Only the ANSWER is translated. This is the
# whole point of cross-lingual retrieval: a student who can follow an English
# lecture but struggles to phrase a question in English can ask in their own
# language and read the explanation in their own language.
LANGUAGES = {
    "English": None,
    "Hindi": "Hindi (Devanagari script)",
    "Telugu": "Telugu",
    "Tamil": "Tamil",
    "Kannada": "Kannada",
    "Malayalam": "Malayalam",
    "Bengali": "Bengali",
    "Marathi": "Marathi",
    "Gujarati": "Gujarati",
    "Punjabi": "Punjabi",
    "Odia": "Odia",
}


def build_system_prompt(detail="normal", language="English"):
    parts = [SYSTEM_PROMPT, DETAIL_PROMPTS[detail]]
    target = LANGUAGES.get(language)
    if target:
        parts.append(
            f"Write your entire answer in {target}. Keep established technical "
            f"terms in English inside brackets the first time you use them, "
            f"for example: प्रक्रिया (process). Students need to recognise the "
            f"English term in their textbook and exam."
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------- backends

def _groq(system, user, model, max_tokens=1200):
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY not set. Put it in .env")
    resp = Groq(api_key=key).chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


def _ollama(system, user, model, max_tokens=1200):
    """
    Talks to a local Ollama server over plain HTTP - no extra SDK needed.

    Setup:
        curl -fsSL https://ollama.com/install.sh | sh
        ollama pull qwen2.5:3b-instruct      # ~2GB, works on 4 cores
    """
    import requests

    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    try:
        r = requests.post(
            f"{host}/api/chat",
            json={
                "model": model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "stream": False,
                "options": {"temperature": 0.2, "num_predict": max_tokens},
            },
            timeout=600,      # generous: a 3B model on 4 CPU cores is slow
        )
        r.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {host}. Is it running? Try: ollama serve")
    return r.json()["message"]["content"]


BACKENDS = {"groq": _groq, "ollama": _ollama}

DEFAULT_MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "ollama": "qwen2.5:3b-instruct",     # multilingual and small enough for CPU
    "auto": "llama-3.3-70b-versatile",
}


def answer(user_prompt, backend="groq", model=None, detail="normal",
           language="English", max_tokens=1200):
    """
    backend:
      groq    online, ~2s, needs internet and a key
      ollama  offline, runs here, slow on CPU but always available
      auto    try groq, silently fall back to ollama if the network is down

    Note what does NOT need the network: embedding the question, BM25, FAISS
    search and reranking all run locally. Only the final text generation calls
    out. So with 'auto' the system degrades gracefully rather than dying -
    retrieval still works, only the writing gets slower.
    """
    system = build_system_prompt(detail, language)

    if backend == "auto":
        try:
            return _groq(system, user_prompt,
                         model or DEFAULT_MODELS["groq"], max_tokens)
        except Exception as e:
            print(f"  [groq unavailable: {type(e).__name__}] falling back to "
                  f"local ollama - this will be slower")
            try:
                return _ollama(system, user_prompt,
                               DEFAULT_MODELS["ollama"], max_tokens)
            except Exception as e2:
                raise RuntimeError(
                    f"Both backends failed.\n  groq:   {e}\n  ollama: {e2}\n"
                    f"Check your internet and .env, or start ollama: ollama serve")

    if backend not in BACKENDS:
        raise ValueError(f"unknown backend '{backend}'. use: groq, ollama, auto")
    model = model or DEFAULT_MODELS[backend]
    return BACKENDS[backend](system, user_prompt, model, max_tokens)


def raw_answer(question, backend="groq", model=None, language="English",
               max_tokens=600):
    """
    Answer with NO retrieved context at all.

    This exists purely to demonstrate what your project adds. Ask the same
    question with and without retrieval: without it the model either refuses
    or invents plausible-sounding lecture content. Side by side, that is the
    most convincing fifteen seconds of any RAG demo.
    """
    system = ("You are answering a student's question about a specific "
              "recorded lecture that you have NOT been given access to. "
              "Answer from general knowledge only. Be brief.")
    target = LANGUAGES.get(language)
    if target:
        system += f" Write your answer in {target}."

    if backend == "auto":
        try:
            return _groq(system, question, model or DEFAULT_MODELS["groq"], max_tokens)
        except Exception:
            return _ollama(system, question, DEFAULT_MODELS["ollama"], max_tokens)
    return BACKENDS[backend](system, question,
                             model or DEFAULT_MODELS[backend], max_tokens)


def fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def build_prompt(query, hits):
    blocks = []
    for n, h in enumerate(hits, 1):
        head = f"[{n}] {h['video_id']} ({fmt(h['start'])} - {fmt(h['end'])})"
        body = h["text"]
        if h.get("ocr_text"):
            body += f"\n(text visible on the slide: {h['ocr_text']})"
        blocks.append(f"{head}\n{body}")
    return ("Lecture excerpts:\n\n" + "\n\n".join(blocks)
            + f"\n\n---\n\nStudent's question: {query}")
