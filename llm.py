"""RAG answer generation: retrieved documents → grounded, cited, streamed answer."""
import json
import re
import time

import requests

import config as C
from search_engine import tok

SYSTEM = (
    "You are Jio AI Search, a concise telecom support assistant. Answer ONLY using the numbered "
    "sources provided. Cite sources inline like [1] or [2]. Use short numbered steps for procedures. "
    "Never invent prices, offers, phone numbers or policies; tell the user to verify current details "
    "in the official app or website. If the sources do not answer the question, say so briefly. "
    "Keep the answer under 120 words."
)


def llm_enabled():
    if C.LLM_MODE == "off":
        return False
    return bool(C.HF_TOKEN) or C.LLM_MODE == "on"


def _messages(query, results):
    ctx = "\n\n".join(f"[{i}] {r['title']} ({r['category']}): {r['content']}"
                      for i, r in enumerate(results[:4], 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{ctx}\n\nQuestion: {query}"}]


def _stream_llm(query, results):
    r = requests.post(C.LLM_URL, stream=True, timeout=(5, C.LLM_TIMEOUT),
                      headers={"Authorization": f"Bearer {C.HF_TOKEN}"},
                      json={"model": C.LLM_MODEL, "messages": _messages(query, results),
                            "stream": True, "max_tokens": C.LLM_MAX_TOKENS, "temperature": 0.2})
    r.raise_for_status()
    got = False
    for raw in r.iter_lines():
        line = raw.decode("utf-8", "ignore") if raw else ""
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = json.loads(data)["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, ValueError):
            continue
        if delta:
            got = True
            yield delta
    if not got:
        raise RuntimeError("LLM returned no text")


def _extractive(query, results, confident):
    """Grounded fallback: pick the best sentences from the top sources (no hallucination possible)."""
    if not results or not confident:
        return ("I couldn't find a confident answer in the knowledge base. "
                "Try rephrasing, or contact support for personal help.")
    qt = set(tok(query))
    top = results[0]
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", top["content"]) if s.strip()]
    ranked = sorted(range(len(sents)), key=lambda i: (-len(qt & set(tok(sents[i]))), i))
    keep = sorted(ranked[:3])
    text = f"**{top['title']}** — " + " ".join(sents[i] for i in keep) + " [1]"
    if len(results) > 1:
        text += f"\n\nYou may also want: **{results[1]['title']}** [2]."
    return text


def stream_answer(query, results, confident):
    """Yields ("mode", name) once, then ("token", text) chunks."""
    if llm_enabled() and results and confident:
        try:
            gen = _stream_llm(query, results)
            first = next(gen)
            yield ("mode", f"llm:{C.LLM_MODEL}")
            yield ("token", first)
            for t in gen:
                yield ("token", t)
            return
        except StopIteration:
            pass
        except Exception:
            pass  # fall through to extractive answer
    yield ("mode", "extractive")
    words = re.findall(r"\S+\s*", _extractive(query, results, confident))
    for i in range(0, len(words), 3):
        yield ("token", "".join(words[i:i + 3]))
        time.sleep(0.015)
