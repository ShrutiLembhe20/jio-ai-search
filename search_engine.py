"""Hybrid retrieval engine.

Pipeline (per query):
  embed query  ─┐
                ├─ parallel → BM25 keyword search + kNN vector search
  (cached)      ┘                 │
                      Reciprocal Rank Fusion (RRF)
                                  │
                       rerank (cross-encoder or heuristic)
                                  │
                        results + snippets + confidence

Backends: Elasticsearch (default) or a built-in in-memory engine that is used
automatically when Elasticsearch is not running, so the app never fully breaks.
"""
import difflib
import hashlib
import json
import math
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import requests

import config as C
from data_loader import BASE, clean_text, load_documents
from store import store

# ───────────────────────── text helpers ─────────────────────────
STOP = set("a an the is are was be to of in on for and or my me i it how do does can what why when where "
           "with from this that at by as so if not no your you we our any get".split())


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def tok(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP]


def normalize_vector(vec):
    mag = math.sqrt(sum(float(v) * float(v) for v in vec))
    return [float(v) / mag for v in vec] if mag else [float(v) for v in vec]


# ───────────────────────── embeddings ─────────────────────────
CACHE_FILE = BASE / "data" / "embeddings_cache.json"
_cache_lock = threading.Lock()
_disk_cache = None


def _key(text):
    return hashlib.sha1(f"{C.EMBEDDING_MODEL}|{text}".encode("utf-8")).hexdigest()


def load_disk_cache():
    global _disk_cache
    if _disk_cache is None:
        try:
            _disk_cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            _disk_cache = {}
    return _disk_cache


def save_disk_cache():
    with _cache_lock:
        CACHE_FILE.write_text(json.dumps(load_disk_cache()), encoding="utf-8")


def _hf_embed(texts):
    if not C.HF_TOKEN:
        raise RuntimeError("HF_TOKEN is not set, so embeddings are unavailable.")
    headers = {"Authorization": f"Bearer {C.HF_TOKEN}", "Content-Type": "application/json"}
    out = []
    for i in range(0, len(texts), C.EMBEDDING_BATCH_SIZE):
        batch = texts[i:i + C.EMBEDDING_BATCH_SIZE]
        for attempt in range(4):
            r = requests.post(C.HF_API_URL, headers=headers, timeout=C.HF_TIMEOUT_SECONDS,
                              json={"inputs": batch, "options": {"wait_for_model": True}})
            if r.status_code in (429, 503) and attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        payload = r.json()
        if isinstance(payload, dict):
            raise RuntimeError(f"Hugging Face embedding error: {payload}")
        vectors = [payload] if payload and isinstance(payload[0], (int, float)) else payload
        if len(vectors) != len(batch):
            raise RuntimeError("Unexpected Hugging Face response shape.")
        for v in vectors:
            if v and isinstance(v[0], list):  # token-level output → mean pool
                v = [sum(float(row[j]) for row in v) / len(v) for j in range(len(v[0]))]
            if len(v) != C.EMBEDDING_DIMENSION:
                raise ValueError(f"Expected {C.EMBEDDING_DIMENSION} dims, got {len(v)}.")
            out.append(normalize_vector(v))
    return out


def embed_documents(texts):
    """Embed with an on-disk cache, so re-indexing never repeats paid/slow API calls."""
    cache = load_disk_cache()
    texts = [clean_text(t) for t in texts]
    missing = [t for t in dict.fromkeys(texts) if _key(t) not in cache]
    if missing:
        for t, v in zip(missing, _hf_embed(missing)):
            cache[_key(t)] = [round(x, 6) for x in v]
        save_disk_cache()
    return [cache[_key(t)] for t in texts]


_query_cache = OrderedDict()


def embed_query(query):
    q = clean_text(query).lower()
    if q in _query_cache:
        _query_cache.move_to_end(q)
        return _query_cache[q]
    cached = load_disk_cache().get(_key(clean_text(query)))
    vec = cached or _hf_embed([clean_text(query)])[0]
    _query_cache[q] = vec
    if len(_query_cache) > 512:
        _query_cache.popitem(last=False)
    return vec


# ───────────────────────── backends ─────────────────────────
def _hit(doc_id, source, score):
    src = {k: v for k, v in source.items() if k not in ("embedding", "search_text")}
    return {"id": doc_id, "source": src, "score": float(score)}


class MemoryBackend:
    """BM25 + brute-force cosine in pure Python (fine for thousands of docs)."""
    name = "in-memory"

    def __init__(self, docs):
        self.docs = {d["id"]: d for d in docs}
        self.tokens = {}
        for d in docs:
            self.tokens[d["id"]] = (tok(d["title"]) * 4 + tok(" ".join(d["questions"])) * 2 +
                                    tok(" ".join(d["tags"])) * 2 + tok(d["category"]) * 2 +
                                    tok(d["content"]))
        self.N = max(len(docs), 1)
        self.avgdl = sum(len(t) for t in self.tokens.values()) / self.N or 1
        self.df = {}
        for toks in self.tokens.values():
            for w in set(toks):
                self.df[w] = self.df.get(w, 0) + 1
        cache = load_disk_cache()
        self.vectors = {d["id"]: cache.get(_key(d["search_text"])) for d in docs}

    def lexical(self, query, n, category=None):
        terms = []
        for w in tok(query):
            if w not in self.df:  # typo tolerance
                close = difflib.get_close_matches(w, self.df.keys(), 1, 0.8)
                w = close[0] if close else w
            terms.append(w)
        hits = []
        for did, toks in self.tokens.items():
            d = self.docs[did]
            if category and d["category"] != category:
                continue
            dl, score = len(toks), 0.0
            for w in terms:
                tf = toks.count(w)
                if tf:
                    idf = math.log(1 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / self.avgdl))
            if score > 0:
                hits.append(_hit(did, d, score))
        return sorted(hits, key=lambda h: -h["score"])[:n]

    def vector(self, qvec, n, category=None):
        hits = []
        for did, vec in self.vectors.items():
            d = self.docs[did]
            if vec is None or (category and d["category"] != category):
                continue
            hits.append(_hit(did, d, (1 + sum(a * b for a, b in zip(qvec, vec))) / 2))
        return sorted(hits, key=lambda h: -h["score"])[:n]

    def has_vectors(self):
        return any(v is not None for v in self.vectors.values())


class ElasticBackend:
    name = "elasticsearch"
    _EXCL = {"excludes": ["embedding", "search_text"]}

    def __init__(self, client):
        self.client = client

    def lexical(self, query, n, category=None):
        q = {"bool": {"must": [{"multi_match": {
            "query": query, "type": "best_fields", "fuzziness": "AUTO",
            "fields": ["title^4", "questions^3", "tags^2", "category^2", "content"]}}]}}
        if category:
            q["bool"]["filter"] = [{"term": {"category": category}}]
        res = self.client.search(index=C.INDEX_NAME, size=n, query=q, _source=self._EXCL)
        return [_hit(h["_id"], h["_source"], h["_score"]) for h in res["hits"]["hits"]]

    def vector(self, qvec, n, category=None):
        knn = {"field": "embedding", "query_vector": qvec, "k": n, "num_candidates": max(100, n * 5)}
        if category:
            knn["filter"] = {"term": {"category": category}}
        res = self.client.search(index=C.INDEX_NAME, size=n, knn=knn, _source=self._EXCL)
        return [_hit(h["_id"], h["_source"], h["_score"]) for h in res["hits"]["hits"]]

    def has_vectors(self):
        return True


_memory = None
_backend_state = {"t": 0, "backend": None}
_backend_lock = threading.Lock()


def get_memory():
    global _memory
    if _memory is None:
        # Redis is the primary data store; the JSON files are the fallback
        _memory = MemoryBackend(store.docs_load() or load_documents())
    return _memory


def get_client():
    from elasticsearch import Elasticsearch
    return Elasticsearch(C.ELASTICSEARCH_URL, request_timeout=15)


def get_backend():
    """Use Elasticsearch when it is up and indexed; re-check every 15 seconds."""
    with _backend_lock:
        if time.time() - _backend_state["t"] < 15 and _backend_state["backend"]:
            return _backend_state["backend"]
        backend = None
        try:
            client = get_client()
            if client.ping() and client.indices.exists(index=C.INDEX_NAME):
                backend = ElasticBackend(client)
        except Exception:
            backend = None
        _backend_state.update(t=time.time(), backend=backend or get_memory())
        return _backend_state["backend"]


# ───────────────────────── fusion + rerank ─────────────────────────
def reciprocal_rank_fusion(lexical, vector):
    """RRF: score = Σ 1 / (k + rank). Rewards documents ranked well by either list."""
    cands = {}
    for label, ranked in (("bm25", lexical), ("vec", vector)):
        for rank, h in enumerate(ranked, 1):
            c = cands.setdefault(h["id"], {"id": h["id"], "source": h["source"], "rrf": 0.0})
            c[f"{label}_rank"] = rank
            c[f"{label}_score"] = h["score"]
            c["rrf"] += 1.0 / (C.RRF_K + rank)
    return sorted(cands.values(), key=lambda c: -c["rrf"])


_rerank_state = {"down_until": 0}


def _cross_encoder(query, cands):
    headers = {"Authorization": f"Bearer {C.HF_TOKEN}"}
    url = f"https://router.huggingface.co/hf-inference/models/{C.RERANKER_MODEL}"

    def score(c):
        s = c["source"]
        r = requests.post(url, headers=headers, timeout=C.RERANKER_TIMEOUT, json={
            "inputs": {"text": query, "text_pair": f'{s["title"]}. {s["content"]}'}})
        r.raise_for_status()
        out = r.json()
        out = out[0] if out and isinstance(out[0], list) else out
        return max(out, key=lambda x: x["score"])["score"] if isinstance(out, list) else float(out)

    with ThreadPoolExecutor(max_workers=len(cands)) as ex:
        return list(ex.map(score, cands))


def _heuristic(query, cands):
    qt = set(tok(query))
    max_bm = max([c.get("bm25_score", 0) for c in cands] + [1e-9])
    scores = []
    for c in cands:
        s = c["source"]
        pool = set(tok(" ".join(
    [s.get("title", "")] +
    s.get("tags", []) +
    s.get("questions", [])
)))
        overlap = len(qt & pool) / max(len(qt), 1)
        bm = c.get("bm25_score", 0) / max_bm
        if "vec_score" in c:
            v = min(max((c["vec_score"] - 0.5) * 2, 0), 1)
            scores.append(0.55 * v + 0.30 * bm + 0.15 * overlap)
        else:
            scores.append(0.70 * bm + 0.30 * overlap)
    return scores


def rerank(query, cands):
    mode = C.RERANKER_MODE
    if mode == "off" or len(cands) < 2:
        return cands, "off"
    used, scores = "heuristic", None
    if mode in ("auto", "cross") and C.HF_TOKEN and time.time() > _rerank_state["down_until"]:
        try:
            scores, used = _cross_encoder(query, cands), "cross-encoder"
        except Exception:
            _rerank_state["down_until"] = time.time() + 300  # circuit breaker: 5 min
    if scores is None:
        scores = _heuristic(query, cands)
    for c, s in zip(cands, scores):
        c["rerank"] = float(s)
    return sorted(cands, key=lambda c: -c["rerank"]), used


# ───────────────────────── snippets ─────────────────────────
def best_snippet(query, content, max_sentences=2):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content) if s.strip()]
    if len(sents) <= max_sentences:
        return content
    qt = set(tok(query))
    scored = sorted(range(len(sents)), key=lambda i: (-len(qt & set(tok(sents[i]))), i))
    keep = sorted(scored[:max_sentences])
    return " ".join(sents[i] for i in keep)


# ───────────────────────── main search ─────────────────────────
def coverage(query, results):
    """Share of the query's meaningful words that appear in the top results."""
    qt = set(tok(query))
    if not qt:
        return 0.0
    pool = set()
    for r in results[:3]:
        pool |= set(tok(" ".join([r["title"], r["content"], " ".join(r["tags"]), " ".join(r.get("questions", []))])))
    return len(qt & pool) / len(qt)


def search(query, top_k=C.TOP_K, category=None):
    t0 = time.perf_counter()
    query = clean_text(query)
    if not query:
        return {"results": [], "meta": {}}
    ckey = hashlib.sha1(f"{query.lower()}|{top_k}|{category}|{store.docs_version()}".encode()).hexdigest()
    cached = store.cache_get(ckey)
    if cached:
        cached["meta"].update(cached=True, took_ms=round((time.perf_counter() - t0) * 1000))
        return cached
    out = _search_uncached(query, top_k, category, t0)
    if not out["meta"].get("warnings"):
        store.cache_set(ckey, out)
    return out


def _search_uncached(query, top_k, category, t0):
    backend = get_backend()
    warnings = []

    def do_vector():
        try:
            if not backend.has_vectors():
                return []
            return backend.vector(embed_query(query), C.VECTOR_CANDIDATES, category)
        except Exception as exc:
            warnings.append(f"vector search skipped: {exc}")
            return []

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_vec = ex.submit(do_vector)
        lexical = backend.lexical(query, C.LEXICAL_CANDIDATES, category)
        vector = f_vec.result()

    fused = reciprocal_rank_fusion(lexical, vector)[: max(C.RERANK_CANDIDATES, top_k)]
    ranked, reranker = rerank(query, fused)
    ranked = ranked[:top_k]

    results = []
    for pos, c in enumerate(ranked, 1):
        s = c["source"]
        results.append({
            "id": c["id"],
"title": s.get("title", ""),
"category": s.get("category", "General"),
"tags": s.get("tags", []),
"content": s.get("content", ""),
"questions": s.get("questions", []),
            "source_name": s.get("source_name", ""), "source_url": s.get("source_url", ""),
            "verified_on": s.get("verified_on", ""),
            "snippet": best_snippet(query, s["content"]),
            "scores": {k: c[k] for k in ("rrf", "bm25_score", "vec_score", "rerank") if k in c},
            "ranks": {"keyword": c.get("bm25_rank"), "semantic": c.get("vec_rank"), "final": pos},
        })

    cov = coverage(query, results)
    if vector:
        confidence = max([c["vec_score"] for c in ranked if "vec_score" in c] + [0])
        confident = confidence >= C.CONFIDENCE_THRESHOLD or cov >= 0.5
    else:
        confidence, confident = None, bool(lexical) and cov >= 0.5
    meta = {"in_scope": bool(results) and confident, "coverage": round(cov, 2), "cached": False,"backend": backend.name, "vector_search": bool(vector), "reranker": reranker,
            "keyword_hits": len(lexical), "vector_hits": len(vector), "confident": confident,
            "confidence": confidence, "warnings": warnings,
            "took_ms": round((time.perf_counter() - t0) * 1000)}
    return {"results": results, "meta": meta}


# ───────────────────────── suggestions ─────────────────────────
def suggestions(prefix, limit=7):
    """Instant autocomplete from titles + example questions (in-process, ~1 ms)."""
    prefix = clean_text(prefix).lower()
    if len(prefix) < 2:
        return []
    ptoks = prefix.split()
    pstems = set(tok(prefix))
    scored = {}
    for d in get_memory().docs.values():
        for text, kind in [(d["title"], "topic")] + [(q, "question") for q in d["questions"]]:
            low = text.lower()
            score = 0.0
            if low.startswith(prefix):
                score = 100
            elif prefix in low:
                score = 70
            else:
                words = re.findall(r"[a-z0-9]+", low)
                last = ptoks[-1]
                if all(any(w.startswith(p) for w in words) for p in ptoks):
                    score = 55
                else:
                    ov = len(pstems & set(tok(low))) / max(len(pstems), 1)
                    score = 40 * ov if ov >= 0.5 else 0
                    if not score:  # typo tolerance on whole words, e.g. "slwo" -> "slow"
                        if all(difflib.get_close_matches(p, words, 1, 0.75) for p in ptoks):
                            score = 30
            if score:
                score += 4 if kind == "question" else 0
                key = low
                if key not in scored or scored[key][0] < score:
                    scored[key] = (score, {"text": text, "kind": kind, "category": d["category"]})
    best = sorted(scored.values(), key=lambda x: (-x[0], len(x[1]["text"])))
    return [b[1] for b in best[:limit]]


def categories():
    return sorted({d["category"] for d in get_memory().docs.values()})


def related_questions(query, results, limit=4):
    q = query.lower().strip(" ?")
    out = []
    for r in results[:4]:
        for text in r.get("questions", []) + [r["title"]]:
            if text.lower().strip(" ?") != q and text not in out:
                out.append(text)
    return out[:limit]
