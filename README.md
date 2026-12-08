# Jio AI Search — Hybrid Search + RAG (ChatGPT-style)

Type a question, press **Enter**. No search button. You get live suggestions while typing, a streamed
AI answer with citations, ranked source cards and related questions.

## Pipeline

```
Collect & clean data (data_loader.py)
        ↓
Generate embeddings (Hugging Face, cached on disk)         ← ingest.py
        ↓
Index text + vectors directly in Elasticsearch (BM25 + HNSW dense_vector)
─────────────────────────────── at query time ───────────────────────────────
Embed query (cached) ─┐
                      ├─ parallel: BM25 keyword search + kNN vector search
                      ┘
        ↓
Reciprocal Rank Fusion (RRF):  score = Σ 1/(60 + rank)
        ↓
Rerank (HF cross-encoder, auto-fallback to local heuristic)
        ↓
RAG: top documents → LLM → grounded answer with [1][2] citations (streamed)
```

| Technique | Where |
|---|---|
| Embeddings | `search_engine.py` → `embed_documents / embed_query` (all-MiniLM-L6-v2, 384-d) |
| Vector search | `ElasticBackend.vector` (kNN, cosine) |
| Semantic search | query vector vs document vectors, so "money deducted" finds "payment pending" |
| Hybrid BM25 + vector | `ElasticBackend.lexical` + `.vector` run in parallel |
| RRF | `reciprocal_rank_fusion()` |
| Reranking | `rerank()` (cross-encoder or heuristic) |
| RAG | `llm.py` (grounded prompt, streaming, extractive fallback) |

## What's new in v3
- **Real Jio data** (`data/knowledge_base.json`, 27 articles): customer-care numbers, porting (SMS PORT to 1900), balance checks,
  recharge, current 2026 plans, SIM, roaming, fraud reporting, Maharashtra appellate authority. Each article carries `source_name`,
  `source_url` and `verified_on`, and every result card shows a clickable source link.
- **Redis** (`store.py`): knowledge-base documents (`jio:docs`), per-browser recent searches, popular searches, and a 5-minute search
  cache. If Redis is down, the app falls back to in-memory storage automatically.
- **Popup for unrelated questions:** "weather on mars" or "pizza recipe" opens a message instead of showing wrong results.
- **Recent searches with delete:** list on the home page and in the dropdown, a × on each item and a "Clear all" button.

> Plan prices change often and vary by circle. Plan articles are from public news reports (dated), so confirm in MyJio.
> Troubleshooting articles (slow internet, no network, etc.) are general guidance, marked as such in `source_name`.

## Run it (Windows PowerShell)

```powershell
python -m pip install -r requirements.txt
$env:HF_TOKEN = "hf_your_token"          # https://huggingface.co/settings/tokens
docker compose up -d                      # Elasticsearch :9200 + Redis :6379
python ingest.py --recreate               # clean → Redis → embed → index text + vectors
python -m uvicorn api:app --reload
```
Open **http://127.0.0.1:8000** (one server serves both API and UI; Streamlit is no longer needed).

### No Docker / no token?
The app still runs. It falls back to an **in-memory BM25 engine** and a grounded extractive answer, and
the UI tells you vector search is off. Add `HF_TOKEN` and Elasticsearch for full hybrid search + LLM answers.

## How the popup decides "not related"
A query is in scope when the top results cover at least half of its meaningful words, or the vector similarity is above
`CONFIDENCE_THRESHOLD` (0.66 in `config.py`). Raise it for stricter filtering, lower it to be more forgiving.

## Redis keys
`jio:docs` (hash) · `jio:recent:<browser-id>` (list) · `jio:popular` (sorted set) · `jio:cache:<hash>` (TTL) · `jio:docs_version`

## UI features
- Press **Enter** to search (↑/↓ to move through suggestions)
- Google-style dropdown: recent searches (removable) + popular searches when empty, live suggestions when typing,
  typo-tolerant ("slwo" → "slow")
- Streaming AI answer, clickable `[1]` citations that scroll to the source
- Category filters, related-question chips, shareable `?q=` URLs
- **Show ranking details** toggle: keyword rank, semantic rank, RRF and rerank scores per result
- Low-confidence guard: says "no confident answer" instead of making things up

## Add your own data
- Edit `data/knowledge_base.json` (fields: `id, title, category, content, tags, questions`), or
- Drop `.txt` / `.md` files into `data/docs/` (auto-chunked into ~120-word pieces), then re-run `python ingest.py --recreate`.
  Embeddings are cached in `data/embeddings_cache.json`, so only new text is sent to Hugging Face.

## Configuration (`config.py` / environment)
| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | RAG answer model (any chat model your HF provider offers) |
| `LLM_MODE` | `auto` | `auto` (use when token exists), `on`, `off` |
| `RERANKER_MODE` | `auto` | `auto`, `cross`, `heuristic`, `off` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder via HF |
| `CONFIDENCE_THRESHOLD` | `0.60` | Below this the app declines to answer |

If you change `EMBEDDING_MODEL`/`EMBEDDING_DIMENSION`, run `python ingest.py --recreate`.

## API
`POST /ask` (SSE stream) · `POST /search` · `GET/DELETE /recent` · `DELETE /recent/all` · `GET /suggestions?prefix=` · `GET /popular` · `GET /categories` · `GET /health` · docs at `/docs`

## Troubleshooting
- Check `http://127.0.0.1:8000/health`: it shows the active backend (`elasticsearch` / `in-memory`), whether vectors, the LLM and the token are available.
- `401/403` from HF: token invalid or model not enabled for your inference providers. Change `LLM_MODEL`/`RERANKER_MODEL`; the app falls back automatically.
- Reranker failures trigger a 5-minute circuit breaker and use the local heuristic instead.
