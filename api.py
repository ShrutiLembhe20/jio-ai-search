import json
from pathlib import Path

import re

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config as C
import llm
import search_engine as se
from store import store

app = FastAPI(title="Jio AI Search API", version="2.0.0")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def client_id(x_client_id):
    cid = re.sub(r"[^A-Za-z0-9_-]", "", x_client_id or "")[:64]
    return cid or "anon"


OUT_OF_SCOPE_MESSAGE = ("This doesn't look related to Jio services. I can help with plans, recharge, "
                        "data balance, SIM and porting, network issues, billing, roaming and support.")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=C.TOP_K, ge=1, le=20)
    category: str | None = None


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    backend = se.get_backend()
    return {"api": "ok", "backend": backend.name, "vectors": backend.has_vectors(),
            "hf_token": bool(C.HF_TOKEN), "llm": llm.llm_enabled(),
            "reranker": C.RERANKER_MODE, "documents": len(se.get_memory().docs), **store.info()}


@app.post("/search")
def search_endpoint(req: SearchRequest):
    try:
        out = se.search(req.query, req.top_k, req.category)
        if out["meta"].get("in_scope"):
            store.popular_incr(req.query)
        return {"query": req.query, **out}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask")
def ask(req: SearchRequest, x_client_id: str = Header(default="")):
    cid = client_id(x_client_id)
    """Server-sent events: results arrive first (fast), then the answer streams token by token."""
    def stream():
        try:
            out = se.search(req.query, req.top_k, req.category)
            results, meta = out["results"], out["meta"]
            store.recent_add(cid, req.query)
            if not meta.get("in_scope"):
                yield sse("out_of_scope", {"message": OUT_OF_SCOPE_MESSAGE, "query": req.query,
                                           "examples": store.popular_top(4) or C.DEFAULT_POPULAR[:4],
                                           "meta": meta})
                yield sse("done", {"related": [], "mode": "out_of_scope"})
                return
            store.popular_incr(req.query)
            yield sse("results", {"results": results, "meta": meta})
            mode = "none"
            for kind, value in llm.stream_answer(req.query, results, meta.get("confident", False)):
                if kind == "mode":
                    mode = value
                    yield sse("mode", {"mode": value})
                else:
                    yield sse("token", {"text": value})
            yield sse("done", {"related": se.related_questions(req.query, results), "mode": mode})
        except Exception as exc:
            yield sse("error", {"message": str(exc)})
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/suggestions")
def suggestions_endpoint(prefix: str = Query(default=""), limit: int = 7):
    return {"suggestions": se.suggestions(prefix, min(max(limit, 1), 10))}


@app.get("/popular")
def popular(limit: int = 6):
    top = store.popular_top(limit)
    for q in C.DEFAULT_POPULAR:        # pad with defaults until real traffic exists
        if len(top) >= limit:
            break
        if q not in top:
            top.append(q)
    return {"popular": top[:limit]}


@app.get("/recent")
def recent(x_client_id: str = Header(default="")):
    return {"recent": store.recent_list(client_id(x_client_id))}


@app.delete("/recent")
def recent_delete(q: str, x_client_id: str = Header(default="")):
    store.recent_delete(client_id(x_client_id), q)
    return {"recent": store.recent_list(client_id(x_client_id))}


@app.delete("/recent/all")
def recent_clear(x_client_id: str = Header(default="")):
    store.recent_clear(client_id(x_client_id))
    return {"recent": []}


@app.get("/categories")
def categories():
    return {"categories": se.categories()}


@app.get("/config")
def ui_config():
    return {"title": C.APP_TITLE, "support_label": C.SUPPORT_LABEL,
            "email": C.CONTACT_EMAIL, "whatsapp": C.WHATSAPP_URL}
