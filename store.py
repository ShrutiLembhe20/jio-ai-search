"""Redis data layer with automatic in-memory fallback.

Keys
  jio:docs                hash   doc_id -> JSON document (the knowledge base)
  jio:docs_version        string bumped by ingest.py (invalidates the cache)
  jio:recent:<client>     list   most-recent-first search history per browser
  jio:popular             zset   query -> number of in-scope searches
  jio:cache:<sha1>        string cached search response (TTL)
If Redis is not running everything still works (data lives in process memory).
"""
import json
import threading
import time
from collections import Counter

import config as C

try:
    import redis
except ImportError:  # redis package missing
    redis = None


class Store:
    def __init__(self, client=None):
        self._client = client
        self._checked = 0.0
        self._ok = client is not None
        self._lock = threading.Lock()
        # fallbacks
        self._recent, self._popular, self._cache = {}, Counter(), {}

    # ---------- connection ----------
    def _r(self):
        if self._client is not None and self._ok and time.time() - self._checked < 30:
            return self._client
        with self._lock:
            if redis is None and self._client is None:
                return None
            try:
                if self._client is None:
                    self._client = redis.Redis.from_url(C.REDIS_URL, decode_responses=True,
                                                        socket_connect_timeout=1, socket_timeout=2)
                self._client.ping()
                self._ok, self._checked = True, time.time()
                return self._client
            except Exception:
                self._ok, self._checked = False, time.time()
                self._client = None if redis is not None else self._client
                return None

    def info(self):
        r = self._r()
        return {"redis": bool(r), "url": C.REDIS_URL if r else None}

    def _safe(self, fn, fallback):
        r = self._r()
        if r is None:
            return fallback()
        try:
            return fn(r)
        except Exception:
            self._ok = False
            return fallback()

    # ---------- documents ----------
    def docs_save(self, docs):
        def go(r):
            pipe = r.pipeline()
            pipe.delete("jio:docs")
            for d in docs:
                pipe.hset("jio:docs", d["id"], json.dumps(d, ensure_ascii=False))
            pipe.incr("jio:docs_version")
            pipe.execute()
            return True
        return self._safe(go, lambda: False)

    def docs_load(self):
        def go(r):
            raw = r.hvals("jio:docs")
            return sorted((json.loads(x) for x in raw), key=lambda d: d["id"]) if raw else None
        return self._safe(go, lambda: None)

    def docs_version(self):
        return self._safe(lambda r: r.get("jio:docs_version") or "0", lambda: "0")

    # ---------- recent searches ----------
    def recent_add(self, cid, q):
        q = q.strip()
        def go(r):
            key = f"jio:recent:{cid}"
            pipe = r.pipeline()
            pipe.lrem(key, 0, q)
            pipe.lpush(key, q)
            pipe.ltrim(key, 0, C.RECENT_LIMIT - 1)
            pipe.expire(key, 60 * 60 * 24 * 90)
            pipe.execute()
        def fb():
            items = [x for x in self._recent.get(cid, []) if x != q]
            self._recent[cid] = ([q] + items)[: C.RECENT_LIMIT]
        self._safe(go, fb)

    def recent_list(self, cid, n=None):
        n = n or C.RECENT_LIMIT
        return self._safe(lambda r: r.lrange(f"jio:recent:{cid}", 0, n - 1),
                          lambda: list(self._recent.get(cid, []))[:n])

    def recent_delete(self, cid, q):
        def fb():
            self._recent[cid] = [x for x in self._recent.get(cid, []) if x != q]
        self._safe(lambda r: r.lrem(f"jio:recent:{cid}", 0, q), fb)

    def recent_clear(self, cid):
        self._safe(lambda r: r.delete(f"jio:recent:{cid}"), lambda: self._recent.pop(cid, None))

    # ---------- popular searches ----------
    def popular_incr(self, q):
        q = q.strip().lower()
        self._safe(lambda r: r.zincrby("jio:popular", 1, q), lambda: self._popular.update([q]))

    def popular_top(self, n=6):
        def fb():
            return [q for q, _ in self._popular.most_common(n)]
        return self._safe(lambda r: r.zrevrange("jio:popular", 0, n - 1), fb)

    # ---------- search cache ----------
    def cache_get(self, key):
        def go(r):
            v = r.get(f"jio:cache:{key}")
            return json.loads(v) if v else None
        def fb():
            hit = self._cache.get(key)
            return hit[1] if hit and hit[0] > time.time() else None
        return self._safe(go, fb)

    def cache_set(self, key, value, ttl=None):
        ttl = ttl or C.CACHE_TTL_SECONDS
        def go(r):
            r.setex(f"jio:cache:{key}", ttl, json.dumps(value, ensure_ascii=False))
        def fb():
            if len(self._cache) > 500:
                self._cache.clear()
            self._cache[key] = (time.time() + ttl, value)
        self._safe(go, fb)


store = Store()
