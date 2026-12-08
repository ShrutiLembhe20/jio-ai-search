"""Collect → clean → embed → index text AND vectors straight into Elasticsearch."""
import argparse

from elasticsearch import helpers

import config as C
from data_loader import load_documents
from search_engine import embed_documents, get_client
from store import store

MAPPING = {"properties": {
    "title": {"type": "text"},
    "category": {"type": "keyword"},
    "tags": {"type": "text"},
    "questions": {"type": "text"},
    "content": {"type": "text"},
    "source_name": {"type": "keyword"},
    "source_url": {"type": "keyword", "index": False},
    "verified_on": {"type": "keyword"},
    "search_text": {"type": "text"},
    "embedding": {"type": "dense_vector", "dims": C.EMBEDDING_DIMENSION,
                  "index": True, "similarity": "cosine"},
}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recreate", action="store_true", help="Delete and rebuild the index")
    ap.add_argument("--skip-es", action="store_true", help="Only load Redis + embedding cache")
    args = ap.parse_args()

    docs = load_documents()
    print(f"Loaded and cleaned {len(docs)} documents.")
    if store.docs_save(docs):
        print("Saved documents to Redis (jio:docs).")
    else:
        print("Redis not reachable: documents stay in data/knowledge_base.json (start Redis with docker compose up -d).")
    if args.skip_es:
        print("Generating embeddings (cached on disk)...")
        embed_documents([d["search_text"] for d in docs])
        return

    client = get_client()
    if not client.ping():
        raise SystemExit("Elasticsearch is not reachable. Start it with: docker compose up -d")
    if args.recreate and client.indices.exists(index=C.INDEX_NAME):
        client.indices.delete(index=C.INDEX_NAME)
    if not client.indices.exists(index=C.INDEX_NAME):
        client.indices.create(index=C.INDEX_NAME, mappings=MAPPING)

    print("Generating embeddings (cached on disk)...")
    vectors = embed_documents([d["search_text"] for d in docs])
    actions = [{"_op_type": "index", "_index": C.INDEX_NAME, "_id": d["id"],
                "_source": {**d, "embedding": v}} for d, v in zip(docs, vectors)]
    helpers.bulk(client, actions, refresh=True)
    print(f"Indexed {len(actions)} documents with vectors into '{C.INDEX_NAME}'.")
    print("Start the app:  python -m uvicorn api:app --reload   then open http://127.0.0.1:8000")


if __name__ == "__main__":
    main()
