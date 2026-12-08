"""Step 1 of the pipeline: collect and clean data, then chunk long documents."""
import json
import re
from pathlib import Path

BASE = Path(__file__).parent
KB_FILE = BASE / "data" / "knowledge_base.json"
DOCS_DIR = BASE / "data" / "docs"
CHUNK_WORDS = 120
CHUNK_OVERLAP = 20


def clean_text(value):
    value = re.sub(r"<[^>]+>", " ", str(value or ""))      # strip stray HTML
    return re.sub(r"\s+", " ", value).strip()


def _unique(items):
    out = []
    for item in items:
        item = clean_text(item)
        if item and item.lower() not in [o.lower() for o in out]:
            out.append(item)
    return out


def normalize(doc):
    item = dict(doc)
    item["id"] = clean_text(item.get("id")) or clean_text(item.get("title")).lower().replace(" ", "-")
    item["title"] = clean_text(item.get("title"))
    item["category"] = clean_text(item.get("category")) or "General"
    item["content"] = clean_text(item.get("content"))
    item["tags"] = _unique(item.get("tags", []))
    item["questions"] = _unique(item.get("questions", []))
    # One text blob is embedded per document: title + category + tags + questions + body
    item["search_text"] = " ".join(
        [item["title"], item["category"], " ".join(item["tags"]),
         " ".join(item["questions"]), item["content"]])
    return item


def chunk_words(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def load_documents():
    docs = []
    if KB_FILE.exists():
        for raw in json.loads(KB_FILE.read_text(encoding="utf-8")):
            docs.append(normalize(raw))
    if DOCS_DIR.exists():
        for path in sorted(DOCS_DIR.iterdir()):
            if path.suffix.lower() not in (".txt", ".md") or path.name.lower().startswith("readme"):
                continue
            text = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            title = path.stem.replace("_", " ").replace("-", " ").title()
            for i, chunk in enumerate(chunk_words(text), 1):
                docs.append(normalize({"id": f"{path.stem}-{i}", "title": title,
                                       "category": "Documents", "content": chunk,
                                       "tags": [path.stem], "questions": []}))
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document ids found in data files.")
    return docs
