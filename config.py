"""Central configuration. Every value can be overridden with an environment variable."""
import os

def _env(name, default):
    return os.getenv(name, default)

# ---------- Embeddings (Hugging Face hosted) ----------
HF_TOKEN = _env("HF_TOKEN", "")
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = int(_env("EMBEDDING_DIMENSION", "384"))
HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{EMBEDDING_MODEL}"
HF_TIMEOUT_SECONDS = 60
EMBEDDING_BATCH_SIZE = 16

# ---------- Elasticsearch ----------
ELASTICSEARCH_URL = _env("ELASTICSEARCH_URL", "http://localhost:9200")
INDEX_NAME = _env("INDEX_NAME", "jio_ai_knowledge")

# ---------- Retrieval ----------
TOP_K = 6                  # results shown
LEXICAL_CANDIDATES = 20    # BM25 candidates
VECTOR_CANDIDATES = 20     # kNN candidates
RRF_K = 60                 # Reciprocal Rank Fusion constant
RERANK_CANDIDATES = 10     # how many fused hits get reranked
CONFIDENCE_THRESHOLD = 0.66  # vector score (0..1); below this and with no keyword coverage = out of scope

# ---------- Reranker ----------
# "auto"    -> try the Hugging Face cross-encoder, fall back to the built-in heuristic
# "cross"   -> cross-encoder only (falls back if it fails)
# "heuristic" -> fast local reranker (no network)
# "off"     -> keep RRF order
RERANKER_MODE = _env("RERANKER_MODE", "auto")
RERANKER_MODEL = _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANKER_TIMEOUT = 3.0

# ---------- LLM for RAG answers (Hugging Face router, OpenAI-compatible) ----------
# "auto" -> use the LLM when HF_TOKEN exists, otherwise grounded extractive answer
LLM_MODE = _env("LLM_MODE", "auto")          # auto | on | off
LLM_MODEL = _env("LLM_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
LLM_URL = "https://router.huggingface.co/v1/chat/completions"
LLM_MAX_TOKENS = 380
LLM_TIMEOUT = 25

# ---------- UI ----------
APP_TITLE = "Jio AI Search"
SUPPORT_LABEL = "Need more help?"
CONTACT_EMAIL = "support@example.com"
WHATSAPP_URL = "https://wa.me/"
DEFAULT_POPULAR = ["prepaid plans", "how to recharge online", "check data balance",
                   "slow internet", "payment pending", "port my number"]

# ---------- Redis (recent searches, popular searches, result cache, document store) ----------
REDIS_URL = _env("REDIS_URL", "redis://localhost:6379/0")
RECENT_LIMIT = 10
CACHE_TTL_SECONDS = 300
