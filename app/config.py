"""All settings in one place. Override any of them in .env

Why one file? Every other module imports `config`, so changing a number (for example the
chunk size) never means hunting through the code. Each value can also be overridden
with an environment variable, which is how you configure the app in Docker or in the cloud.
New words (embedding, chunk, BM25, reranker...) are explained in GLOSSARY.md.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]          # project root
load_dotenv(BASE / ".env")                          # copies KEY=value lines from .env into os.environ

# Where things live on disk
DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE / "data" / "docs"))                         # the policy files we answer from
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE / "index"))                               # built by `python -m app.ingest`
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", BASE / ".cache" / "fastembed"))    # downloaded models (once)

COMPANY = os.getenv("COMPANY_NAME", "Northwind Retail")
# Embedding model: turns a piece of text into 384 numbers (a "vector") that capture its MEANING.
# Texts with similar meaning get similar vectors. Small, free, and runs on a normal laptop CPU.
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")            # 384-dim, ~70 MB
# Reranker: reads the question and a chunk TOGETHER and scores how well the chunk answers it.
# More accurate than vector search, but slower, so we only use it on the top candidates.
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")   # cross-encoder, ~80 MB

# Chunking: an LLM can't read every document for every question, so we cut documents into
# small pieces ("chunks") and send only the few relevant ones.
#   too big   -> one chunk mixes several topics and the search gets less precise
#   too small -> a rule gets cut in half and loses its context
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))          # characters per chunk (about 1-2 paragraphs)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))    # repeat the end of one chunk at the start of the next,
                                                        # so a sentence on the border is never lost
CANDIDATES_K = int(os.getenv("CANDIDATES_K", 10))       # from each retriever (vector, BM25)
FINAL_K = int(os.getenv("FINAL_K", 4))                  # chunks given to the LLM (fewer = cheaper + less noise)
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", 6))      # previous messages used for follow-ups
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")     # password for the admin endpoints: CHANGE IT in .env
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")   # websites allowed to call the API (CORS);
                                                                 # "*" = any site, fine locally, not in production
