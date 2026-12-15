"""All settings in one place. Override any of them in .env"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parents[1]          # project root
load_dotenv(BASE / ".env")

DOCS_DIR = Path(os.getenv("DOCS_DIR", BASE / "data" / "docs"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", BASE / "index"))
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", BASE / ".cache" / "fastembed"))

COMPANY = os.getenv("COMPANY_NAME", "Northwind Retail")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")            # 384-dim, ~70 MB
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")   # cross-encoder, ~80 MB

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))          # characters per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))
CANDIDATES_K = int(os.getenv("CANDIDATES_K", 10))       # from each retriever (vector, BM25)
FINAL_K = int(os.getenv("FINAL_K", 4))                  # chunks given to the LLM
HISTORY_TURNS = int(os.getenv("HISTORY_TURNS", 6))      # previous messages used for follow-ups
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "change-me")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
