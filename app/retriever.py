"""Hybrid retrieval: vector search + BM25 keyword search -> Reciprocal Rank Fusion -> reranker.

    r = HybridRetriever()
    r.retrieve("how many sick days do I get?", mode="hybrid_rerank")   # also: vector | bm25 | hybrid
"""
import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from app import config
from app.ingest import get_embeddings

STOPWORDS = set("a an the is are am of to in on for and or with my i me do does can what how when "
                "who which much many be it this that at by from as you your we our".split())
MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion: score(doc) = sum over lists of 1 / (k + rank). Robust, no score tuning."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, index_dir: Path = config.INDEX_DIR):
        chunks_file = index_dir / "chunks.jsonl"
        if not chunks_file.exists():
            raise SystemExit("Index not found. Run: python -m app.ingest")
        self.chunks = {}
        for line in chunks_file.read_text(encoding="utf-8").splitlines():
            c = json.loads(line)
            self.chunks[c["metadata"]["chunk_id"]] = c
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(self.chunks[i]["text"]) for i in self.ids])
        self.vectors = Chroma(collection_name="policies", embedding_function=get_embeddings(),
                              persist_directory=str(index_dir / "chroma"))
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:                                # load the model only when first needed
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._reranker = TextCrossEncoder(model_name=config.RERANK_MODEL, cache_dir=str(config.MODEL_CACHE_DIR))
        return self._reranker

    def vector_search(self, query: str, k: int) -> list[str]:
        return [d.metadata["chunk_id"] for d in self.vectors.similarity_search(query, k=k)]

    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in best if scores[i] > 0]

    def rerank(self, query: str, ids: list[str]) -> list[tuple[str, float]]:
        scores = list(self.reranker.rerank(query, [self.chunks[i]["text"] for i in ids]))
        return sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)

    def retrieve(self, query: str, mode: str = "hybrid_rerank", k: int = config.FINAL_K,
                 candidates: int = config.CANDIDATES_K) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "vector":
            ranked = [(i, None) for i in self.vector_search(query, k)]
        elif mode == "bm25":
            ranked = [(i, None) for i in self.bm25_search(query, k)]
        else:
            fused = rrf([self.vector_search(query, candidates), self.bm25_search(query, candidates)])
            ranked = self.rerank(query, fused[:candidates]) if mode == "hybrid_rerank" else [(i, None) for i in fused]
        return [{"id": i, "score": s, "text": self.chunks[i]["text"], **self.chunks[i]["metadata"]}
                for i, s in ranked[:k]]


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Can I carry forward unused leave?"
    r = HybridRetriever()
    for mode in MODES:
        hits = r.retrieve(q, mode)
        print(f"\n== {mode} ==")
        for h in hits:
            score = f"{h['score']:.2f}" if h["score"] is not None else "  - "
            print(f"  {score}  {h['source']:28s} {h['section'][:45]}")
