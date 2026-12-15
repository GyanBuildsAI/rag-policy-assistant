"""Ingestion: load documents -> split into chunks -> embed -> store (Chroma + chunks.jsonl for BM25).

Run:  python -m app.ingest                     (re-run whenever documents change)
      CHUNK_SIZE=400 python -m app.ingest      (try other chunk sizes)
"""
import json
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config


class FastEmbedEmbeddings(Embeddings):
    """Adapter: fastembed model -> LangChain Embeddings interface (2 methods).
    Chroma calls these two methods and never needs to know which model is behind them."""

    def __init__(self, model_name: str, cache_dir: str):
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)   # downloads once, ~70 MB

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()     # bge uses a query prefix internally


def get_embeddings() -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(config.EMBED_MODEL, str(config.MODEL_CACHE_DIR))


def load_documents(folder: Path) -> list[Document]:
    """.md/.txt as whole documents; .pdf one Document per page (keeps page numbers for citations)."""
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in (".md", ".txt"):
            docs.append(Document(path.read_text(encoding="utf-8"), metadata={"source": path.name}))
        elif path.suffix.lower() == ".pdf":
            for i, page in enumerate(PdfReader(str(path)).pages, 1):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append(Document(text, metadata={"source": path.name, "page": i}))
    if not docs:
        raise SystemExit(f"No .md/.txt/.pdf files in {folder}")
    return docs


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """1) split Markdown by headings (keeps sections together and records the section name)
       2) split long sections by size with overlap
       3) prepend a short header (document + section) so each chunk is self-explanatory."""
    by_heading = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section"), ("###", "subsection")], strip_headers=False)
    by_size = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                             separators=["\n\n", "\n", ". ", " ", ""])
    chunks = []
    for doc in docs:
        parts = by_heading.split_text(doc.page_content) if doc.metadata["source"].endswith(".md") else [doc]
        title = next((p.metadata["title"] for p in parts if p.metadata.get("title")), doc.metadata["source"])
        for part in parts:
            meta = doc.metadata | {k: v for k, v in part.metadata.items() if k != "title"}
            for piece in by_size.split_text(part.page_content):
                section = " > ".join(x for x in (meta.get("section"), meta.get("subsection")) if x)
                header = f"[{title}{' | ' + section if section else ''}]"
                chunks.append(Document(f"{header}\n{piece}", metadata=meta | {"title": title, "section": section}))
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}::{i}"
        c.metadata["section"] = c.metadata.get("section", "")
        c.metadata.pop("subsection", None)
    return chunks


def build_index(docs_dir: Path = config.DOCS_DIR, index_dir: Path = config.INDEX_DIR,
                chunk_size: int = config.CHUNK_SIZE, chunk_overlap: int = config.CHUNK_OVERLAP) -> int:
    chunks = split_documents(load_documents(docs_dir), chunk_size, chunk_overlap)
    if index_dir.exists():
        shutil.rmtree(index_dir)                                  # full rebuild = simple + consistent
    index_dir.mkdir(parents=True)
    Chroma.from_documents(chunks, get_embeddings(), ids=[c.metadata["chunk_id"] for c in chunks],
                          collection_name="policies", persist_directory=str(index_dir / "chroma"),
                          collection_metadata={"hnsw:space": "cosine"})
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:   # same chunks for BM25
        for c in chunks:
            f.write(json.dumps({"text": c.page_content, "metadata": c.metadata}, ensure_ascii=False) + "\n")
    return len(chunks)


if __name__ == "__main__":
    n = build_index()
    print(f"indexed {n} chunks from {config.DOCS_DIR} (chunk_size={config.CHUNK_SIZE}, "
          f"overlap={config.CHUNK_OVERLAP}) -> {config.INDEX_DIR}")
