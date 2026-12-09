"""Embedding the chunks and storing them in a FAISS index on disk."""

import json
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .ingest import CHUNK_CHARS, Chunk, load_pdf

EMBED_MODEL = "intfloat/multilingual-e5-base"   # PL + EN in one vector space
INDEX_ROOT = Path(__file__).resolve().parent.parent / "index"
INDEX_VERSION = 2   # bump when chunking/extraction changes, so old indexes are rebuilt


def index_dir(chunk_chars: int) -> Path:
    """One index per chunk size, so indexes built with different sizes do not overwrite each other."""
    return INDEX_ROOT / f"chunks_{chunk_chars}"


@lru_cache(maxsize=1)
def embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


def embed_passages(chunks: list[Chunk]) -> np.ndarray:
    # E5 models expect the "passage: " / "query: " prefixes.
    texts = [f"passage: {c.title}\n{c.text}" for c in chunks]
    return embedder().encode(texts, batch_size=32, normalize_embeddings=True,
                             show_progress_bar=True).astype("float32")


def embed_query(question: str) -> np.ndarray:
    return embedder().encode([f"query: {question}"], normalize_embeddings=True).astype("float32")


def _manifest(pdf_dir: Path) -> dict:
    return {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(pdf_dir.glob("*.pdf"))}


def _full_manifest(pdf_dir: Path, chunk_chars: int) -> dict:
    return {"version": INDEX_VERSION, "model": EMBED_MODEL, "chunk_chars": chunk_chars,
            "files": _manifest(pdf_dir)}


def is_current(pdf_dir: Path, chunk_chars: int = CHUNK_CHARS) -> bool:
    try:
        saved = json.loads((index_dir(chunk_chars) / "manifest.json").read_text())
    except FileNotFoundError:
        return False
    return saved == _full_manifest(pdf_dir, chunk_chars)


def build(pdf_dir: Path, chunk_chars: int = CHUNK_CHARS) -> int:
    chunks = [c for path in sorted(pdf_dir.glob("*.pdf")) for c in load_pdf(path, chunk_chars)]
    vectors = embed_passages(chunks)
    index = faiss.IndexFlatIP(vectors.shape[1])          # inner product = cosine on unit vectors
    index.add(vectors)

    out = index_dir(chunk_chars)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "chunks.json").write_text(
        json.dumps([c.to_dict() for c in chunks], ensure_ascii=False), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(_full_manifest(pdf_dir, chunk_chars)))
    load.cache_clear()
    return len(chunks)


@lru_cache(maxsize=None)
def load(chunk_chars: int = CHUNK_CHARS) -> tuple[faiss.Index, list[Chunk]]:
    path = index_dir(chunk_chars)
    index = faiss.read_index(str(path / "faiss.index"))
    raw = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
    return index, [Chunk(**c) for c in raw]
