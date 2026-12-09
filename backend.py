"""Interface between the Streamlit frontend and the RAG pipeline."""

from dataclasses import dataclass, field
from pathlib import Path

import ollama

from rag import generate, index, retrieve
from rag.ingest import CHUNK_CHARS

PDF_DIR = Path(__file__).resolve().parent / "pdf_files"
MODEL = generate.MODEL
TOP_K = 5


@dataclass
class Source:
    number: int          # the [n] used in the answer text
    document: str
    page: int
    text: str
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    found: bool = True
    retrieved: list[Source] = field(default_factory=list)   # every passage given to the model


def list_documents() -> list[str]:
    return sorted(p.name for p in PDF_DIR.glob("*.pdf"))


def model_available() -> bool:
    try:
        return any(m.model == MODEL for m in ollama.list().models)
    except Exception:
        return False


def save_upload(name: str, data: bytes) -> bool:
    """Save an uploaded PDF to the collection; returns False if it is not a PDF."""
    if not data.startswith(b"%PDF"):
        return False
    PDF_DIR.mkdir(exist_ok=True)
    (PDF_DIR / Path(name).name).write_bytes(data)
    return True


def index_is_current(chunk_chars: int = CHUNK_CHARS) -> bool:
    return index.is_current(PDF_DIR, chunk_chars)


def build_index(chunk_chars: int = CHUNK_CHARS) -> int:
    """Index all PDFs; returns the number of chunks."""
    return index.build(PDF_DIR, chunk_chars)


def answer(question: str, top_k: int = TOP_K, chunk_chars: int = CHUNK_CHARS, verify: bool = True) -> Answer:
    """verify=False skips the second LLM pass; it only adds warnings and never changes the answer."""
    if not index_is_current(chunk_chars):
        build_index(chunk_chars)

    refusal = generate.not_found(generate.detect_language(question))
    hits = retrieve.retrieve(question, top_k, chunk_chars)
    if not hits:                                   # nothing relevant: refuse without calling the LLM
        return Answer(refusal, found=False)
    retrieved = [Source(n, h.chunk.document, h.chunk.page, h.chunk.text, h.score)
                 for n, h in enumerate(hits, start=1)]

    text = generate.generate(question, hits)
    if generate.is_not_found(text):
        return Answer(refusal, found=False, retrieved=retrieved)

    valid, invalid = generate.cited_numbers(text, len(hits))
    warnings = []
    if invalid:
        warnings.append(f"The answer cites sources that do not exist: {invalid}.")
    if not valid:
        warnings.append("The answer contains no citations — treat it with caution.")
    unsupported = generate.verify(question, text, hits) if verify else []
    if unsupported:
        warnings.append("Verification found claims not supported by the sources: "
                        + "; ".join(unsupported))

    return Answer(text, [retrieved[n - 1] for n in valid], warnings, retrieved=retrieved)
