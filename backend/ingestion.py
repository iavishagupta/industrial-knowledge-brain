"""
Ingestion pipeline: turns a raw file into a Document + Chunks in the store,
and does lightweight doc-type classification so downstream agents
(compliance, knowledge graph) know how to treat each document.
"""
from __future__ import annotations
import datetime
import io
import re

from store import store, Document, Chunk

CHUNK_SIZE_WORDS = 140
CHUNK_OVERLAP_WORDS = 30

DOC_TYPE_KEYWORDS = {
    "maintenance_log": ["work order", "maintenance log", "vibration", "technician", "shift"],
    "safety_procedure": ["standard operating procedure", "sop-", "permit issuance", "scope"],
    "regulatory": ["oisd-std", "factory act", "section 8.", "section 9."],
    "inspection_report": ["inspection report", "inspector", "findings", "recommendation"],
}


def classify_doc_type(text: str) -> str:
    lowered = text.lower()
    scores = {k: sum(1 for kw in kws if kw in lowered) for k, kws in DOC_TYPE_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


def read_pdf_bytes(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def ingest_document(filename: str, raw_text: str) -> Document:
    doc_id = store.next_id("doc")
    doc_type = classify_doc_type(raw_text)
    doc = Document(
        id=doc_id,
        filename=filename,
        doc_type=doc_type,
        text=raw_text,
        ingested_at=datetime.datetime.utcnow().isoformat() + "Z",
    )
    store.documents[doc_id] = doc

    for idx, chunk_body in enumerate(chunk_text(raw_text)):
        cid = store.next_id("chk")
        store.chunks[cid] = Chunk(
            id=cid,
            doc_id=doc_id,
            filename=filename,
            doc_type=doc_type,
            text=chunk_body,
            chunk_index=idx,
        )
    return doc
