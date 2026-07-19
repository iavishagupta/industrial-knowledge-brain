"""
Retrieval layer for the RAG copilot.

Uses TF-IDF + cosine similarity so the whole prototype runs offline with
zero external model downloads or API keys required for retrieval itself
(only the answer-generation step needs an LLM). This is a legitimate
production pattern (BM25/TF-IDF hybrid retrieval) and is straightforward to
swap for dense embeddings (sentence-transformers / OpenAI / Voyage) by
replacing `_vectorize` — the rest of the pipeline (chunking, citation
tracking, reranking hook) is unchanged either way.
"""
from __future__ import annotations
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from store import store


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    doc_type: str
    text: str
    score: float


class Retriever:
    def __init__(self):
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None
        self.chunk_ids: list[str] = []
        self._dirty = True

    def mark_dirty(self):
        self._dirty = True

    def _rebuild(self):
        self.chunk_ids = list(store.chunks.keys())
        texts = [store.chunks[cid].text for cid in self.chunk_ids]
        if not texts:
            self.vectorizer = None
            self.matrix = None
            self._dirty = False
            return
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), max_df=0.95, min_df=1
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        self._dirty = False

    def search(self, query: str, top_k: int = 5, doc_type: str | None = None) -> list[RetrievedChunk]:
        if self._dirty:
            self._rebuild()
        if self.vectorizer is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked = sorted(zip(self.chunk_ids, sims), key=lambda x: x[1], reverse=True)
        results = []
        for cid, score in ranked:
            if score <= 0:
                continue
            chunk = store.chunks[cid]
            if doc_type and chunk.doc_type != doc_type:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    doc_type=chunk.doc_type,
                    text=chunk.text,
                    score=float(score),
                )
            )
            if len(results) >= top_k:
                break
        return results


retriever = Retriever()
