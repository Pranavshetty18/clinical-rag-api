"""Chunking + TF-IDF retrieval.

The rest of the app only depends on `TfidfIndex.search()`. To upgrade to
embeddings later, write a `FaissIndex` with the same `add`/`search`
interface (encode chunks with e.g. sentence-transformers, store vectors in
FAISS, return cosine scores) and swap it in `app/main.py` — nothing else
changes. TF-IDF is the dependency-light baseline: exact keyword matching,
no model download, no API key, and easy to explain/debug.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    chunk_id: str
    note_id: str
    patient_id: str
    text: str
    # Text actually vectorised. Defaults to ``text``; main.py sets it to
    # the lexicon-expanded form so an English query can find a romanised
    # Kannada/Hindi note, while citations still quote the original.
    index_text: str | None = None


def chunk_text(text: str, max_chars: int = 400) -> list[str]:
    """Greedy sentence packing: keep sentences whole, cap chunk size."""
    chunks, current = [], ""
    for sentence in SENTENCE_RE.split(text.strip()):
        if current and len(current) + 1 + len(sentence) > max_chars:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


class TfidfIndex:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def add(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self._rebuild()

    def clear(self) -> None:
        """Drop all chunks (used by the eval harness between cases)."""
        self.chunks = []
        self._vectorizer = None
        self._matrix = None

    def _rebuild(self) -> None:
        # Refit from scratch on each ingest: fine at demo scale (hundreds
        # of chunks), wrong at production scale — that's what FAISS/an
        # incremental index is for.
        self._vectorizer = TfidfVectorizer(stop_words="english",
                                           ngram_range=(1, 2))
        try:
            self._matrix = self._vectorizer.fit_transform(
                c.index_text or c.text for c in self.chunks)
        except ValueError:  # empty vocabulary (all stop-words)
            self._matrix = None

    def search(self, query: str, top_k: int = 3,
               patient_id: str | None = None) -> list[tuple[Chunk, float]]:
        if self._matrix is None or not self.chunks:
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).ravel()
        ranked = sorted(
            ((self.chunks[i], float(scores[i])) for i in range(len(scores))
             if patient_id is None or self.chunks[i].patient_id == patient_id),
            key=lambda pair: pair[1], reverse=True,
        )
        return [(c, s) for c, s in ranked[:top_k] if s > 0.0]
