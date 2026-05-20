"""Relevance filtering and keyword rescue for retrieved chunks."""

from __future__ import annotations

import re

from vector_store import RetrievedChunk

# Abstract questions ("which department…") often score low against long chunks.
MIN_RELEVANCE_SCORE = 0.22
RELATIVE_SCORE_MARGIN = 0.15
KEYWORD_SCORE_BOOST = 0.15
SMALL_CORPUS_CHUNK_LIMIT = 8
SMALL_CORPUS_MIN_SCORE = 0.08

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "and",
        "or",
        "as",
        "by",
        "with",
        "from",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "when",
        "why",
        "how",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "may",
        "might",
        "will",
        "shall",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "all",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "just",
        "also",
        "mentioned",
        "document",
        "pdf",
        "file",
        "uploaded",
        "say",
        "says",
        "said",
        "tell",
        "tells",
    }
)


def extract_query_terms(question: str, *, min_len: int = 3) -> list[str]:
    """Content terms from the question for lexical overlap checks."""
    tokens = re.findall(r"[a-z0-9]+", question.lower())
    return [t for t in tokens if len(t) >= min_len and t not in _STOPWORDS]


def keyword_overlap(chunk_text: str, question: str) -> bool:
    terms = extract_query_terms(question)
    if not terms:
        return False
    text = chunk_text.lower()
    return any(term in text for term in terms)


def effective_score(chunk: RetrievedChunk, question: str) -> float:
    boost = KEYWORD_SCORE_BOOST if keyword_overlap(chunk.text, question) else 0.0
    return min(1.0, chunk.score + boost)


def filter_retrieved_chunks(
    retrieved: list[RetrievedChunk],
    question: str,
    *,
    corpus_size: int,
    min_score: float = MIN_RELEVANCE_SCORE,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """
    Select chunks to pass to the LLM.

  Small corpora use relaxed thresholds (semantic scores are often depressed).
  Keyword overlap rescues entity-style questions (e.g. department names).
    """
    if not retrieved:
        return []

    ranked = sorted(
        retrieved,
        key=lambda c: effective_score(c, question),
        reverse=True,
    )
    best = effective_score(ranked[0], question)

    if corpus_size <= SMALL_CORPUS_CHUNK_LIMIT:
        kept = [
            c
            for c in ranked
            if effective_score(c, question) >= SMALL_CORPUS_MIN_SCORE
            or keyword_overlap(c.text, question)
        ]
        if not kept:
            kept = [ranked[0]]
        return kept[:top_k]

    kept = [
        c
        for c in ranked
        if effective_score(c, question) >= min_score
        or effective_score(c, question) >= best - RELATIVE_SCORE_MARGIN
        or keyword_overlap(c.text, question)
    ]
    return kept[:top_k]


def build_snippet(chunk_text: str, question: str, max_len: int = 320) -> str:
    """Prefer a preview window that includes query terms when possible."""
    if len(chunk_text) <= max_len:
        return chunk_text

    terms = extract_query_terms(question)
    lower = chunk_text.lower()
    for term in terms:
        pos = lower.find(term)
        if pos != -1:
            start = max(0, pos - max_len // 3)
            end = min(len(chunk_text), start + max_len)
            snippet = chunk_text[start:end].strip()
            if start > 0:
                snippet = "…" + snippet
            if end < len(chunk_text):
                snippet = snippet + "…"
            return snippet

    return chunk_text[:max_len] + "…"
