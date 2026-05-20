"""Tests for adaptive retrieval filtering."""

from __future__ import annotations

from vector_store import RetrievedChunk

from retrieval_filter import (
    build_snippet,
    extract_query_terms,
    filter_retrieved_chunks,
    keyword_overlap,
)


def _chunk(text: str, score: float = 0.21) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk_0_p1",
        text=text,
        page_number=1,
        source_file="test.pdf",
        score=score,
        snippet=text[:200],
    )


def test_extract_query_terms_skips_stopwords() -> None:
    terms = extract_query_terms("Which department is mentioned in the document?")
    assert "department" in terms
    assert "document" not in terms
    assert "which" not in terms


def test_keyword_overlap_finds_department() -> None:
    text = (
        "PDF Test File\n\n"
        "Yukon Department of Education\n"
        "Box 2703 Whitehorse"
    )
    assert keyword_overlap(text, "Which department is mentioned in the document?")


def test_small_corpus_keeps_single_low_score_chunk() -> None:
    chunk = _chunk(
        "PDF Test File. Yukon Department of Education. Box 2703.",
        score=0.21,
    )
    question = "Which department is mentioned in the document?"
    filtered = filter_retrieved_chunks(
        [chunk],
        question,
        corpus_size=1,
        top_k=5,
    )
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "chunk_0_p1"


def test_build_snippet_centers_on_keyword() -> None:
    text = "Intro " * 50 + "Yukon Department of Education" + " footer " * 50
    snippet = build_snippet(text, "Which department is mentioned?")
    assert "department" in snippet.lower() or "yukon" in snippet.lower()
