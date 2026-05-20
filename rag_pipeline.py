"""RAG orchestration: retrieval, grounding, citations, and conversation memory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from openai import OpenAI

from config import require_openai_api_key
from logging_config import get_logger
from prompts import (
    EMPTY_RETRIEVAL_MESSAGE,
    INSUFFICIENT_CONTEXT_PHRASE,
    REWORD_SUGGESTIONS,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
)
from retrieval_filter import (
    MIN_RELEVANCE_SCORE,
    effective_score,
    filter_retrieved_chunks,
    keyword_overlap,
)
from vector_store import RetrievedChunk, VectorStore

logger = get_logger("rag")

TOP_K = 5
CHAT_MODEL = "gpt-4.1-mini"


@dataclass
class Citation:
    chunk_id: str
    page_number: int
    snippet: str
    score: float


@dataclass
class ChatTurn:
    role: str
    content: str


@dataclass
class RAGResponse:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    insufficient_context: bool = False
    suggestions: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        openai_api_key: str | None = None,
        top_k: int = TOP_K,
        min_score: float = MIN_RELEVANCE_SCORE,
    ) -> None:
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_score = min_score
        api_key = openai_api_key or require_openai_api_key()
        self.client = OpenAI(api_key=api_key)

    def ingest_pdf(self, pdf_bytes: bytes, filename: str, collection_name: str) -> int:
        from pdf_processor import process_pdf

        logger.info(
            "PDF ingest started: file=%s collection=%s size_bytes=%d",
            filename,
            collection_name,
            len(pdf_bytes),
        )
        try:
            self.vector_store.reset_collection(collection_name)
            chunks = process_pdf(pdf_bytes, source_file=filename)
            count = self.vector_store.add_chunks(chunks)
            logger.info("PDF ingest complete: file=%s chunks=%d", filename, count)
            return count
        except Exception:
            logger.exception("PDF ingest failed: file=%s", filename)
            raise

    def retrieve(self, question: str) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Run semantic search and apply adaptive relevance filtering."""
        logger.info("Retrieval started: query_chars=%d", len(question))
        try:
            retrieved = self.vector_store.query(question, top_k=self.top_k)
            corpus_size = self.vector_store.chunk_count()
            filtered = filter_retrieved_chunks(
                retrieved,
                question,
                corpus_size=corpus_size,
                min_score=self.min_score,
                top_k=self.top_k,
            )
            logger.info(
                "Retrieval complete: corpus_size=%d candidates=%d selected=%d "
                "min_score=%.2f",
                corpus_size,
                len(retrieved),
                len(filtered),
                self.min_score,
            )
            for chunk in retrieved:
                eff = effective_score(chunk, question)
                overlap = keyword_overlap(chunk.text, question)
                logger.debug(
                    "Retrieved chunk_id=%s page=%d score=%.3f effective=%.3f "
                    "keyword_overlap=%s",
                    chunk.chunk_id,
                    chunk.page_number,
                    chunk.score,
                    eff,
                    overlap,
                )
            return retrieved, filtered
        except Exception:
            logger.exception("Retrieval failed")
            raise

    def ask(self, question: str, history: list[ChatTurn]) -> RAGResponse:
        retrieved, filtered = self.retrieve(question)
        return self.complete(question, history, retrieved, filtered)

    def complete(
        self,
        question: str,
        history: list[ChatTurn],
        retrieved: list[RetrievedChunk],
        filtered: list[RetrievedChunk],
    ) -> RAGResponse:
        """Generate an answer from pre-retrieved chunks (used for split UI spinners)."""
        if not filtered:
            return self._empty_retrieval_response(retrieved)

        context = self._format_context(filtered)
        history_text = self._format_history(history)

        try:
            answer = self._generate(question, context, history_text)
        except Exception:
            logger.exception("Answer generation failed")
            raise

        citations = self._build_citations(filtered, answer)
        insufficient = INSUFFICIENT_CONTEXT_PHRASE.lower() in answer.lower()

        if insufficient:
            logger.info("Model reported insufficient context in answer")
            citations = []
        else:
            logger.info("Answer generated: citations=%d", len(citations))

        return RAGResponse(
            answer=answer,
            citations=citations,
            retrieved_chunks=filtered,
            insufficient_context=insufficient,
            suggestions=list(REWORD_SUGGESTIONS) if insufficient else [],
        )

    def _empty_retrieval_response(self, retrieved: list[RetrievedChunk]) -> RAGResponse:
        logger.info(
            "No chunks selected for context; returning empty-retrieval message"
        )
        return RAGResponse(
            answer=EMPTY_RETRIEVAL_MESSAGE,
            citations=[],
            retrieved_chunks=retrieved,
            insufficient_context=True,
            suggestions=list(REWORD_SUGGESTIONS),
        )

    def _chunks_to_citations(self, chunks: list[RetrievedChunk]) -> list[Citation]:
        return [
            Citation(
                chunk_id=c.chunk_id,
                page_number=c.page_number,
                snippet=c.snippet,
                score=c.score,
            )
            for c in sorted(chunks, key=lambda c: c.score, reverse=True)
        ]

    def _format_context(self, chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for chunk in chunks:
            tag = f"[cite:{chunk.chunk_id}]"
            blocks.append(
                f"{tag} (page {chunk.page_number}, relevance {chunk.score:.2f})\n{chunk.text}"
            )
        return "\n\n---\n\n".join(blocks)

    def _format_history(self, history: list[ChatTurn]) -> str:
        if not history:
            return "(none)"
        lines = []
        for turn in history[-6:]:
            lines.append(f"{turn.role.capitalize()}: {turn.content}")
        return "\n".join(lines)

    def _generate(self, question: str, context: str, history_text: str) -> str:
        user_content = USER_PROMPT_TEMPLATE.format(
            history=history_text,
            context=context,
            question=question,
        )
        response = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            temperature=0.1,
        )
        return (response.choices[0].message.content or "").strip()

    def _build_citations(self, chunks: list[RetrievedChunk], answer: str) -> list[Citation]:
        """Map citation tags in the answer to retrieved chunks; include all used chunks."""
        cited_ids = set(re.findall(r"\[cite:(chunk_\d+_p\d+)\]", answer))
        if not cited_ids:
            cited_ids = {c.chunk_id for c in chunks}

        by_id = {c.chunk_id: c for c in chunks}
        citations: list[Citation] = []
        for chunk_id in cited_ids:
            chunk = by_id.get(chunk_id)
            if chunk:
                citations.append(
                    Citation(
                        chunk_id=chunk.chunk_id,
                        page_number=chunk.page_number,
                        snippet=chunk.snippet,
                        score=chunk.score,
                    )
                )
                logger.debug(
                    "Citation mapped: chunk_id=%s page=%d score=%.3f",
                    chunk.chunk_id,
                    chunk.page_number,
                    chunk.score,
                )
        return sorted(citations, key=lambda c: (-c.score, c.page_number))
