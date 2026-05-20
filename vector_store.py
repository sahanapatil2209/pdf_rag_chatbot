"""Vector store abstraction using ChromaDB for local persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb
from chromadb.api.models.Collection import Collection

from config import STORAGE_DIR, ensure_project_dirs, require_openai_api_key
from logging_config import get_logger
from pdf_processor import DocumentChunk

logger = get_logger("vector_store")

EmbeddingProvider = Literal["openai", "bge"]
EMBED_BATCH_SIZE = 64


@dataclass
class RetrievedChunk:
    chunk_id: str
    text: str
    page_number: int
    source_file: str
    score: float
    snippet: str


class VectorStore:
    """Chroma-backed store with pluggable embedding providers."""

    def __init__(
        self,
        collection_name: str,
        persist_dir: str | Path | None = None,
        embedding_provider: EmbeddingProvider = "openai",
        openai_api_key: str | None = None,
    ) -> None:
        ensure_project_dirs()
        storage_path = str(persist_dir or STORAGE_DIR)
        self.embedding_provider = embedding_provider
        self._openai_api_key = openai_api_key
        self._client = chromadb.PersistentClient(path=storage_path)
        self._collection: Collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedding_model = None
        if embedding_provider == "bge":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "Install sentence-transformers for BGE embeddings: "
                    "pip install sentence-transformers"
                ) from exc
            self._embedding_model = SentenceTransformer("BAAI/bge-small-en-v1.5")

    def reset_collection(self, collection_name: str) -> None:
        """Drop and recreate collection for a new document."""
        try:
            self._client.delete_collection(collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            logger.warning("add_chunks called with empty chunk list")
            return 0

        logger.info(
            "Embedding and storing chunks: count=%d provider=%s",
            len(chunks),
            self.embedding_provider,
        )
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "page_number": c.page_number,
                "source_file": c.source_file,
                "char_start": c.char_start,
                "char_end": c.char_end,
            }
            for c in chunks
        ]
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            end = start + EMBED_BATCH_SIZE
            batch_embeddings = self._embed(documents[start:end])
            self._collection.add(
                ids=ids[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
                embeddings=batch_embeddings,
            )
            logger.debug(
                "Stored embedding batch: %d-%d of %d",
                start + 1,
                min(end, len(chunks)),
                len(chunks),
            )
        logger.info("Embeddings stored: total_chunks=%d", len(chunks))
        return len(chunks)

    def chunk_count(self) -> int:
        """Number of indexed chunks in the active collection."""
        return self._collection.count()

    def query(self, query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
        from retrieval_filter import build_snippet

        logger.debug("Vector query: top_k=%d query_chars=%d", top_k, len(query_text))
        query_embedding = self._embed([query_text])[0]
        n_results = min(top_k, max(self.chunk_count(), 1))
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        retrieved: list[RetrievedChunk] = []
        if not results["ids"] or not results["ids"][0]:
            return retrieved

        for idx, chunk_id in enumerate(results["ids"][0]):
            doc = results["documents"][0][idx] if results["documents"] else ""
            meta = results["metadatas"][0][idx] if results["metadatas"] else {}
            distance = results["distances"][0][idx] if results["distances"] else 1.0
            # Chroma cosine distance = 1 - cosine_similarity (normalized vectors)
            score = max(0.0, 1.0 - float(distance))
            snippet = build_snippet(doc or "", query_text)
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=doc or "",
                    page_number=int(meta.get("page_number", 0)),
                    source_file=str(meta.get("source_file", "")),
                    score=score,
                    snippet=snippet,
                )
            )
        return retrieved

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self.embedding_provider == "openai":
            return self._embed_openai(texts)
        return self._embed_bge(texts)

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        from openai import OpenAI

        api_key = self._openai_api_key or require_openai_api_key()
        client = OpenAI(api_key=api_key)
        logger.debug("OpenAI embed request: batch_size=%d", len(texts))
        try:
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception:
            logger.exception("OpenAI embedding failed: batch_size=%d", len(texts))
            raise

    def _embed_bge(self, texts: list[str]) -> list[list[float]]:
        if self._embedding_model is None:
            raise RuntimeError("BGE model not initialized.")
        logger.debug("BGE embed request: batch_size=%d", len(texts))
        try:
            vectors = self._embedding_model.encode(texts, normalize_embeddings=True)
            return vectors.tolist()
        except Exception:
            logger.exception("BGE embedding failed: batch_size=%d", len(texts))
            raise
