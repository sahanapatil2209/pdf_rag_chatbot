"""PDF text extraction and intelligent chunking with metadata preservation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from typing import Iterator

from pypdf import PdfReader

from logging_config import get_logger

logger = get_logger("chunking")

# Chunk size ~512 tokens is a common sweet spot for retrieval:
# large enough for coherent passages, small enough for precise matching.
# Overlap reduces boundary cuts through sentences/definitions.
CHUNK_SIZE_CHARS = 1800  # ~450-500 tokens for English prose
CHUNK_OVERLAP_CHARS = 300  # ~15-17% overlap preserves continuity across splits


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk with traceable metadata for citations."""

    chunk_id: str
    text: str
    page_number: int
    source_file: str
    char_start: int
    char_end: int


def extract_pages(pdf_bytes: bytes, source_file: str = "uploaded.pdf") -> list[tuple[int, str]]:
    """Extract text per page with page numbers (1-indexed)."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages: list[tuple[int, str]] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        text = _normalize_text(raw)
        if text.strip():
            pages.append((idx, text))

    if not pages:
        logger.warning("No extractable text: source_file=%s", source_file)
        raise ValueError("No extractable text found in PDF. It may be scanned/image-only.")

    logger.info(
        "Pages extracted: source_file=%s pages_with_text=%d",
        source_file,
        len(pages),
    )
    return pages


def _normalize_text(text: str) -> str:
    """Collapse excessive whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_pages(
    pages: list[tuple[int, str]],
    source_file: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """
    Chunk document text with overlap, preserving page numbers.

    Strategy: accumulate text across pages, split on sentence boundaries when
    possible, and attach the dominant page number for each chunk.
    """
    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    full_stream = _page_stream(pages)
    chunks: list[DocumentChunk] = []
    buffer = ""
    buffer_page = pages[0][0] if pages else 1
    global_offset = 0
    chunk_index = 0

    for page_num, page_text in full_stream:
        buffer += f"\n\n{page_text}" if buffer else page_text
        buffer_page = page_num

        while len(buffer) >= chunk_size:
            split_at = _find_split_index(buffer, chunk_size)
            piece = buffer[:split_at].strip()
            if piece:
                chunk_id = f"chunk_{chunk_index}_p{buffer_page}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        page_number=buffer_page,
                        source_file=source_file,
                        char_start=global_offset,
                        char_end=global_offset + len(piece),
                    )
                )
                chunk_index += 1
                global_offset += split_at

            buffer = buffer[split_at - overlap :].lstrip() if overlap else buffer[split_at:].lstrip()

    if buffer.strip():
        chunk_id = f"chunk_{chunk_index}_p{buffer_page}"
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=buffer.strip(),
                page_number=buffer_page,
                source_file=source_file,
                char_start=global_offset,
                char_end=global_offset + len(buffer.strip()),
            )
        )

    logger.info(
        "Chunking complete: source_file=%s chunks=%d chunk_size=%d overlap=%d",
        source_file,
        len(chunks),
        chunk_size,
        overlap,
    )
    return chunks


def _page_stream(pages: list[tuple[int, str]]) -> Iterator[tuple[int, str]]:
    for page_num, text in pages:
        yield page_num, text


def _find_split_index(text: str, target: int) -> int:
    """Prefer splitting at sentence boundaries near the target length."""
    window = text[:target]
    for sep in (". ", ".\n", "? ", "! ", "\n\n"):
        pos = window.rfind(sep)
        if pos > target * 0.5:
            return pos + len(sep)
    space = window.rfind(" ")
    if space > target * 0.4:
        return space + 1
    return target


def process_pdf(
    pdf_bytes: bytes,
    source_file: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """End-to-end: extract pages and produce chunks."""
    logger.info("Processing PDF: source_file=%s", source_file)
    pages = extract_pages(pdf_bytes, source_file=source_file)
    return chunk_pages(
        pages,
        source_file=source_file,
        chunk_size=chunk_size,
        overlap=overlap,
    )
