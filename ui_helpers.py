"""Shared UI formatting helpers."""

from __future__ import annotations

from prompts import REWORD_SUGGESTIONS

APP_TITLE = "Ask Your Document"
APP_CAPTION = (
    "Upload a PDF and ask questions in plain language. "
    "When the document contains a match, answers cite the supporting passages and page numbers."
)
CHAT_INPUT_PLACEHOLDER = "Ask a question about the uploaded document…"
NEW_DOCUMENT_RESET_MESSAGE = (
    "New document uploaded. Conversation reset for document consistency."
)


def format_indexed_chunks(count: int) -> str:
    """Return grammatically correct chunk index label, e.g. '1 chunk indexed'."""
    noun = "chunk" if count == 1 else "chunks"
    return f"{count} {noun} indexed"


def format_index_success(count: int, filename: str) -> str:
    """Sidebar success message after PDF indexing."""
    noun = "chunk" if count == 1 else "chunks"
    return f"Indexed {count} {noun} from **{filename}**"


def render_reword_suggestions() -> str:
    """Markdown bullet list of question rewording tips."""
    lines = ["**Try rephrasing your question:**"]
    lines.extend(f"- {tip}" for tip in REWORD_SUGGESTIONS)
    return "\n".join(lines)
