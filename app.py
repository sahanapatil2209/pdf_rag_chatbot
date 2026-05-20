"""Streamlit UI for conversational PDF RAG."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

from config import (
    MISSING_OPENAI_API_KEY_MESSAGE,
    STORAGE_DIR,
    ensure_project_dirs,
    get_openai_api_key,
    load_env,
)
from logging_config import get_logger, setup_logging
from rag_pipeline import ChatTurn, RAGPipeline, RAGResponse
from ui_helpers import (
    APP_CAPTION,
    APP_TITLE,
    CHAT_INPUT_PLACEHOLDER,
    NEW_DOCUMENT_RESET_MESSAGE,
    format_index_success,
    format_indexed_chunks,
    render_reword_suggestions,
)
from vector_store import VectorStore

load_env()
ensure_project_dirs()
setup_logging()
logger = get_logger("app")

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📄",
    layout="wide",
)

DEFAULT_EMBEDDING_PROVIDER = "openai"

_UI_CSS = """
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="stChatMessage"] {
        padding-bottom: 0.85rem;
        margin-bottom: 0.25rem;
    }
    [data-testid="stChatMessageContent"] p {
        line-height: 1.65;
        margin-bottom: 0.5rem;
    }
</style>
"""


def _init_session_state() -> None:
    defaults = {
        "messages": [],
        "document_name": None,
        "chunk_count": 0,
        "collection_id": None,
        "pipeline": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _collection_name(filename: str, file_bytes: bytes) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    safe = "".join(c if c.isalnum() else "_" for c in Path(filename).stem)[:40]
    return f"pdf_{safe}_{digest}"


def _inject_styles() -> None:
    st.markdown(_UI_CSS, unsafe_allow_html=True)


def _render_api_key_error() -> None:
    st.error(MISSING_OPENAI_API_KEY_MESSAGE)
    st.code("OPENAI_API_KEY=sk-your-key-here", language="bash")


def _build_pipeline(collection_id: str) -> RAGPipeline:
    store = VectorStore(
        collection_name=collection_id,
        persist_dir=STORAGE_DIR,
        embedding_provider=DEFAULT_EMBEDDING_PROVIDER,  # type: ignore[arg-type]
    )
    return RAGPipeline(vector_store=store)


def _citation_payload(response: RAGResponse) -> list[dict[str, Any]]:
    if response.insufficient_context:
        return []
    return [
        {
            "chunk_id": c.chunk_id,
            "page_number": c.page_number,
            "snippet": c.snippet,
            "score": c.score,
        }
        for c in response.citations
    ]


def _render_sources(citations: list[dict[str, Any]], *, expanded: bool = False) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", expanded=expanded):
        for cite in citations:
            score_text = f" · Similarity {cite['score']:.2f}"
            st.markdown(
                f"**Page {cite['page_number']}**{score_text} · `{cite['chunk_id']}`"
            )
            st.markdown(f"> {cite['snippet']}")


def _render_assistant_content(response: RAGResponse) -> None:
    st.markdown(response.answer)
    if response.suggestions:
        st.markdown(render_reword_suggestions())


def _reset_conversation(*, reason: str | None = None) -> None:
    """Clear chat history; optionally show a system notice in the thread."""
    if reason:
        st.session_state.messages = [{"role": "system", "content": reason}]
    else:
        st.session_state.messages = []
    logger.info("Conversation reset: reason=%s", reason or "new_chat")


def _chat_history_turns() -> list[ChatTurn]:
    """User/assistant turns only — never pass system notices to the LLM."""
    return [
        ChatTurn(role=m["role"], content=m["content"])
        for m in st.session_state.messages
        if m["role"] in ("user", "assistant")
    ]


def _render_chat_history() -> None:
    for msg in st.session_state.messages:
        if msg["role"] == "system":
            st.info(msg["content"])
            continue
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(msg["content"])
                if msg.get("suggestions"):
                    st.markdown(msg["suggestions"])
                _render_sources(msg.get("citations") or [])
            else:
                st.markdown(msg["content"])


def _handle_chat(prompt: str) -> None:
    pipeline: RAGPipeline = st.session_state.pipeline
    history = _chat_history_turns()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving relevant passages..."):
                retrieved, filtered = pipeline.retrieve(prompt)

            if filtered:
                with st.spinner("Generating answer..."):
                    response = pipeline.complete(prompt, history, retrieved, filtered)
            else:
                response = pipeline.complete(prompt, history, retrieved, filtered)

            _render_assistant_content(response)
            citations = _citation_payload(response)
            _render_sources(citations)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "citations": citations,
                    "suggestions": render_reword_suggestions() if response.suggestions else None,
                }
            )
        except Exception as exc:
            logger.exception("Chat request failed: question_chars=%d", len(prompt))
            st.error(
                "Something went wrong while answering your question. "
                "Please try again or rephrase your question."
            )
            st.caption(str(exc))
            st.session_state.messages.pop()


def _index_pdf(
    uploaded_name: str,
    file_bytes: bytes,
    new_collection: str,
    *,
    is_new_document: bool,
) -> None:
    logger.info("PDF upload received: file=%s bytes=%d", uploaded_name, len(file_bytes))
    with st.spinner("Processing PDF and building index..."):
        try:
            had_chat = any(m["role"] in ("user", "assistant") for m in st.session_state.messages)
            previous_document = st.session_state.document_name

            pipeline = _build_pipeline(new_collection)
            count = pipeline.ingest_pdf(file_bytes, uploaded_name, new_collection)
            st.session_state.pipeline = pipeline
            st.session_state.collection_id = new_collection
            st.session_state.document_name = uploaded_name
            st.session_state.chunk_count = count

            if is_new_document and (had_chat or previous_document):
                _reset_conversation(reason=NEW_DOCUMENT_RESET_MESSAGE)
                logger.info(
                    "New document replaced prior session: old=%s new=%s",
                    previous_document,
                    uploaded_name,
                )
            elif not is_new_document and had_chat:
                _reset_conversation()
                logger.info("Document re-indexed; chat cleared: file=%s", uploaded_name)
            else:
                st.session_state.messages = []

            st.sidebar.success(format_index_success(count, uploaded_name))
            logger.info("PDF indexed successfully: file=%s chunks=%d", uploaded_name, count)
        except ValueError as exc:
            logger.warning("PDF validation failed: file=%s error=%s", uploaded_name, exc)
            st.sidebar.error(str(exc))
        except Exception as exc:
            logger.exception("PDF indexing failed: file=%s", uploaded_name)
            st.sidebar.error("Failed to process PDF. Check logs/app.log for details.")
            st.sidebar.caption(str(exc))


def main() -> None:
    """Render the Streamlit app: upload, index, chat, and grounded answers."""
    try:
        _init_session_state()
        _inject_styles()

        st.title(f"📄 {APP_TITLE}")
        st.caption(APP_CAPTION)

        if not get_openai_api_key():
            _render_api_key_error()
            st.stop()

        if st.sidebar.button(
            "New chat",
            disabled=not st.session_state.document_name,
            help="Clear the conversation and keep the current document.",
            use_container_width=True,
        ):
            _reset_conversation()
            st.rerun()

        uploaded = st.sidebar.file_uploader("Upload PDF", type=["pdf"])

        if uploaded is not None:
            file_bytes = uploaded.getvalue()
            new_collection = _collection_name(uploaded.name, file_bytes)
            is_new_document = st.session_state.collection_id != new_collection
            if is_new_document:
                _index_pdf(
                    uploaded.name,
                    file_bytes,
                    new_collection,
                    is_new_document=is_new_document,
                )

        if st.session_state.document_name:
            st.info(
                f"Active document: **{st.session_state.document_name}** "
                f"({format_indexed_chunks(st.session_state.chunk_count)})"
            )

        _render_chat_history()

        if prompt := st.chat_input(CHAT_INPUT_PLACEHOLDER):
            if not st.session_state.pipeline:
                st.warning("Please upload a PDF first.")
                st.stop()
            _handle_chat(prompt)

    except Exception:
        logger.exception("Unhandled error in main UI loop")
        st.error("An unexpected error occurred. See logs/app.log for details.")


if __name__ == "__main__":
    main()
