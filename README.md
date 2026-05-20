# PDF RAG Chat

A production-style **Retrieval-Augmented Generation (RAG)** chat app built with Streamlit. Upload a PDF, ask questions in natural language, and receive answers grounded in retrieved passages—with page-level citations when evidence is found.

---

## Project overview

| Layer | Module | Role |
|-------|--------|------|
| UI | `app.py` | Streamlit interface, session state, chat, PDF upload |
| Config | `config.py` | `.env` loading, paths (`storage/`, `logs/`), API key validation |
| RAG | `rag_pipeline.py` | Retrieve → filter → generate → cite |
| Vectors | `vector_store.py` | ChromaDB persistence, OpenAI embeddings |
| Text | `pdf_processor.py` | Page-aware extraction and chunking |
| Retrieval | `retrieval_filter.py` | Adaptive relevance + keyword rescue |
| Prompts | `prompts.py` | Grounded-answer system/user templates |
| Logging | `logging_config.py` | Rotating logs at `logs/app.log` |

```
User → Streamlit UI → RAG pipeline → ChromaDB (./storage/)
                              ↓
                         OpenAI (embed + chat)
```

---

## Setup

**Prerequisites:** Python 3.10+, OpenAI API key

```bash
cd pdf-rag-chat
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Environment variables

Secrets are loaded from `.env` via `python-dotenv` (never from the UI).

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=sk-your-actual-key
```

`.env` is gitignored. Do not commit real keys.

### Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501**. Use `streamlit run app.py --server.address 0.0.0.0` to test from another device on the same network.

If `OPENAI_API_KEY` is missing, the app shows an error and blocks uploads/chat.

---

## Usage

1. Set `OPENAI_API_KEY` in `.env` and start the app.
2. Upload a text-based PDF (sidebar).
3. Ask questions in the chat input.
4. Expand **Sources** on grounded answers (page, snippet, similarity).
5. Use **New chat** to clear the thread while keeping the same document.

Uploading a **different PDF** clears the conversation and shows: *"New document uploaded. Conversation reset for document consistency."*

---

## Models

| Purpose | Model |
|---------|--------|
| **Embeddings** | OpenAI `text-embedding-3-small` |
| **Chat / answers** | OpenAI `gpt-4.1-mini` (temperature 0.1) |

---

## Chunking strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk size | ~1800 characters | Coherent passages; fits retrieval + context window |
| Overlap | 300 characters (~17%) | Reduces boundary loss across splits |
| Split order | Sentence → paragraph → word | Keeps chunks readable |
| Metadata | `chunk_id`, `page_number`, char offsets | Citations and debugging |

Implemented in `pdf_processor.py` (`pypdf` extraction, 1-based page numbers).

---

## Retrieval strategy

1. Embed the user question; fetch **top-k = 5** chunks (cosine / HNSW in Chroma).
2. **Adaptive filter** (`retrieval_filter.py`): absolute score, relative-to-best margin, keyword overlap boost, relaxed rules for small corpora (≤8 chunks).
3. If nothing passes → user-facing empty-retrieval message + rewording tips (no LLM call).
4. Otherwise → grounded generation with retrieved context only.

---

## Vector database

**ChromaDB** with local persistence:

| Setting | Value |
|---------|--------|
| **Path** | `./storage/` (project root) |
| **Space** | Cosine similarity |
| **Collections** | One per uploaded PDF (content-hash id) |

`storage/` is created automatically. Index files are gitignored except `storage/.gitkeep`.

---

## Conversation history & session state

Managed in **`st.session_state`** (per browser tab):

| Key | Purpose |
|-----|---------|
| `messages` | Full UI thread (user, assistant, system notices) |
| `pipeline` | Active `RAGPipeline` + vector store |
| `document_name`, `chunk_count`, `collection_id` | Current indexed PDF |

**LLM context:** Last **6** user/assistant turns (from `messages`) are sent for reference resolution only—facts must still come from retrieved chunks. System notices are **not** sent to the model.

**New PDF** → chat cleared + system info banner. **New chat** → clear messages, same document.

---

## Citation handling

- Context blocks include `[cite:chunk_N_pP]` tags.
- The model is instructed to cite inline; tags map to page + snippet in the UI.
- **Sources** expander shows page, similarity score, chunk id, and preview—**only** when a grounded answer is produced (hidden on empty retrieval or “not found” responses).

---

## Runtime logging

| Path | Content |
|------|---------|
| `logs/app.log` | Upload, chunking, embeddings, retrieval, citations, errors (rotating) |

`logs/` is gitignored.

---

## Project artifacts (testing & development)

Supporting materials for development, manual testing, and evaluation are kept in dedicated folders at the project root:

| Folder | Contents |
|--------|----------|
| **`input_pdfs/`** | PDF files used for testing and development (sample documents uploaded during build-out). |
| **`evaluation_and_results/`** | Results of tested questions, UI screenshots from test runs, and evaluation tables (accuracy / retrieval notes). |
| **`prompt_logs/`** | AI-assisted development history: prompts, iteration notes, and debugging screenshots. See `prompt_logs/PROMPT_LOGS.md` and `prompt_logs/screenshots/`. |

These folders document how the app was built and validated; they are separate from runtime vector storage (`storage/`) and application logs (`logs/`).

---

## Known limitations

- Text-based PDFs only (no OCR for scanned pages).
- One active document per session; new upload replaces the index.
- English-oriented chunking and prompts.
- OpenAI API usage per index + query.
- No multi-user auth; session state is not shared across tabs/users.
- `streamlit run` required (not `python app.py`).

---

## Future improvements

- Hybrid search (BM25 + vectors) and cross-encoder reranking.
- Multi-document collections and session export.
- OCR for scanned PDFs; configurable models via env vars.
- Auth, rate limits, and object-store backed `storage/` for deployment.
- Evaluation harness with golden Q&A sets.

---

## Project layout

```
pdf-rag-chat/
├── app.py                 # Streamlit UI
├── config.py              # Env, paths, API keys
├── rag_pipeline.py        # RAG orchestration
├── retrieval_filter.py    # Relevance filtering
├── vector_store.py        # ChromaDB + embeddings
├── pdf_processor.py       # Extract + chunk
├── prompts.py             # LLM templates
├── ui_helpers.py          # UI copy helpers
├── logging_config.py      # File logging
├── requirements.txt
├── .env.example
├── storage/               # ChromaDB persistence (./storage/)
├── input_pdfs/            # Test/development PDFs
├── evaluation_and_results/  # Test Q&A results, screenshots, eval tables
├── prompt_logs/           # Dev prompts, iterations, screenshots
│   ├── PROMPT_LOGS.md
│   └── screenshots/
├── logs/                  # Runtime logs (gitignored)
└── tests/
    └── test_retrieval_filter.py
```

---

## License

See repository license file if provided.
