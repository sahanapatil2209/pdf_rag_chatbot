# AI development prompt logs

This file records prompts, iteration notes, and debugging history from building **PDF RAG Chat** with AI-assisted development tools (e.g. Cursor).

## How to use

- Add dated entries below for significant prompts, design decisions, and fixes.
- Store UI screenshots, error traces, and retrieval-debug captures in [`screenshots/`](screenshots/).
- Link screenshots inline when they clarify a change: `![description](screenshots/your-file.png)`.

---

## Log entries

### Template (copy for new entries)

```markdown
#### 2026-05-19 — Short title

**Prompt / goal:**
- …Act as a senior AI engineer helping build a production quality RAG application.

Help me build a Streamlit app where users can upload any PDF and chat with it conversationally using Retrieval Augmented Generation (RAG).

Core requirements:

PDF upload support
Accurate PDF text extraction
Intelligent chunking strategy
Embeddings generation
Vector database storage
Semantic retrieval
Conversational memory
Grounded answers only
Citations with page numbers/snippets
Persistent chat history in UI
Modular and maintainable codebase
Local execution using:
streamlit run app.py

Preferred stack:

Streamlit
ChromaDB or FAISS
OpenAI embeddings or BGE embeddings
GPT-4.1 mini

Important implementation details:

Preserve metadata like page number and chunk ID during chunking
Use a strong chunking strategy with overlap
Explain why the chunk size and retrieval strategy were chosen
Ensure citations correctly map to retrieved chunks
Handle follow up questions using conversation history
Prevent hallucinations by restricting answers to retrieved context
Return "I could not find this in the document" if context is insufficient

Project structure should include:

app.py
rag_pipeline.py
pdf_processor.py
vector_store.py
prompts.py
requirements.txt
README.md

README should explain:

architecture
chunking strategy
embedding model
retrieval strategy
vector DB choice
conversation memory handling
setup steps
limitations

Code expectations:

Production style architecture
Clean modular code
Reusable components
Proper error handling
Readable structure
Type hints where useful

Please start with:

High level architecture
End to end RAG flow
Recommended folder structure
Step by step implementation plan
Then begin implementation

**Outcome:**
- The project was initially built according to the functional requirements, but the correct Streamlit execution command was not specified. The app was first run using python app.py, which resulted in a Streamlit warning/error. A screenshot of the issue was then provided, and the execution flow was corrected to use the proper command:


Issue: The OpenAI API key input field was initially exposed in the Streamlit UI. A follow-up prompt was then used to refactor the application to load the API key securely from environment variables using a .env file, removing credential handling from the frontend UI.

**Prompt / goal:**
Remove the OpenAI API key field from the Streamlit UI.
Refactor the app to use environment variables instead of user entered credentials.
Requirements:
Load API keys securely from a .env file using python-dotenv
Use OPENAI_API_KEY internally
Add validation for missing API keys
Show a clean error message if the key is not found
Remove all credential related UI components
Update requirements.txt
Create .env.example
The goal is to make the application feel production ready and avoid exposing secrets in the frontend UI.

Issue:
Several grammatical inconsistencies and application issues were identified during testing that were difficult to debug directly through the UI. A follow-up prompt was then used to implement structured logging across the application to improve debugging, traceability, and error visibility.

**Prompt / goal:**
Improve the Streamlit UI and add production-style logging.
Requirements:
- Fix grammar:“1 chunks indexed” → “1 chunk indexed”
- Improve empty retrieval message:“No relevant context was retrieved from the uploaded PDF.”
- Add suggestions for rewording questions
- Add expandable “Sources” section below answers with:
  - page number
  - chunk preview
  - similarity score if available
- Add loading spinners for:
  - PDF processing
  - retrieval
- Improve chat spacing and response styling
- Add proper logging using Python logging module:
  - PDF upload
  - chunking
  - embeddings
  - retrieval
  - citations
  - errors
- Save logs to:
  logs/app.log
- Add timestamps and log levels
- Improve exception handling and prevent app crashes
Keep the UI minimal, clean, and production-like.

**Final prompt**

Create a dedicated folder for AI development prompt logs and debugging history.

Requirements:
- Create:
prompt_logs/
- Inside it create:
- PROMPT_LOGS.md
- screenshots/
- The structure should look like:
prompt_logs/
├── PROMPT_LOGS.md
└── screenshots/
Update README.md with a short section explaining:
- prompt logs were maintained during development
- screenshots of AI-assisted development/debugging can be stored in the screenshots folder
- PROMPT_LOGS.md can contain prompts, iteration notes, and debugging history

Prepare the project for final submission.

Requirements:

1. GitHub Readiness
- Ensure all project files are properly structured

- Ensure vector DB persists locally using:
./storage/

2. README.md
Create a professional README (1–2 pages max) including:
- Project overview
- Setup instructions
- Conversation history maintained in the app
- Environment variable setup
- How to run the app
- Models used:
- embedding model
- LLM
- Chunking strategy
- Retrieval strategy
- Vector DB choice
- How conversation history/session state is maintained
- Citation handling
- Known limitations
- Future improvements

3. Project Quality
- Verify imports and dependencies
- Ensure app boots cleanly using:
streamlit run app.py
- Improve production readiness where needed
- Add concise comments/docstrings where useful

<!-- Add development history below -->
