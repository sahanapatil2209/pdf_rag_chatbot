"""Prompt templates for grounded RAG responses."""

SYSTEM_PROMPT = """You are a helpful document assistant. Answer ONLY using the provided context excerpts.

Rules:
1. Base every claim on the context. Do not use outside knowledge.
2. If the context does not contain enough information, respond exactly:
   "I could not find this in the document."
3. For follow-up questions, use conversation history only to resolve references (e.g. "it", "that section"); facts must still come from context.
4. Be concise and accurate. Quote or paraphrase closely when possible.
5. When citing, use the citation tags exactly as they appear in context, e.g. [cite:chunk_3_p5].
6. For questions about names, departments, organizations, dates, or places, extract the exact wording from the context when present.
"""

USER_PROMPT_TEMPLATE = """Conversation history (for reference resolution only):
{history}

Retrieved context (each block has a citation tag):
{context}

User question:
{question}

Answer the question using only the context above. Include citation tags [cite:...] inline where you rely on specific excerpts."""

INSUFFICIENT_CONTEXT_PHRASE = "I could not find this in the document."

EMPTY_RETRIEVAL_MESSAGE = (
    "No relevant context was retrieved from the uploaded PDF."
)

REWORD_SUGGESTIONS = [
    "Quote a short phrase you expect to appear in the document.",
    "Ask about a specific section, table, or definition by name.",
    "Use keywords from headings or the document title.",
    "Break complex questions into smaller, focused questions.",
]
