"""Document extraction + chunking for Document Brain.

Lightweight loaders (pypdf / docx2txt / plain text) instead of the
heavy LangChain stack. Text is split into labelled chunks so answers
can cite [Chunk n]; a simple keyword scorer picks the most relevant
chunks for a question (honest retrieval, no fake vector store).
"""

import io
import re

CHUNK_CHARS = 1800
CHUNK_OVERLAP = 200


def _extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    raw = uploaded_file.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        import docx2txt

        return docx2txt.process(io.BytesIO(raw)) or ""
    return raw.decode("utf-8", errors="ignore")


def chunk_text(text, source="Document"):
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, start, index = [], 0, 1
    while start < len(text):
        piece = text[start : start + CHUNK_CHARS].strip()
        if piece:
            chunks.append((f"Chunk {index} · {source}", piece))
            index += 1
        start += CHUNK_CHARS - CHUNK_OVERLAP
    return chunks


def process_documents(uploaded_files):
    all_chunks = []
    for uploaded in uploaded_files:
        try:
            text = _extract_text(uploaded)
        except Exception as exc:
            text = f"[Could not read {uploaded.name}: {type(exc).__name__}]"
        all_chunks.extend(chunk_text(text, source=uploaded.name))
    return all_chunks


def relevant_chunks(chunks, question, top_k=6):
    words = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower())}
    if not words or len(chunks) <= top_k:
        return chunks[:top_k]
    scored = []
    for i, (label, text) in enumerate(chunks):
        lowered = text.lower()
        scored.append((sum(lowered.count(w) for w in words), i))
    best = sorted(scored, reverse=True)[:top_k]
    return [chunks[i] for _, i in sorted(best, key=lambda x: x[1])]


def answer_query(chunks, question, provider="Gemini"):
    from modules.tools import document_qa

    return document_qa(relevant_chunks(chunks, question), question, provider)
