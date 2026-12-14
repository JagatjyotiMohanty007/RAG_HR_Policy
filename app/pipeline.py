from io import BytesIO
from pathlib import Path
from .recursive_chunker import recursive_split_text
from .embedding_generator import generate_embeddings, LOCAL
from .vector_store import replace_document
from .retrieval import hybrid_search
from .llm import generate_answer


def extract(name, data):
    ext = Path(name).suffix.lower()
    if ext in {".txt", ".md", ".markdown"}:
        yield None, data.decode("utf-8-sig")
    elif ext == ".pdf":
        from pypdf import PdfReader
        pdf = PdfReader(BytesIO(data))
        if pdf.is_encrypted and not pdf.decrypt(""):
            raise ValueError("Upload an unlocked PDF.")
        for page, obj in enumerate(pdf.pages, 1):
            yield page, obj.extract_text() or ""
    elif ext == ".docx":
        from docx import Document
        from docx.table import Table
        lines = []
        for item in Document(BytesIO(data)).iter_inner_content():
            if isinstance(item, Table):
                lines.extend(" | ".join(c.text for c in row.cells) for row in item.rows)
            else:
                lines.append(item.text)
        yield None, "\n".join(lines)
    else:
        raise ValueError("Use PDF, DOCX, TXT or Markdown.")


def ingest(name, data, encoder=LOCAL):
    if len(data) > 20 * 1024**2:
        raise ValueError("File exceeds 20 MB.")
    chunks, skipped = [], 0
    for page, text in extract(name, data):
        if not text.strip():
            skipped += 1
        chunks.extend((page, part) for part in recursive_split_text(text))
    if not chunks:
        raise ValueError("No readable text. Run OCR on scanned pages before uploading.")
    vectors = generate_embeddings([text for _, text in chunks], encoder)
    replace_document(name, chunks, encoder, vectors)
    return len(chunks), skipped


def ask(question, names, provider, model, key="", top_k=4):
    hits = hybrid_search(question, names, top_k)
    return generate_answer(question, hits, provider, model, key), hits
