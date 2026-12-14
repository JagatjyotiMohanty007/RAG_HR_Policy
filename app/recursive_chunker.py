"""Boundary-aware splitting with a hard size limit and guaranteed progress."""


def recursive_split_text(text, chunk_size=900, chunk_overlap=140):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Overlap must be smaller than the chunk size.")
    start, chunks = 0, []
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            lower = start + max(chunk_size // 2, chunk_overlap + 1)
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, lower, end)
                if pos >= 0:
                    end = pos + len(sep)
                    break
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end == len(text):
            break
        start = end - chunk_overlap
    return chunks
