import re
from collections import Counter
from .llm import request

LOCAL = "Local term counts"
STOP = set("a an and are as by do does for from how i in is it of on or that the this to was what when where which who with".split())


def terms(text):
    return Counter(w for w in re.findall(r"\w+", text.casefold()) if w not in STOP)


def generate_embeddings(texts, encoder, query=False):
    if encoder == LOCAL:
        return [terms(t) for t in texts]
    prefix = ""
    if encoder.startswith("nomic-embed-text"):
        prefix = "search_query: " if query else "search_document: "
    vectors = []
    for start in range(0, len(texts), 16):
        batch = [prefix + t for t in texts[start:start+16]]
        result = request("/api/embed", {"model": encoder, "input": batch})
        vectors.extend(result["embeddings"])
    if len(vectors) != len(texts) or not all(vectors):
        raise ValueError("Incomplete embeddings. Check your Ollama embedding model.")
    return vectors
