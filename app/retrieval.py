import json
import math
from .vector_store import get_chunks
from .embedding_generator import generate_embeddings, terms, LOCAL


def cosine(a, b):
    if isinstance(a, dict):
        dot = sum(v * b.get(w, 0) for w, v in a.items())
        a, b = a.values(), b.values()
    else:
        if len(a) != len(b):
            raise ValueError("Embedding dimensions changed. Re-index this file.")
        dot = sum(x*y for x, y in zip(a, b))
    norm = math.sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    return dot / norm if norm else 0.0


def hybrid_search(question, names, top_k=4):
    rows = get_chunks(names)
    q = set(terms(question))
    queries, hits = {}, []
    overview = bool(q & {"summary", "summarize", "summarise", "overview"})
    for row in rows:
        enc = row["encoder"]
        if enc not in queries:
            queries[enc] = generate_embeddings([question], enc, query=True)[0]
        vec = json.loads(row.pop("embedding"))
        sim = cosine(queries[enc], vec)
        words = vec if enc == LOCAL else terms(row["content"])
        overlap = len(q.intersection(words)) / max(1, len(q))
        if overview or overlap or (enc != LOCAL and sim >= 0.45):
            row["score"] = 0.7 * sim + 0.3 * overlap
            hits.append(row)
    return sorted(hits, key=lambda h: -h["score"])[:top_k]
