from functools import lru_cache

from config import settings


@lru_cache(maxsize=1)
def model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.RERANKER_MODEL)


def rerank_chunks(query, chunks, top_k=10):
    if not chunks:
        return []

    scores = model().predict([(query, c["metadata"]["text"]) for c in chunks])
    ranked = [dict(c, rerank_score=float(s)) for c, s in zip(chunks, scores)]
    ranked.sort(key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_k]
