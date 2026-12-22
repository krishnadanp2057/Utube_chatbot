"""Hybrid search -> RRF -> cross-encoder reranking -> MMR."""
from types import SimpleNamespace

from langsmith import traceable

from config import settings
from embeddings.embedding_model import embed_query, embed_texts
from retrieval.bm25_search import load_chunks, search_bm25
from retrieval.hybrid_search import reciprocal_rank_fusion
from retrieval.mmr import mmr_search
from retrieval.reranker import rerank_chunks
from vectorstore.pinecone_store import search_chunks


@traceable(run_type="retriever", name="retrieve")
def retrieve(video_id, question, queries, top_k=settings.MMR_TOP_K):
    result_lists = []
    for query in queries:
        result_lists.append(search_chunks(video_id, embed_query(query), settings.RETRIEVE_TOP_K))
        result_lists.append(search_bm25(video_id, query, settings.RETRIEVE_TOP_K))

    fused = reciprocal_rank_fusion(result_lists, settings.RRF_K, settings.RRF_TOP_K)
    reranked = rerank_chunks(question, fused, settings.RERANK_TOP_K)
    if not reranked:
        return []

    embeddings = embed_texts(c["metadata"]["text"] for c in reranked)
    candidates = [
        SimpleNamespace(values=e, chunk=c) for c, e in zip(reranked, embeddings)
    ]
    # MMR relevance is cosine similarity; reranking has already narrowed the set.
    selected = mmr_search(
        embed_query(question), candidates, top_k=top_k, lambda_mult=settings.MMR_LAMBDA
    )
    return [dict(item.chunk["metadata"], id=item.chunk["id"]) for item in selected]


def spread_chunks(video_id, count=8):
    """Evenly spaced chunks, used for whole-video summaries."""
    chunks = load_chunks(video_id)
    if len(chunks) > count:
        step = (len(chunks) - 1) / (count - 1)
        chunks = [chunks[round(i * step)] for i in range(count)]
    return [dict(chunk) for chunk in chunks]
