"""Compares dense, BM25, hybrid and hybrid+rerank. Uses no LLM calls.

A retrieved part counts as relevant if it covers most words of an expected
passage in evaluation_dataset.json.

Usage: python -m evaluation.benchmark_retrieval --video-id BgeNDG5jD60
(process the video in the app first)
"""
import argparse
import json

from config import settings
from embeddings.embedding_model import embed_query
from retrieval.bm25_search import search_bm25, tokenize
from retrieval.hybrid_search import reciprocal_rank_fusion
from retrieval.reranker import rerank_chunks
from vectorstore.pinecone_store import search_chunks


def covers(chunk_text, passage, threshold=0.6):
    expected = set(tokenize(passage))
    return bool(expected) and len(expected & set(tokenize(chunk_text))) / len(expected) >= threshold


def score(results, passages, k):
    """Return (hit@k, reciprocal rank, share of passages found)."""
    texts = [r["metadata"]["text"] for r in results[:k]]
    ranks = [i for i, t in enumerate(texts, 1) if any(covers(t, p) for p in passages)]
    recall = sum(any(covers(t, p) for t in texts) for p in passages) / len(passages)
    return float(bool(ranks)), 1 / ranks[0] if ranks else 0.0, recall


def methods(video_id, question, k):
    dense = search_chunks(video_id, embed_query(question), settings.RETRIEVE_TOP_K)
    sparse = search_bm25(video_id, question, settings.RETRIEVE_TOP_K)
    hybrid = reciprocal_rank_fusion([dense, sparse], settings.RRF_K, settings.RRF_TOP_K)
    return {
        "dense": dense,
        "bm25": sparse,
        "hybrid": hybrid,
        "hybrid+rerank": rerank_chunks(question, hybrid, k),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    with open("evaluation/evaluation_dataset.json", encoding="utf-8") as file:
        items = [i for i in json.load(file) if i["video_id"] == args.video_id]
    if not items:
        raise SystemExit("No questions for this video in evaluation_dataset.json")

    totals = {}
    for item in items:
        for name, results in methods(args.video_id, item["question"], args.k).items():
            row = totals.setdefault(name, [0.0, 0.0, 0.0])
            for i, value in enumerate(score(results, item["relevant_context"], args.k)):
                row[i] += value

    print(f"\n{len(items)} questions, k={args.k}\n")
    print(f"{'method':<15}{'hit@k':>8}{'MRR':>8}{'recall':>8}")
    for name, row in totals.items():
        print(f"{name:<15}" + "".join(f"{v / len(items):>8.3f}" for v in row))


if __name__ == "__main__":
    main()
