def reciprocal_rank_fusion(result_lists, k=60, top_k=20):
    """Merge ranked lists. A document scores 1/(k + rank) in each list."""
    scores, documents = {}, {}

    for results in result_lists:
        for rank, match in enumerate(results, start=1):
            doc_id = match["id"]
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
            documents[doc_id] = match["metadata"]

    ranked = sorted(scores, key=scores.get, reverse=True)
    return [
        {"id": doc_id, "metadata": documents[doc_id], "score": scores[doc_id]}
        for doc_id in ranked[:top_k]
    ]
