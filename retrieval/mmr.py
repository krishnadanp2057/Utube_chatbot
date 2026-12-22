
import numpy as np


def mmr_search(
    query_embedding,
    matches,
    top_k=4,
    lambda_mult=0.7
):
    if not matches:
        return []

    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1")

    if top_k <= 0:
        return []

    query_vector = np.asarray(query_embedding, dtype=np.float32)

    candidate_vectors = np.asarray(
        [match.values for match in matches],
        dtype=np.float32
    )

    relevance_scores = candidate_vectors @ query_vector

    similarity_matrix = candidate_vectors @ candidate_vectors.T

    selected_indices = []
    remaining_indices = list(range(len(matches)))

    while remaining_indices and len(selected_indices) < top_k:

        best_index = None
        best_score = float("-inf")

        for index in remaining_indices:

            relevance = relevance_scores[index]

            if selected_indices:
                redundancy = max(
                    similarity_matrix[index][selected]
                    for selected in selected_indices
                )
            else:
                redundancy = 0

            mmr_score = (
                lambda_mult * relevance
                - (1 - lambda_mult) * redundancy
            )

            if mmr_score > best_score:
                best_score = mmr_score
                best_index = index

        selected_indices.append(best_index)
        remaining_indices.remove(best_index)

    return [matches[index] for index in selected_indices]
