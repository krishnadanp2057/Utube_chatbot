from functools import lru_cache

from pinecone import Pinecone, ServerlessSpec

from config import settings

BATCH_SIZE = 100


@lru_cache(maxsize=1)
def get_index():
    if not settings.PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing from .env")

    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    if not pc.has_index(settings.PINECONE_INDEX_NAME):
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=settings.DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION
            ),
        )
    return pc.Index(settings.PINECONE_INDEX_NAME)


def store_embeddings(video_id, chunks, embeddings):
    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings must be equal")

    vectors = [
        {
            "id": f"{video_id}-{i}",
            "values": embedding.tolist(),
            "metadata": {
                "video_id": video_id,
                "text": chunk["text"],
                "start": float(chunk["start"]),
                "end": float(chunk["end"]),
            },
        }
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
    ]

    for i in range(0, len(vectors), BATCH_SIZE):
        get_index().upsert(vectors=vectors[i:i + BATCH_SIZE], namespace=video_id)


def search_chunks(video_id, query_embedding, top_k=20):
    """Return plain dictionaries, the same shape that BM25 returns."""
    result = get_index().query(
        vector=query_embedding.tolist(),
        top_k=top_k,
        namespace=video_id,
        include_metadata=True,
    )
    return [
        {"id": match.id, "score": match.score, "metadata": dict(match.metadata)}
        for match in result.matches
    ]
