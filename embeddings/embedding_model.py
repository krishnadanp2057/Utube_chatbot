from functools import lru_cache

from config import settings


@lru_cache(maxsize=1)
def model():
    # Imported here so the app and tests start quickly.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def embed_texts(texts):
    return model().encode(list(texts), normalize_embeddings=True)


def embed_query(question):
    return model().encode(question, normalize_embeddings=True)
