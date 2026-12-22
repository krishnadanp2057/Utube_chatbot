"""Transcript -> chunks -> embeddings -> BM25 file and Pinecone."""
from langsmith import traceable

from config import settings
from embeddings.embedding_model import embed_texts
from ingestion.chunking import create_chunks
from ingestion.transcript import get_transcript
from retrieval.bm25_search import save_bm25_index
from retrieval.query_planner import classify_video
from vectorstore.pinecone_store import store_embeddings


@traceable(name="process_video")
def process_video(url):
    video_id, segments = get_transcript(url)
    chunks = create_chunks(segments, settings.CHUNK_WORDS, settings.CHUNK_OVERLAP)
    if not chunks:
        raise ValueError("This video has an empty transcript.")

    store_embeddings(video_id, chunks, embed_texts(c["text"] for c in chunks))
    domain = classify_video(chunks)
    # Saved last: its presence means processing finished.
    save_bm25_index(video_id, chunks, domain)
    return video_id, len(chunks), domain
