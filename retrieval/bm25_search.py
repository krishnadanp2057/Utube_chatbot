import json
import os
import re

from rank_bm25 import BM25Okapi

from config import settings


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def _path(video_id, suffix=""):
    return os.path.join(settings.BM25_DIR, f"{video_id}{suffix}.json")


def save_bm25_index(video_id, chunks, domain="general"):
    os.makedirs(settings.BM25_DIR, exist_ok=True)
    with open(_path(video_id), "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False)
    with open(_path(video_id, ".info"), "w", encoding="utf-8") as file:
        json.dump({"domain": domain}, file)


def load_chunks(video_id):
    if not os.path.exists(_path(video_id)):
        raise FileNotFoundError("Please process this video first.")
    with open(_path(video_id), encoding="utf-8") as file:
        return json.load(file)


def load_domain(video_id):
    try:
        with open(_path(video_id, ".info"), encoding="utf-8") as file:
            return json.load(file)["domain"]
    except (OSError, KeyError, json.JSONDecodeError):
        return "general"


def search_bm25(video_id, query, top_k=20):
    chunks = load_chunks(video_id)
    if not chunks:
        return []

    documents = [tokenize(chunk["text"]) for chunk in chunks]
    scores = BM25Okapi(documents).get_scores(tokenize(query))
    query_words = set(tokenize(query))
    ranked = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)

    # Filter on shared words: BM25 scores can be zero or negative
    # for very short videos even when a chunk matches.
    return [
        {"id": f"{video_id}-{i}", "score": float(scores[i]), "metadata": chunks[i]}
        for i in ranked
        if query_words & set(documents[i])
    ][:top_k]
