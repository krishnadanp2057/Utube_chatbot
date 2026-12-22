
def create_chunks(segments, max_words=120, overlap=20):

    if max_words <= 0:
        raise ValueError("max_words must be greater than 0")

    if overlap < 0 or overlap >= max_words:
        raise ValueError("overlap must be between 0 and max_words - 1")

    words_with_timestamps = []

    for segment in segments:

        words = segment["text"].split()

        if not words:
            continue

        start = segment["start"]
        end = start + segment["duration"]

        for word in words:
            words_with_timestamps.append({
                "word": word,
                "start": start,
                "end": end
            })

    chunks = []
    step = max_words - overlap

    for i in range(0, len(words_with_timestamps), step):

        chunk_words = words_with_timestamps[i:i + max_words]

        if not chunk_words:
            continue

        chunks.append({
            "text": " ".join(item["word"] for item in chunk_words),
            "start": chunk_words[0]["start"],
            "end": chunk_words[-1]["end"]
        })

    return chunks
