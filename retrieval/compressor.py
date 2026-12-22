"""Grades the retrieved chunks and keeps only the useful sentences."""
import re

from langsmith import traceable

from generation import prompts
from generation.llm import ask_json


def split_sentences(text):
    """Split on punctuation; long unpunctuated captions are cut every 25 words."""
    sentences = []
    for part in re.split(r"(?<=[.!?])\s+", text.strip()):
        words = part.split()
        for i in range(0, len(words), 25):
            sentences.append(" ".join(words[i:i + 25]))
    return sentences


@traceable(name="grade_and_compress")
def grade_and_compress(question, chunks, compress=True):
    """Return (chunks to use, is the evidence sufficient, better search query)."""
    sentences = [split_sentences(c["text"]) for c in chunks]
    listing = "\n".join(
        f"SOURCE {i}\n" + "\n".join(f"  ({j}) {s}" for j, s in enumerate(parts))
        for i, parts in enumerate(sentences, start=1)
    )
    result = ask_json(
        prompts.GRADE.format(question=question, sources=listing), max_tokens=1500
    )

    # If grading fails, keep everything rather than losing evidence.
    if not result or not isinstance(result.get("keep"), list):
        return chunks, True, ""

    kept = {}
    for item in result["keep"]:
        if not isinstance(item, dict):
            continue
        number, picked = item.get("source"), item.get("sentences")
        if type(number) is not int or not 1 <= number <= len(chunks):
            continue
        chunk = chunks[number - 1]
        if compress and isinstance(picked, list):
            valid = sorted({
                j for j in picked
                if type(j) is int and 0 <= j < len(sentences[number - 1])
            })
            if valid:
                chunk = dict(chunk, text=" ".join(sentences[number - 1][j] for j in valid))
        kept[number] = chunk

    sufficient = result.get("sufficient") is not False and bool(kept)
    better = result.get("better_query")
    return (
        [kept[n] for n in sorted(kept)],
        sufficient,
        better.strip() if isinstance(better, str) else "",
    )
