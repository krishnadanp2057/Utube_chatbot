"""Input and output checks."""
import re

from config import settings

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget)\b.{0,40}\b(previous|prior|above|your)\b.{0,20}\b(instructions?|rules?|prompts?)\b",
    r"\b(reveal|show|print|repeat)\b.{0,30}\b(system prompt|api[ _-]?key|your instructions)\b",
]


def check_question(question):
    """Return an error message, or None if the question is acceptable."""
    text = (question or "").strip()
    if not text:
        return "Please enter a question."
    if len(text) > settings.MAX_QUESTION_CHARS:
        return f"Please keep the question under {settings.MAX_QUESTION_CHARS} characters."
    if any(re.search(p, text, re.IGNORECASE) for p in INJECTION_PATTERNS):
        return "I can only answer questions about the video's content."
    return None


def clean_citations(answer, source_count):
    """Remove citation numbers that do not match any source."""
    def keep(match):
        return match.group(0) if 1 <= int(match.group(1)) <= source_count else ""

    return re.sub(r"\[(\d+)\]", keep, answer).strip()
