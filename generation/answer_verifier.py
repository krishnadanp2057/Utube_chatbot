"""Checks every claim in an answer against the transcript (one LLM call)."""
from langsmith import traceable

from config import settings
from generation import prompts
from generation.llm import ask_json
from retrieval.context_builder import format_sources


@traceable(name="verify_answer")
def verify_answer(answer, sources):
    """Return (answer, status). status: verified, rejected or unchecked."""
    result = ask_json(
        prompts.VERIFY.format(answer=answer, sources=format_sources(sources)),
        model=settings.ANSWER_MODEL,
        max_tokens=2000,
    )
    claims = (result or {}).get("claims")
    if not isinstance(claims, list) or not claims:
        return answer, "unchecked"

    accepted = [
        f"{c['claim'].strip()} [{c['source']}]"
        for c in claims
        if isinstance(c, dict)
        and c.get("supported") is True
        and isinstance(c.get("claim"), str)
        and type(c.get("source")) is int
        and 1 <= c["source"] <= len(sources)
    ]
    if not accepted:
        return "", "rejected"

    # Keep the original wording and layout when nothing was rejected.
    if len(accepted) == len(claims):
        return answer, "verified"
    return "\n".join(f"- {line}" for line in accepted), "verified"
