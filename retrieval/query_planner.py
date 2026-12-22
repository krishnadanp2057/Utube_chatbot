"""One LLM call for routing, query rewriting and multi-query generation."""
from langsmith import traceable

from config import settings
from generation import prompts
from generation.llm import ask_json

ROUTES = ("summary", "lookup", "chat")
DOMAINS = tuple(prompts.DOMAIN_RULES)


def classify_video(chunks):
    """Domain of the video, used to pick the answering rule."""
    sample = " ".join(c["text"] for c in chunks[:3])[:2000]
    result = ask_json(prompts.CLASSIFY_VIDEO.format(sample=sample), max_tokens=1000)
    domain = (result or {}).get("domain")
    return domain if domain in DOMAINS else "general"


@traceable(name="plan_query")
def plan_query(question, history="", image_note=""):
    result = ask_json(
        prompts.PLAN.format(
            question=question, history=history or "(none)", image_note=image_note
        ),
        model=settings.FAST_MODEL,
    ) or {}

    route = result.get("route") if result.get("route") in ROUTES else "lookup"
    search_query = result.get("search_query")
    if not isinstance(search_query, str) or not search_query.strip():
        search_query = question

    extra = result.get("queries")
    extra = [q for q in extra if isinstance(q, str) and q.strip()] if isinstance(extra, list) else []
    queries = list(dict.fromkeys([search_query] + extra[:2]))
    return {"route": route, "search_query": search_query, "queries": queries}
