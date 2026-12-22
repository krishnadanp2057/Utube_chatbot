"""The agent: plan, search, judge the evidence, search again if needed, answer, verify."""
from langsmith import traceable

from config import settings
from generation import prompts
from generation.answer_verifier import verify_answer
from generation.llm import ask
from guardrails.guards import check_question, clean_citations
from memory.conversation import recent_history
from multimodal.image_question import describe_image
from retrieval.bm25_search import load_domain
from retrieval.compressor import grade_and_compress
from retrieval.context_builder import fit_to_budget, format_sources
from retrieval.query_planner import plan_query
from retrieval.retriever import retrieve, spread_chunks

FALLBACK_ANSWER = "The transcript does not contain a reliable answer to this question."


def _result(answer, sources=(), steps=(), status="", image_note=""):
    return {
        "answer": answer,
        "sources": list(sources),
        "steps": list(steps),
        "status": status,
        "image_note": image_note,
    }


@traceable(name="answer_question")
def answer_question(video_id, question, history=None, image=None, compress=True, verify=True):
    problem = check_question(question)
    if problem:
        return _result(problem, status="blocked")

    steps = []
    conversation = recent_history(history or [])

    image_note = ""
    if image:
        image_note = describe_image(image, question)
        steps.append("Read the attached image")

    plan = plan_query(question, conversation, image_note)
    steps.append(f"Route: {plan['route']}; searching for: {plan['search_query']}")

    if plan["route"] == "chat":
        return _result("Hello! Ask me anything about this video.", steps=steps)

    target = plan["search_query"]

    if plan["route"] == "summary":
        sources = spread_chunks(video_id)
        steps.append("Took evenly spaced parts of the whole video")
    else:
        sources = []
        queries = plan["queries"]
        for round_number in range(1, settings.MAX_SEARCH_ROUNDS + 1):
            candidates = retrieve(video_id, target, queries)
            if not candidates:
                break
            kept, sufficient, better = grade_and_compress(target, candidates, compress)
            # Newest results first (best first within them), then earlier ones.
            seen = {c["id"] for c in kept}
            sources = kept + [c for c in sources if c["id"] not in seen]
            steps.append(f"Search {round_number}: kept {len(kept)} of {len(candidates)} parts")
            if sufficient or not better or better in queries:
                break
            queries = [better]
            steps.append(f"Evidence was incomplete; trying: {better}")

    sources = fit_to_budget(sources, settings.CONTEXT_TOKEN_BUDGET)
    if not sources:
        return _result(FALLBACK_ANSWER, steps=steps, image_note=image_note)

    answer = ask(
        prompts.ANSWER.format(
            domain_rule=prompts.DOMAIN_RULES[load_domain(video_id)],
            history=conversation or "(none)",
            sources=format_sources(sources),
            question=target,
        ),
        max_tokens=1800,
    )
    if not answer or "NOT_FOUND" in answer:
        return _result(FALLBACK_ANSWER, steps=steps, image_note=image_note)

    status = "unchecked"
    if verify:
        answer, status = verify_answer(answer, sources)
        steps.append(f"Verification: {status}")
        if status == "rejected":
            return _result(FALLBACK_ANSWER, steps=steps, status=status, image_note=image_note)

    return _result(
        clean_citations(answer, len(sources)), sources, steps, status, image_note
    )
