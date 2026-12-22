"""End-to-end run with the LLM, Pinecone and local models replaced by fakes."""
import numpy as np
import pytest

from agent import pipeline
from config import settings
from retrieval import bm25_search, retriever

VIDEO = "abcdefghijk"
CHUNKS = [
    {"text": "Sleep improves focus. It also helps memory.", "start": 0, "end": 5},
    {"text": "Record a video every day to improve speaking.", "start": 60, "end": 65},
]


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "BM25_DIR", str(tmp_path))
    bm25_search.save_bm25_index(VIDEO, CHUNKS, "health")
    monkeypatch.setattr(retriever, "search_chunks", lambda *a: [])
    monkeypatch.setattr(retriever, "embed_query", lambda q: np.ones(3))
    monkeypatch.setattr(retriever, "embed_texts", lambda t: [np.ones(3) for _ in t])
    monkeypatch.setattr(retriever, "rerank_chunks",
                        lambda q, c, k: [dict(x, rerank_score=1.0) for x in c][:k])


def fake_llm(monkeypatch, replies):
    """Queue JSON replies for the planner, grader and verifier."""
    queue = list(replies)

    def fake_json(prompt, model=None, max_tokens=0):
        return queue.pop(0)

    import generation.answer_verifier as verifier
    import retrieval.compressor as compressor
    import retrieval.query_planner as planner
    for module in (verifier, compressor, planner):
        monkeypatch.setattr(module, "ask_json", fake_json)
    monkeypatch.setattr(pipeline, "ask", lambda *a, **k: "Sleep improves focus [1]. [9]")


PLAN = {"route": "lookup", "search_query": "sleep focus", "queries": []}
GOOD = {"keep": [{"source": 1, "sentences": [0]}], "sufficient": True}
VERIFIED = {"claims": [{"claim": "Sleep improves focus.", "source": 1, "supported": True}]}


def test_full_run(monkeypatch):
    fake_llm(monkeypatch, [PLAN, GOOD, VERIFIED])
    result = pipeline.answer_question(VIDEO, "Does sleep help focus?")
    assert result["status"] == "verified"
    assert result["answer"] == "Sleep improves focus [1]."
    assert result["sources"][0]["text"] == "Sleep improves focus."


def test_agent_searches_again(monkeypatch):
    weak = {"keep": [], "sufficient": False, "better_query": "record video speaking"}
    fake_llm(monkeypatch, [PLAN, weak, GOOD, VERIFIED])
    result = pipeline.answer_question(VIDEO, "How can I speak better?")
    assert any("trying" in step for step in result["steps"])
    assert result["sources"]


def test_unsupported_answer_is_refused(monkeypatch):
    rejected = {"claims": [{"claim": "x", "source": 1, "supported": False}]}
    fake_llm(monkeypatch, [PLAN, GOOD, rejected])
    result = pipeline.answer_question(VIDEO, "Does sleep help focus?")
    assert result["answer"] == pipeline.FALLBACK_ANSWER


def test_survives_failed_llm_json(monkeypatch):
    fake_llm(monkeypatch, [None, None, None])
    result = pipeline.answer_question(VIDEO, "sleep focus")
    assert result["status"] == "unchecked" and result["sources"]


def test_summary_and_chat_routes(monkeypatch):
    fake_llm(monkeypatch, [{"route": "summary"}, VERIFIED])
    assert len(pipeline.answer_question(VIDEO, "What is this video about?")["sources"]) == 2
    fake_llm(monkeypatch, [{"route": "chat"}])
    assert not pipeline.answer_question(VIDEO, "hello")["sources"]
