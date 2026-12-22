"""Ragas evaluation: faithfulness, relevancy, context precision and recall.

Ragas makes many LLM calls, so use --limit on the Groq free plan.
Answers are cached, so a stopped run continues where it left off.

Usage: python -m evaluation.ragas_eval --video-id BgeNDG5jD60 --limit 2
"""
import argparse
import json
import os
import re

from agent.pipeline import answer_question
from config import settings

REPORT_DIR = "evaluation/reports"


def build_judge():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    llm = ChatOpenAI(
        model=settings.FAST_MODEL,
        base_url="https://api.groq.com/openai/v1",
        api_key=settings.GROQ_API_KEY,
        temperature=0,
        max_retries=6,
    )
    embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return LangchainLLMWrapper(llm), LangchainEmbeddingsWrapper(embeddings)


def build_metrics():
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    # strictness=1 because Groq returns one completion per request.
    return [
        Faithfulness(),
        ResponseRelevancy(strictness=1),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]


def collect_answers(items, path, compress):
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            cache = json.load(file)

    for item in items:
        question = item["question"]
        if question in cache:
            continue
        print("Answering:", question)
        result = answer_question(item["video_id"], question, compress=compress)
        cache[question] = {
            "user_input": question,
            "response": re.sub(r"\s*\[\d+\]", "", result["answer"]),
            "retrieved_contexts": [s["text"] for s in result["sources"]] or ["(nothing retrieved)"],
            "reference": item["reference_answer"],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(cache, file, indent=2, ensure_ascii=False)

    return [cache[i["question"]] for i in items]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-compression", action="store_true")
    args = parser.parse_args()

    from ragas import EvaluationDataset, evaluate
    from ragas.run_config import RunConfig

    with open("evaluation/evaluation_dataset.json", encoding="utf-8") as file:
        items = [i for i in json.load(file) if i["video_id"] == args.video_id]
    items = items[:args.limit]
    if not items:
        raise SystemExit("No questions for this video in evaluation_dataset.json")

    os.makedirs(REPORT_DIR, exist_ok=True)
    name = f"{args.video_id}_{'no_compression' if args.no_compression else 'compression'}"
    rows = collect_answers(items, f"{REPORT_DIR}/answers_{name}.json", not args.no_compression)

    llm, embeddings = build_judge()
    result = evaluate(
        EvaluationDataset.from_list(rows),
        metrics=build_metrics(),
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=1, max_retries=10, max_wait=90, timeout=600),
    )
    result.to_pandas().to_csv(f"{REPORT_DIR}/ragas_{name}.csv", index=False)
    print(result)
    print("An empty (nan) score means that metric failed, often due to rate limits.")


if __name__ == "__main__":
    main()
