# YouTube AI Chatbot

Ask questions about a YouTube video (with English captions) and get answers
with clickable timestamp citations.

## Features
- Hybrid retrieval: Pinecone dense search + BM25, merged with Reciprocal Rank Fusion
- Cross-encoder reranking and MMR
- One-call query planner: routing (summary / lookup / greeting), rewriting, multi-query
- Video topic detection that changes the answering rules (health, finance, etc.)
- Agentic retrieval: grades the evidence and searches again if it is not enough
- Contextual compression (on/off) and a context token budget
- Claim-level answer verification
- Guardrails for question length, simple prompt-injection attempts and invalid citations
- Chat memory saved per video
- Screenshot questions with a vision model
- Optional LangSmith tracing; Ragas and retrieval benchmarks

## Flow
```
URL -> transcript -> chunks -> embeddings -> Pinecone + BM25
question -> guardrail -> (image reading) -> plan/route
         -> hybrid search -> RRF -> rerank -> MMR -> grade + compress
              ^------------- search again if weak -------------|
         -> token budget -> answer -> verify -> cited answer
```

## Setup (Python 3.11 or 3.12)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```
Fill in `.env` (copy `.env.example` if it is missing), then:
```bash
streamlit run app.py
```
The first run downloads two small models from Hugging Face.

| Key | Needed | From |
|---|---|---|
| GROQ_API_KEY | Yes | https://console.groq.com/keys |
| PINECONE_API_KEY | Yes | https://app.pinecone.io |
| LANGSMITH_API_KEY | No | https://smith.langchain.com |

An existing Pinecone index must have dimension 384 and the cosine metric.

## Tests and evaluation
```bash
pytest                                                     # no keys or network needed
python -m evaluation.benchmark_retrieval --video-id ID     # no LLM calls
python -m evaluation.ragas_eval --video-id ID --limit 2    # many LLM calls
python -m evaluation.ragas_eval --video-id ID --limit 2 --no-compression
```
Process the video in the app before evaluating it. Add your own questions to
`evaluation/evaluation_dataset.json`.

## Limitations
- English captions only.
- YouTube may block transcript requests from cloud servers.
- Free API plans have low rate limits; one question uses about 4 LLM calls.
- The injection check is a simple pattern filter, not a complete defence.
- With tracing on, questions, transcript text and images are sent to LangSmith.
# Utube_chatbot
