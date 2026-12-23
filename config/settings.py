"""All settings in one place. Secrets come from the .env file."""
import os

from dotenv import load_dotenv

load_dotenv()


def env(name, default=""):
    return (os.getenv(name) or default).strip()


GROQ_API_KEY = env("GROQ_API_KEY")
PINECONE_API_KEY = env("PINECONE_API_KEY")
PINECONE_INDEX_NAME = env("PINECONE_INDEX_NAME", "youtube-chatbot")
PINECONE_CLOUD = env("PINECONE_CLOUD", "aws")
PINECONE_REGION = env("PINECONE_REGION", "us-east-1")
SUPADATA_API_KEY = env("SUPADATA_API_KEY")
# Two text models, so that each one's free-plan limit is used.
ANSWER_MODEL = env("ANSWER_MODEL", "openai/gpt-oss-120b")
FAST_MODEL = env("FAST_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = env("VISION_MODEL", "qwen/qwen3.8-27b")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DIMENSION = 384

CHUNK_WORDS = 120
CHUNK_OVERLAP = 20

RETRIEVE_TOP_K = 20
RRF_K = 60
RRF_TOP_K = 30
RERANK_TOP_K = 12
MMR_TOP_K = 6
MMR_LAMBDA = 0.75
CONTEXT_TOKEN_BUDGET = 1800
MAX_SEARCH_ROUNDS = 2
HISTORY_MESSAGES = 6
MAX_QUESTION_CHARS = 500

BM25_DIR = "data/bm25"
MEMORY_DIR = "data/memory"


def missing_keys():
    return [
        name for name, value in (
            ("GROQ_API_KEY", GROQ_API_KEY),
            ("PINECONE_API_KEY", PINECONE_API_KEY),
            ("SUPADATA_API_KEY", SUPADATA_API_KEY),
        ) if not value
    ]
