"""The only place that talks to Groq. Calls are traced by LangSmith if enabled."""
import json
import re
from functools import lru_cache

from groq import Groq
from langsmith import traceable

from config import settings


@lru_cache(maxsize=1)
def client():
    if not settings.GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")
    # The SDK waits and retries on rate-limit (429) responses.
    return Groq(api_key=settings.GROQ_API_KEY, max_retries=4, timeout=90)


@traceable(run_type="llm", name="groq_chat")
def chat(messages, model, max_tokens=1500, temperature=0, json_mode=False):
    options = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if "gpt-oss" in model:
        options["reasoning_effort"] = "low"
    elif "qwen" in model:
        options["reasoning_effort"] = "none"
    if json_mode:
        options["response_format"] = {"type": "json_object"}

    response = client().chat.completions.create(**options)
    content = response.choices[0].message.content or ""
    # Remove any reasoning a model leaves inside <think> tags.
    return re.sub(r"<think>.*?(</think>|$)", "", content, flags=re.DOTALL).strip()


def ask(prompt, model=None, max_tokens=1500):
    return chat(
        [{"role": "user", "content": prompt}],
        model or settings.ANSWER_MODEL,
        max_tokens,
    )


def parse_json(text):
    """Return the JSON object in a model reply, or None if there is none."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def ask_json(prompt, model=None, max_tokens=1200):
    """Like ask(), for JSON replies. Returns None if the call or parsing fails."""
    try:
        text = chat(
            [{"role": "user", "content": prompt}],
            model or settings.FAST_MODEL,
            max_tokens,
            json_mode=True,
        )
    except Exception as error:
        print("LLM JSON call failed:", error)
        return None
    return parse_json(text)
