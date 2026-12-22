"""Chat history saved per video, so it survives an app restart."""
import json
import os

from config import settings

# Set PERSIST_MEMORY=false on a public deployment.
PERSIST = os.getenv("PERSIST_MEMORY", "true").strip().lower() == "true"


def _path(video_id):
    return os.path.join(settings.MEMORY_DIR, f"{video_id}.json")


def load_history(video_id):
    if not PERSIST:
        return []
    try:
        with open(_path(video_id), encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return []


def save_history(video_id, history):
    if not PERSIST:
        return
    os.makedirs(settings.MEMORY_DIR, exist_ok=True)
    with open(_path(video_id), "w", encoding="utf-8") as file:
        json.dump(history[-40:], file, ensure_ascii=False, indent=2)


def clear_history(video_id):
    if os.path.exists(_path(video_id)):
        os.remove(_path(video_id))


def recent_history(history):
    return "\n".join(
        f"{m['role']}: {m['content'][:400]}"
        for m in history[-settings.HISTORY_MESSAGES:]
    )