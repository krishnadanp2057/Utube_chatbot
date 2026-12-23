# import re
# from urllib.parse import parse_qs, urlparse

# from youtube_transcript_api import YouTubeTranscriptApi

# YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com")


# def extract_video_id(url):
#     url = (url or "").strip()
#     if "://" not in url:
#         url = "https://" + url
#     parsed = urlparse(url)
#     video_id = ""

#     if parsed.hostname in ("youtu.be", "www.youtu.be"):
#         video_id = parsed.path.strip("/")
#     elif parsed.hostname in YOUTUBE_HOSTS:
#         if parsed.path == "/watch":
#             video_id = parse_qs(parsed.query).get("v", [""])[0]
#         else:
#             match = re.match(r"^/(?:embed|shorts|live)/([^/?]+)", parsed.path)
#             video_id = match.group(1) if match else ""

#     # The ID is used in file names, so accept only the real format.
#     if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
#         raise ValueError("Invalid YouTube URL")
#     return video_id


# def get_transcript(url):
#     video_id = extract_video_id(url)
#     transcript = YouTubeTranscriptApi().fetch(
#         video_id, languages=["en", "en-US", "en-GB", "en-IN"]
#     )
#     segments = [
#         {"text": item.text, "start": item.start, "duration": item.duration}
#         for item in transcript
#     ]
#     return video_id, segments


import re
import time
from urllib.parse import parse_qs, urlparse

import requests

from config import settings

YOUTUBE_HOSTS = (
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
)

SUPADATA_BASE_URL = "https://api.supadata.ai/v1"


def extract_video_id(url):
    url = (url or "").strip()

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)
    video_id = ""

    if parsed.hostname in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.strip("/")

    elif parsed.hostname in YOUTUBE_HOSTS:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        else:
            match = re.match(
                r"^/(?:embed|shorts|live)/([^/?]+)",
                parsed.path
            )
            video_id = match.group(1) if match else ""

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL")

    return video_id


def get_transcript(url):
    video_id = extract_video_id(url)

    api_key = settings.SUPADATA_API_KEY

    if not api_key:
        raise ValueError("SUPADATA_API_KEY is missing.")

    headers = {
        "x-api-key": api_key,
        "Accept": "application/json",
    }

    params = {
        "url": url,
        "lang": "en",
        "text": "false",
        "mode": "native",
    }

    response = requests.get(
        f"{SUPADATA_BASE_URL}/transcript",
        headers=headers,
        params=params,
        timeout=60,
    )

    if response.status_code == 206:
        raise ValueError(
            "No existing English captions are available for this video."
        )

    response.raise_for_status()
    data = response.json()

    # Handle asynchronous transcript processing.
    if "jobId" in data:
        job_id = data["jobId"]

        for _ in range(120):
            time.sleep(1)

            job_response = requests.get(
                f"{SUPADATA_BASE_URL}/transcript/{job_id}",
                headers=headers,
                timeout=30,
            )

            job_response.raise_for_status()
            data = job_response.json()

            if data.get("status") == "completed":
                break

            if data.get("status") == "failed":
                raise ValueError(
                    f"Transcript processing failed: {data.get('error')}"
                )
        else:
            raise TimeoutError(
                "Transcript processing timed out. Please try again."
            )

    content = data.get("content", [])

    if not isinstance(content, list) or not content:
        raise ValueError("No transcript segments were returned.")

    segments = []

    for item in content:
        text = item.get("text", "").strip()

        if not text:
            continue

        segments.append({
            "text": text,
            "start": item["offset"] / 1000,
            "duration": item["duration"] / 1000,
        })

    if not segments:
        raise ValueError("The video transcript is empty.")

    return video_id, segments
