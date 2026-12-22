import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com")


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
            match = re.match(r"^/(?:embed|shorts|live)/([^/?]+)", parsed.path)
            video_id = match.group(1) if match else ""

    # The ID is used in file names, so accept only the real format.
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL")
    return video_id


def get_transcript(url):
    video_id = extract_video_id(url)
    transcript = YouTubeTranscriptApi().fetch(
        video_id, languages=["en", "en-US", "en-GB", "en-IN"]
    )
    segments = [
        {"text": item.text, "start": item.start, "duration": item.duration}
        for item in transcript
    ]
    return video_id, segments
