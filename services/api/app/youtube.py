"""YouTube URL helpers."""

from __future__ import annotations

import functools
import math
import re
from urllib.parse import parse_qs, urlparse

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com"}
PATH_PREFIXES = ("/shorts/", "/live/", "/embed/")
VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@functools.lru_cache(maxsize=256)
def video_id(url: str) -> str:
    """Extract the video ID from a watch, youtu.be, shorts, live or embed URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    candidate = ""
    if parsed.scheme in {"http", "https"}:
        if host == "youtu.be":
            candidate = parsed.path.strip("/").split("/")[0]
        elif host in YOUTUBE_HOSTS:
            if parsed.path == "/watch":
                candidate = parse_qs(parsed.query).get("v", [""])[0]
            else:
                for prefix in PATH_PREFIXES:
                    if parsed.path.startswith(prefix):
                        candidate = parsed.path[len(prefix):].split("/")[0]
    if not VIDEO_ID.match(candidate):
        raise ValueError("must be a YouTube video URL (youtube.com/watch?v=... or youtu.be/...)")
    return candidate


def youtube_link(url: str, offset_seconds: float) -> str:
    """Canonical watch URL starting at ``offset_seconds`` (rounded down to whole seconds)."""
    seconds = max(0, math.floor(offset_seconds))
    return f"https://www.youtube.com/watch?v={video_id(url)}&t={seconds}s"
