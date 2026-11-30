"""yt-dlp wrapper: list a profile/channel, fetch metadata, download media."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _ydl(opts: dict[str, Any]):
    import yt_dlp

    base = {"quiet": True, "no_warnings": True, "noprogress": True, "retries": 3, "socket_timeout": 30}
    base.update(opts)
    return yt_dlp.YoutubeDL(base)


def platform_of(url: str) -> str:
    u = url.lower()
    if "tiktok.com" in u:
        return "tiktok"
    if "instagram.com" in u:
        return "instagram"
    if "youtube.com" in u or "youtu.be" in u:
        return "youtube"
    if "twitch.tv" in u:
        return "twitch"
    if "kick.com" in u:
        return "kick"
    return "other"


def _published(entry: dict[str, Any]) -> str | None:
    ts = entry.get("timestamp") or entry.get("release_timestamp")
    if ts:
        return datetime.fromtimestamp(int(ts), tz=timezone.utc).isoformat(timespec="seconds")
    d = entry.get("upload_date")
    if d and len(d) == 8:
        return datetime(int(d[:4]), int(d[4:6]), int(d[6:]), tzinfo=timezone.utc).isoformat(timespec="seconds")
    return None


def normalize_entry(e: dict[str, Any], fallback_platform: str) -> dict[str, Any] | None:
    vid = e.get("id")
    url = e.get("webpage_url") or e.get("url")
    if not vid or not url:
        return None
    if url and not url.startswith("http") and fallback_platform == "youtube":
        url = f"https://www.youtube.com/watch?v={vid}"
    platform = platform_of(url) if platform_of(url) != "other" else fallback_platform
    return {
        "id": f"{platform}:{vid}",
        "platform": platform,
        "url": url,
        "channel": e.get("channel") or e.get("uploader") or e.get("creator"),
        "channel_id": e.get("channel_id") or e.get("uploader_id"),
        "title": e.get("title") or "",
        "description": e.get("description") or "",
        "published_at": _published(e),
        "duration": e.get("duration"),
        "views": e.get("view_count"),
        "likes": e.get("like_count"),
        "comments": e.get("comment_count"),
        "channel_followers": e.get("channel_follower_count"),
    }


def _with_youtube_tab(url: str, tab: str | None) -> str:
    is_channel = any(k in url for k in ("/@", "/channel/", "/c/", "/user/"))
    if not tab or not is_channel:
        return url
    if url.rstrip("/").endswith(("/shorts", "/videos", "/streams", "/featured")):
        return url
    return url.rstrip("/") + "/" + tab


def list_videos(url: str, limit: int = 30, youtube_tab: str | None = None) -> list[dict[str, Any]]:
    """Recent uploads of a profile/channel/playlist. Flat listing: fast, stats where the site provides them.

    youtube_tab: "shorts" when studying competitor clip pages, "videos" for long-form sources.
    """
    platform = platform_of(url)
    if platform == "youtube":
        url = _with_youtube_tab(url, youtube_tab)
    with _ydl({"extract_flat": "in_playlist", "playlistend": limit, "skip_download": True}) as y:
        info = y.extract_info(url, download=False)
    entries = info.get("entries") or [info]
    out = []
    for e in entries:
        if not e:
            continue
        n = normalize_entry(e, platform)
        if n:
            if not n["channel"]:
                n["channel"] = info.get("channel") or info.get("uploader") or info.get("title")
            if not n["channel_followers"]:
                n["channel_followers"] = info.get("channel_follower_count")
            out.append(n)
    return out[:limit]


def video_metadata(url: str) -> dict[str, Any]:
    with _ydl({"skip_download": True}) as y:
        info = y.extract_info(url, download=False)
    n = normalize_entry(info, platform_of(url))
    if n is None:
        raise RuntimeError(f"could not read metadata for {url}")
    return n


def download(url: str, out_dir: Path, max_height: int = 1080, name: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmpl = str(out_dir / ((name or "%(id)s") + ".%(ext)s"))
    fmt = (
        f"bv*[height<={max_height}][ext=mp4]+ba[ext=m4a]/"
        f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
    )
    with _ydl({"format": fmt, "outtmpl": tmpl, "merge_output_format": "mp4"}) as y:
        info = y.extract_info(url, download=True)
        path = Path(y.prepare_filename(info))
    if path.suffix != ".mp4" and path.with_suffix(".mp4").exists():
        path = path.with_suffix(".mp4")
    if not path.exists():
        candidates = sorted(out_dir.glob((name or info.get("id", "*")) + ".*"))
        if not candidates:
            raise RuntimeError(f"download of {url} produced no file")
        path = candidates[0]
    return path


def download_audio(url: str, out_dir: Path, name: str) -> Path:
    """Audio only (a 6h VOD is ~300-500 MB instead of many GB of video)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob(f"{name}.audio.*"))
    if existing:
        return existing[0]
    tmpl = str(out_dir / f"{name}.audio.%(ext)s")
    fmt = "bestaudio[ext=m4a]/bestaudio/worstaudio/worst"  # Twitch exposes an Audio_Only rendition
    with _ydl({"format": fmt, "outtmpl": tmpl}) as y:
        info = y.extract_info(url, download=True)
        path = Path(y.prepare_filename(info))
    if not path.exists():
        found = sorted(out_dir.glob(f"{name}.audio.*"))
        if not found:
            raise RuntimeError(f"audio download of {url} produced no file")
        path = found[0]
    return path


def download_section(url: str, out_dir: Path, start: float, end: float, name: str, max_height: int = 1080) -> Path:
    """Only the [start, end] seconds of a long VOD, cut accurately (re-encoded at the cut points)."""
    from yt_dlp.utils import download_range_func

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{name}.mp4"
    if target.exists():
        return target
    fmt = f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
    opts = {
        "format": fmt,
        "outtmpl": str(out_dir / f"{name}.%(ext)s"),
        "merge_output_format": "mp4",
        "download_ranges": download_range_func(None, [(max(0.0, start), end)]),
        "force_keyframes_at_cuts": True,
    }
    with _ydl(opts) as y:
        y.extract_info(url, download=True)
    if not target.exists():
        found = sorted(out_dir.glob(f"{name}.*"))
        if not found:
            raise RuntimeError(f"section download of {url} [{start:.0f}-{end:.0f}] produced no file")
        return found[0]
    return target
