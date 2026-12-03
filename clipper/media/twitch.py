"""Twitch through its public web API (gql.twitch.tv, the API the twitch.tv site itself uses).

  channel()               live status (with the in-progress VOD) and recent VODs
  vod_chat()              chat replay, sampled by offset (see below)
  vod_clips()             community clips with the VOD offset each one was cut from
  vod_segments()          the VOD's HLS segments; works while the stream is live, because the
                          archive VOD grows as the stream goes (a few minutes behind)
  download_vod_section()  only the segments covering [start, end], joined into one file

Chat replay: Twitch serves a page of ~60 messages starting at any offset, but paging onward with a cursor
needs a browser integrity token, which we don't try to get. So we sample: one page every few seconds. How
much stream time a page covers tells us how fast chat is moving (60 messages in 25 s is normal; 60 in 3 s is
chat exploding), and the messages themselves tell us what chat is spamming.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

GQL_URL = "https://gql.twitch.tv/gql"
CLIENT_ID = "kimne78kx3ncx6brgo4mv6wki5h1ko"  # the twitch.tv web client's public id
COMMENTS_HASH = "b70a3591ff0f4e0313d126c6a1502d79a1c02baebb288227c582044aa76adf6a"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"


def _http(url: str, data: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 30,
          retries: int = 4) -> bytes:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            code = getattr(e, "code", None)
            if attempt == retries or (code is not None and code < 500 and code != 429):
                raise
            time.sleep(1.5 * 2 ** attempt)
    raise RuntimeError("unreachable")


def gql(payload: dict[str, Any] | list[dict[str, Any]]) -> Any:
    raw = _http(GQL_URL, json.dumps(payload).encode(),
                {"Client-ID": CLIENT_ID, "Content-Type": "application/json"})
    return json.loads(raw)


def _q(query: str, **variables: Any) -> dict[str, Any]:
    r = gql({"query": query, "variables": variables})
    if r.get("errors") and not r.get("data"):
        raise RuntimeError(f"twitch gql: {r['errors']}")
    return r["data"]


# ------------------------------------------------------------------------------ channel
@dataclass
class Vod:
    id: str
    title: str
    created_at: str
    length: float           # seconds (still growing while status == RECORDING)
    views: int = 0
    status: str = "RECORDED"

    @property
    def recording(self) -> bool:
        return self.status == "RECORDING"

    @property
    def url(self) -> str:
        return f"https://www.twitch.tv/videos/{self.id}"


@dataclass
class Channel:
    login: str
    user_id: str
    live: dict[str, Any] | None              # {title, viewers, started_at, game, vod: Vod | None}
    vods: list[Vod] = field(default_factory=list)


def vod_id_of(url: str) -> str | None:
    """"https://www.twitch.tv/videos/2946439768" -> "2946439768"."""
    m = re.search(r"twitch\.tv/videos/(\d+)", url or "")
    return m.group(1) if m else None


def login_of(url: str) -> str | None:
    """"https://www.twitch.tv/lacy/videos" -> "lacy" (None for a VOD link, which names no channel)."""
    m = re.search(r"twitch\.tv/([A-Za-z0-9_]+)", url or "")
    name = m.group(1).lower() if m else None
    return None if name in (None, "videos", "directory", "settings") else name


def channel(login: str, vods: int = 5) -> Channel:
    d = _q("""query($login: String!, $n: Int) { user(login: $login) { id
        stream { title viewersCount createdAt game { name } archiveVideo { id title createdAt lengthSeconds status } }
        videos(first: $n, type: ARCHIVE, sort: TIME) { edges { node { id title createdAt lengthSeconds viewCount status } } }
    } }""", login=login, n=vods)
    u = d.get("user")
    if not u:
        raise ValueError(f"no Twitch channel named {login!r}")

    def vod(n: dict[str, Any] | None) -> Vod | None:
        if not n:
            return None
        return Vod(n["id"], n.get("title") or "", n.get("createdAt") or "", float(n.get("lengthSeconds") or 0),
                   int(n.get("viewCount") or 0), n.get("status") or "RECORDED")

    s = u.get("stream")
    live = None
    if s:
        live = {"title": s.get("title"), "viewers": s.get("viewersCount"), "started_at": s.get("createdAt"),
                "game": (s.get("game") or {}).get("name"), "vod": vod(s.get("archiveVideo"))}
    return Channel(login, u["id"], live, [v for e in u["videos"]["edges"] if (v := vod(e["node"]))])


# ------------------------------------------------------------------------------ chat replay
@dataclass
class ChatMsg:
    t: float      # seconds into the VOD
    user: str
    text: str


@dataclass
class ChatSample:
    messages: list[ChatMsg]
    density: list[tuple[float, float]]   # (t, messages per second) measured from each page's span
    start: float
    end: float

    def rate_per_second(self, duration: float) -> "Any":
        """Chat speed (msgs/s) for each second of [0, duration), interpolated between page measurements."""
        import numpy as np

        n = int(duration) + 1
        if not self.density:
            return np.zeros(n, dtype=np.float32)
        pts = sorted(self.density)
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        out = np.interp(np.arange(n), xs, ys, left=0.0, right=0.0)
        out[: int(self.start)] = 0.0
        out[int(self.end) + 1:] = 0.0
        return out.astype(np.float32)


def _text(node: dict[str, Any]) -> str:
    frags = ((node.get("message") or {}).get("fragments")) or []
    return "".join((f.get("text") or "") for f in frags).strip()


def _comments_page(vod_id: str, offset: float) -> list[dict[str, Any]]:
    body = [{"operationName": "VideoCommentsByOffsetOrCursor",
             "variables": {"videoID": vod_id, "contentOffsetSeconds": int(max(0, offset))},
             "extensions": {"persistedQuery": {"version": 1, "sha256Hash": COMMENTS_HASH}}}]
    r = gql(body)
    video = ((r[0] if isinstance(r, list) else r).get("data") or {}).get("video") or {}
    return [e["node"] for e in ((video.get("comments") or {}).get("edges") or [])]


def page_density(offsets: list[float]) -> float | None:
    """Messages per second implied by one page of comments (None if the page is too small to tell)."""
    if len(offsets) < 8:
        return None
    span = max(offsets) - min(offsets)
    return (len(offsets) - 1) / max(span, 0.5)


def vod_chat(vod_id: str, start: float, end: float, step: float = 8.0, workers: int = 6) -> ChatSample:
    """Sample the chat replay of [start, end] with one page every `step` seconds (parallel, gently)."""
    offsets = [start + i * step for i in range(int(max(0.0, end - start) // step) + 1)]
    seen: dict[str, ChatMsg] = {}
    density: list[tuple[float, float]] = []

    def fetch(off: float) -> list[dict[str, Any]]:
        try:
            return _comments_page(vod_id, off)
        except Exception as e:  # noqa: BLE001 - a missing page is just a gap in the sample
            log.debug("chat page %s@%s failed: %s", vod_id, off, e)
            return []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for nodes in pool.map(fetch, offsets):
            ts = [float(n.get("contentOffsetSeconds") or 0) for n in nodes]
            rate = page_density(ts)
            if rate is not None:
                density.append(((min(ts) + max(ts)) / 2, rate))
            for n, t in zip(nodes, ts):
                key = n.get("id") or f"{t}:{_text(n)}"
                if key not in seen:
                    user = ((n.get("commenter") or {}).get("login")) or ""
                    seen[key] = ChatMsg(t, user, _text(n))
    msgs = sorted(seen.values(), key=lambda m: m.t)
    return ChatSample(msgs, density, start, end)


# ------------------------------------------------------------------------------ community clips
def vod_clips(login: str, vod_id: str | None = None, period: str = "LAST_WEEK") -> list[dict[str, Any]]:
    """Most-viewed community clips (one page of 100) with where in their VOD they were cut from."""
    d = _q("""query($login: String!, $period: ClipsPeriod) { user(login: $login) {
        clips(first: 100, criteria: { period: $period, sort: VIEWS_DESC }) { edges { node {
            slug title viewCount createdAt durationSeconds videoOffsetSeconds video { id } } } } } }""",
           login=login, period=period)
    out = []
    for e in ((d.get("user") or {}).get("clips") or {}).get("edges", []):
        n = e["node"]
        vid = (n.get("video") or {}).get("id")
        if n.get("videoOffsetSeconds") is None or (vod_id and vid != vod_id):
            continue
        out.append({"vod": vid, "offset": float(n["videoOffsetSeconds"]), "duration": float(n.get("durationSeconds") or 0),
                    "views": int(n.get("viewCount") or 0), "title": (n.get("title") or "").strip(),
                    "slug": n.get("slug"), "created_at": n.get("createdAt")})
    return out


# ------------------------------------------------------------------------------ video
def _master_playlist(vod_id: str) -> str:
    d = _q("""query($id: ID!) { videoPlaybackAccessToken(id: $id, params: {
        platform: "web", playerBackend: "mediaplayer", playerType: "site" }) { value signature } }""", id=vod_id)
    tok = d["videoPlaybackAccessToken"]
    url = f"https://usher.ttvnw.net/vod/{vod_id}.m3u8?" + urllib.parse.urlencode(
        {"sig": tok["signature"], "token": tok["value"], "allow_source": "true", "allow_audio_only": "true"})
    return _http(url).decode()


def pick_variant(master: str, max_height: int = 1080) -> str:
    """Media playlist URL of the best variant at or under max_height."""
    best, best_h = None, -1
    for m in re.finditer(r"#EXT-X-STREAM-INF:([^\n]*)\n(\S+)", master):
        res = re.search(r"RESOLUTION=\d+x(\d+)", m.group(1))
        h = int(res.group(1)) if res else 0
        if h and h <= max_height and h > best_h:
            best, best_h = m.group(2), h
    if not best:
        raise RuntimeError("no playable variant in the VOD playlist")
    return best


def parse_media_playlist(text: str, base: str) -> list[tuple[str, float, float]]:
    """[(segment url, start, duration)] with start = seconds into the VOD."""
    segs, t = [], 0.0
    for dur, name in re.findall(r"#EXTINF:([\d.]+),[^\n]*\n(\S+)", text):
        d = float(dur)
        segs.append((urllib.parse.urljoin(base, name), t, d))
        t += d
    return segs


def vod_segments(vod_id: str, max_height: int = 1080) -> list[tuple[str, float, float]]:
    url = pick_variant(_master_playlist(vod_id), max_height)
    return parse_media_playlist(_http(url).decode(), url)


def download_vod_section(vod_id: str, start: float, end: float, out: Path, max_height: int = 1080,
                         segments: list[tuple[str, float, float]] | None = None) -> tuple[Path, float]:
    """Download the segments covering [start, end] into one .mp4. Returns (file, VOD time where it starts)."""
    segs = segments or vod_segments(vod_id, max_height)
    need = [s for s in segs if s[1] + s[2] > start and s[1] < end]
    if not need:
        raise ValueError(f"[{start:.0f}, {end:.0f}] is outside VOD {vod_id} ({segs[-1][1] + segs[-1][2] if segs else 0:.0f}s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        joined = Path(tmp) / "joined.ts"
        with ThreadPoolExecutor(max_workers=6) as pool, joined.open("wb") as fh:
            # MPEG-TS segments can be joined byte for byte; the audio is re-encoded because muted
            # ("-muted.ts") and normal segments carry slightly different AAC streams.
            for data in pool.map(lambda s: _http(s[0], timeout=60), need):
                fh.write(data)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-fflags", "+genpts", "-i", str(joined),
                        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                        "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(out)],
                       check=True, timeout=900)
    return out, need[0][1]
