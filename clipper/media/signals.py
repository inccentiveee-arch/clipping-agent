"""Where are the moments in a multi-hour stream?

Stream clippers find moments the way a human would: when the streamer gets loud
(rage, screaming, laughing) and when chat explodes. We compute both per second:

  * loudness: RMS level of the audio vs. a rolling 5-minute baseline, so a
    quiet stream and a loud one are judged on their own terms
  * chat: messages per second from the chat replay where the platform exposes
    one (YouTube live chat replays; Twitch/Kick when yt-dlp can fetch it),
    with extra weight for hype messages (LMAO, KEKW, W, 💀, "clip it", ...)

The top peaks become windows (a few minutes of setup before the peak, a bit
after). Only those windows get transcribed and shown to the producer, which is
how a 6-8 hour VOD stays fast and cheap.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

HYPE_RE = re.compile(
    r"\b(lmao+|lmfao+|kekw|omegalul|lul+|lol+|w+|l+|holy|wtf|no way|clip (it|that)|bro+|insane|crazy|"
    r"pog+|poggers|monkas|aware|icant|deadass)\b|💀|😂|🤣|😭|🔥|‼️",
    re.IGNORECASE,
)
SR = 8000


@dataclass
class Window:
    start: float
    end: float
    peak: float
    score: float


@dataclass
class HypeMap:
    duration: float
    loud_excess_db: np.ndarray            # per second
    chat_rate: np.ndarray | None = None   # weighted messages per second
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def describe(self, t0: float, t1: float) -> str:
        """Short marker for a transcript line, e.g. 'LOUD +9dB, chat x3.4'."""
        a, b = int(max(0, t0)), int(min(len(self.loud_excess_db), max(t0 + 1, t1)))
        if b <= a:
            return ""
        parts = []
        loud = float(np.max(self.loud_excess_db[a:b]))
        if loud >= 6:
            parts.append(f"LOUD +{loud:.0f}dB")
        if self.chat_rate is not None and len(self.chat_rate):
            base = float(np.median(self.chat_rate)) or 0.05
            mult = float(np.max(self.chat_rate[a:min(b + 8, len(self.chat_rate))])) / base  # chat reacts late
            if mult >= 2.5:
                parts.append(f"chat x{mult:.1f}")
        return ", ".join(parts)


def _rolling(x: np.ndarray, w: int, fn) -> np.ndarray:
    if len(x) == 0:
        return x
    w = max(1, min(w, len(x)))
    pad = np.pad(x, (w // 2, w - 1 - w // 2), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(pad, w)
    return fn(view, axis=1)


def _robust_z(x: np.ndarray) -> np.ndarray:
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 or (np.std(x) or 1.0)
    return (x - med) / mad


def loudness_per_second(audio: Path) -> np.ndarray:
    """RMS level in dBFS for every second of audio (streamed through ffmpeg, constant memory)."""
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(audio), "-vn", "-ac", "1", "-ar", str(SR),
         "-f", "s16le", "-"],
        stdout=subprocess.PIPE,
    )
    out: list[float] = []
    assert proc.stdout is not None
    while True:
        buf = proc.stdout.read(SR * 2)
        if not buf:
            break
        a = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(a * a))) if len(a) else 0.0
        out.append(20 * np.log10(max(rms, 1.0) / 32768.0))
    proc.wait()
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg failed reading audio from {audio}")
    return np.array(out, dtype=np.float32)


# ------------------------------------------------------------------------------ chat replay
def fetch_chat_times(url: str, out_dir: Path) -> list[tuple[float, str]] | None:
    """[(offset_seconds, message), ...] from the VOD's chat replay, or None if unavailable."""
    from .download import _ydl

    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("chat.*"))
    if not existing:
        opts = {
            "skip_download": True,
            "writesubtitles": True,
            "subtitleslangs": ["live_chat", "rechat"],
            "outtmpl": str(out_dir / "chat.%(ext)s"),
        }
        try:
            with _ydl(opts) as y:
                y.extract_info(url, download=True)
        except Exception as e:  # noqa: BLE001 - chat is a bonus signal
            log.info("no chat replay for %s: %s", url, e)
            return None
        existing = sorted(out_dir.glob("chat.*"))
    if not existing:
        return None
    return parse_chat_file(existing[0])


def parse_chat_file(path: Path) -> list[tuple[float, str]] | None:
    msgs: list[tuple[float, str]] = []
    text = path.read_text(errors="ignore")
    # YouTube live_chat: one JSON object per line
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        action = obj.get("replayChatItemAction") or {}
        off = action.get("videoOffsetTimeMsec")
        if off is None:
            continue
        body = ""
        for act in action.get("actions", []):
            item = (act.get("addChatItemAction") or {}).get("item", {})
            renderer = item.get("liveChatTextMessageRenderer") or item.get("liveChatPaidMessageRenderer") or {}
            runs = (renderer.get("message") or {}).get("runs", [])
            body += "".join(r.get("text", "") or r.get("emoji", {}).get("shortcuts", [""])[0] for r in runs)
        msgs.append((int(off) / 1000.0, body))
    if msgs:
        return msgs
    # Twitch rechat: JSON with comments[].content_offset_seconds
    try:
        data = json.loads(text)
    except ValueError:
        return None
    comments = data.get("comments") if isinstance(data, dict) else data
    for c in comments or []:
        off = c.get("content_offset_seconds")
        if off is not None:
            body = (c.get("message") or {}).get("body", "") if isinstance(c.get("message"), dict) else ""
            msgs.append((float(off), body))
    return msgs or None


def chat_rate(msgs: list[tuple[float, str]], duration: float) -> np.ndarray:
    n = int(duration) + 1
    rate = np.zeros(n, dtype=np.float32)
    for t, body in msgs:
        i = int(t)
        if 0 <= i < n:
            rate[i] += 1.0 + (1.5 if HYPE_RE.search(body or "") else 0.0)
    return rate


# ------------------------------------------------------------------------------ scoring
def build_hype(loud_db: np.ndarray, chat: np.ndarray | None = None) -> HypeMap:
    baseline = _rolling(loud_db, 300, np.median)
    excess = np.clip(loud_db - baseline, -30, 30)
    score = _robust_z(_rolling(excess, 8, np.max))
    if chat is not None and len(chat) and chat.sum() > 20:
        c = np.zeros_like(loud_db)
        m = min(len(c), len(chat))
        c[:m] = chat[:m]
        chat_s = _rolling(c, 20, np.mean)
        chat_s = np.concatenate([chat_s[8:], np.repeat(chat_s[-1:], 8)])  # chat lags the moment by ~5-10s
        score = score + 1.3 * _robust_z(chat_s)
    else:
        chat = None
    score = _rolling(score, 15, np.mean)
    return HypeMap(duration=float(len(loud_db)), loud_excess_db=excess, chat_rate=chat, score=score)


def pick_windows(h: HypeMap, k: int, before: int, after: int) -> list[Window]:
    """Top-k non-overlapping peaks -> windows, merged where they touch, in time order."""
    s = h.score.copy()
    n = len(s)
    picks: list[Window] = []
    for _ in range(k):
        if n == 0:
            break
        i = int(np.argmax(s))
        if not np.isfinite(s[i]) or (picks and s[i] < 0.5):
            break
        picks.append(Window(max(0.0, i - before), min(float(n), i + after), float(i), float(h.score[i])))
        s[max(0, i - before - after):min(n, i + before + after)] = -np.inf
    return merge_windows(picks)


def merge_windows(windows: list[Window]) -> list[Window]:
    """Time-ordered windows, merged where they touch (the merged window keeps the stronger peak)."""
    merged: list[Window] = []
    for w in sorted(windows, key=lambda w: w.start):
        if merged and w.start <= merged[-1].end:
            m = merged[-1]
            best = m if m.score >= w.score else w
            merged[-1] = Window(m.start, max(m.end, w.end), best.peak, best.score)
        else:
            merged.append(w)
    return merged


# ------------------------------------------------------------------------------ alignment
def envelope(path: Path, start: float, seconds: float, hop: float = 0.02) -> np.ndarray:
    """RMS envelope of [start, start+seconds] at `hop` resolution."""
    sr = 16000
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}", "-t", f"{seconds:.3f}",
         "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"],
        capture_output=True, check=True,
    )
    a = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    n = int(sr * hop)
    if len(a) < n:
        return np.zeros(0, dtype=np.float32)
    frames = a[: len(a) // n * n].reshape(-1, n)
    return np.log10(np.sqrt((frames * frames).mean(axis=1)) + 1.0)


def refine_offset(section: Path, full_audio: Path, approx: float, search: float = 3.0, hop: float = 0.02) -> float:
    """Exact position of `section` inside `full_audio`, searching +-`search` seconds around `approx`.

    Section downloads from HLS can start a little off the requested time; matching the audio
    envelopes keeps burned-in captions in sync. Returns `approx` when there's no clear match.
    """
    probe_len = 20.0
    sec = envelope(section, 0.0, probe_len, hop)
    ref_start = max(0.0, approx - search)
    ref = envelope(full_audio, ref_start, probe_len + 2 * search, hop)
    if len(sec) < 50 or len(ref) <= len(sec):
        return approx
    sec = (sec - sec.mean()) / (sec.std() or 1.0)
    best, best_lag = -np.inf, None
    for lag in range(0, len(ref) - len(sec) + 1):
        seg = ref[lag:lag + len(sec)]
        sd = seg.std()
        if sd == 0:
            continue
        c = float(np.dot(sec, (seg - seg.mean()) / sd)) / len(sec)
        if c > best:
            best, best_lag = c, lag
    if best_lag is None or best < 0.6:
        return approx
    return ref_start + best_lag * hop
