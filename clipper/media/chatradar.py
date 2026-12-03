"""Find clip-worthy stream moments from how chat reacts.

Chat is the audience voting in real time. A moment is worth clipping when chat
  * speeds up well past its normal pace for this stream (a 10-minute rolling baseline),
  * floods with a reaction: laughing (KEKW, 💀, ICANT), shock ("???", WTF, NO WAY), W / L, hype (POG, LETS GO),
    or explicitly asks for a clip ("CLIP IT", !clip),
  * spams the same line (a copypasta or a chant: "LACY GOT SWATTED", "WWWW"), which usually names the moment,
  * or viewers cut community clips from it (the strongest "people want to share this" signal).

Reaction kinds map to why a clip gets comments and reposts: funny and cringe moments get shared and tagged,
shock and L moments get argued about in the comments, W and hype moments get reposted by fans.
Chat reacts 3-10 s after what happened, so a moment's setup starts well before the chat peak.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .twitch import ChatMsg

REACTIONS: dict[str, re.Pattern[str]] = {
    "funny": re.compile(
        r"\b(kekw|kekl|lul|lulw|omegalul|lmao+|lmfao+|lo+l|ha(ha)+h?|icant|i cant|xd+|dead|crying|pepelaugh|"
        r"kappa|forsenlul|lolw|sob)\b|💀|😂|🤣|😭", re.I),
    # "what" / "yo" / "wait" / "nah" are reactions only on their own ("WHAT??"), not inside a question.
    "shock": re.compile(r"^\s*\?+\s*$|\b(wtf|no wa+y+|bro wh?at|holy (shit|fuck|moly|crap)|omf?g|monkas|monkaw)\b"
                        r"|^\s*(wha+t+|na+h+|yo+|wait+|holy+|bro+|huh+)\W*$|😳|😱|🤯", re.I),
    "W": re.compile(r"^\s*(w+\s*)+$|\b(w+ (lacy|stream|chat)|dub)\b", re.I),
    "L": re.compile(r"^\s*(l+\s*)+$|\b(ratio|cringe|aware|sadge|yikes|fell off|down bad|bozo)\b|😬", re.I),
    "hype": re.compile(r"\b(pog+|poggers|pogchamp|lets go+|let'?s go+|goat|insane|huge|clutch|ez|sheesh)\b|🔥|🐐",
                       re.I),
    "clip": re.compile(r"\b(clip (it|that)|clipped|clipping)\b|!clip", re.I),
}
SHARE_REASON = {
    "funny": "funny: people tag friends and repost",
    "shock": "shocking: people comment to react and argue",
    "W": "a W: fans repost and hype it in the comments",
    "L": "an L / cringe: people pile on in the comments",
    "hype": "hype: fans repost",
    "clip": "chat itself asked for a clip",
}


# Chatters append invisible characters to dodge Twitch's duplicate-message filter ("ww stream \u034f").
INVISIBLE = re.compile("[\u034f\u200b-\u200f\u2060-\u2064\ufeff\U000e0000-\U000e007f]")


def normalize(text: str) -> str:
    """Comparable form of a chat line: lowercase, no @mentions, repeated letters collapsed ("LMAOOOO" -> "lmao")."""
    t = INVISIBLE.sub("", re.sub(r"@\w+", "", text.lower()))
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip(" .!")


def reaction_of(text: str) -> str | None:
    for kind, rx in REACTIONS.items():
        if rx.search(text):
            return kind
    return None


@dataclass
class Moment:
    peak: float                    # second where chat peaked (VOD time)
    score: float
    speed: float                   # chat speed at the peak vs this stream's normal pace (x)
    kind: str                      # dominant reaction
    reactions: dict[str, int]
    top_lines: list[tuple[str, int]]
    clips: list[dict] = field(default_factory=list)   # community clips cut from here
    sampled: int = 0               # chat messages seen around the peak

    @property
    def event(self) -> float:
        """Estimated time of the thing chat is reacting to."""
        return max(0.0, self.peak - 6)

    @property
    def clip_views(self) -> int:
        return sum(c.get("views", 0) for c in self.clips)

    def describe(self) -> str:
        lines = ", ".join(f'"{t}" x{n}' for t, n in self.top_lines[:4])
        rx = ", ".join(f"{k} {v}" for k, v in sorted(self.reactions.items(), key=lambda kv: -kv[1]) if v)
        s = f"chat x{self.speed:.1f} speed, mostly {self.kind} ({rx}); top lines: {lines}"
        if self.clips:
            s += f"; {len(self.clips)} community clip(s), {self.clip_views:,} views"
        return s


def _rolling_median(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) == 0:
        return x
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, w)[: len(x)]
    return np.median(win, axis=1)


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) == 0:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def summarize(msgs: list[ChatMsg], t0: float, t1: float, top: int = 6) -> tuple[dict[str, int], list[tuple[str, int]], int]:
    """(reaction counts, most repeated lines, messages seen) for chat in [t0, t1]."""
    window = [m for m in msgs if t0 <= m.t <= t1 and m.text]
    reactions = Counter(k for m in window if (k := reaction_of(m.text)))
    lines = Counter(normalize(m.text) for m in window)
    repeated = [(t, n) for t, n in lines.most_common(top * 2) if t and n >= 2][:top]
    return {k: reactions.get(k, 0) for k in REACTIONS}, repeated, len(window)


def chat_context(msgs: list[ChatMsg], t0: float, t1: float) -> str:
    """One line for the producer: what chat was saying in [t0, t1]."""
    reactions, lines, n = summarize(msgs, t0, t1)
    if not n:
        return ""
    rx = ", ".join(f"{k} {v}" for k, v in sorted(reactions.items(), key=lambda kv: -kv[1]) if v)
    rep = ", ".join(f'"{t}" x{c}' for t, c in lines[:5])
    return f"chat ({n} msgs sampled): {rx or 'no strong reaction'}; repeated: {rep or '-'}"


def find_moments(msgs: list[ChatMsg], speed: np.ndarray, clips: list[dict] | None = None, k: int = 12,
                 min_gap: float = 90.0, min_speed: float = 1.8) -> list[Moment]:
    """Rank chat-driven moments. `speed` is chat msgs/s for every second of the VOD (ChatSample.rate_per_second)."""
    n = len(speed)
    if n < 60 or not np.any(speed > 0):
        return []
    clips = clips or []
    coarse = speed[::10]  # baseline on 10 s bins (a 10-minute window over hours of stream)
    base = np.repeat(_rolling_median(coarse, 61), 10)[:n]
    floor = max(0.2, float(np.percentile(speed[speed > 0], 20)) if np.any(speed > 0) else 0.2)
    mult = _smooth(speed, 5) / np.maximum(base, floor)

    # reaction share and spam per second from the sampled messages (+-10 s)
    per_sec_react = np.zeros(n)
    per_sec_total = np.zeros(n)
    for m in msgs:
        i = int(m.t)
        if 0 <= i < n:
            per_sec_total[i] += 1
            if reaction_of(m.text):
                per_sec_react[i] += 1
    react_share = _smooth(per_sec_react, 21) / np.maximum(_smooth(per_sec_total, 21), 1e-6)

    clip_boost = np.zeros(n)
    for c in clips:
        # a community clip ends around the moment (viewers clip right after it happens)
        t = int(min(n - 1, max(0, c["offset"] + c.get("duration", 30) * 0.7)))
        clip_boost[max(0, t - 15): t + 15] += 0.6 + 0.25 * math.log10(1 + c.get("views", 0))

    score = np.log2(np.maximum(mult, 1e-3)) * (0.6 + react_share) + clip_boost
    score[mult < min_speed] = np.minimum(score[mult < min_speed], clip_boost[mult < min_speed])

    moments: list[Moment] = []
    s = score.copy()
    for _ in range(k):
        i = int(np.argmax(s))
        if not np.isfinite(s[i]) or s[i] <= 0.3:
            break
        lo, hi = max(0, i - int(min_gap)), min(n, i + int(min_gap))
        s[lo:hi] = -np.inf
        reactions, lines, seen = summarize(msgs, i - 12, i + 12)
        kind = max(reactions, key=reactions.get) if any(reactions.values()) else "chatter"
        near = [c for c in clips if abs((c["offset"] + c.get("duration", 30) * 0.7) - i) < 45]
        moments.append(Moment(float(i), float(score[i]), float(mult[i]), kind, reactions, lines, near, seen))
    moments.sort(key=lambda m: -m.score)
    return moments
