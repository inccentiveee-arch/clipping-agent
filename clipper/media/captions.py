"""Animated word-by-word captions (plus *SOUND* descriptors) as an ASS subtitle file.

Styles come straight from the strategist's EditStyle (font, size, chunking,
highlight color, position, animation), so caption trends the analyst spots in
winning videos flow into what we render.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..schemas import EditStyle
from .transcribe import Word

W, H = 1080, 1920


@dataclass
class TimedWord:
    start: float  # output timeline seconds
    end: float
    text: str
    sfx: bool = False  # a *SOUND DESCRIPTOR* caption rather than a spoken word


def add_sound_captions(words: list[TimedWord], sounds: list[tuple[float, str]], duration: float,
                       hold: float = 0.9) -> list[TimedWord]:
    """Insert *SCREAMS*-style captions into gaps between spoken words (never on top of speech)."""
    out = list(words)
    for t, text in sounds:
        text = text.strip()
        if not text or not (0 <= t < duration - 0.3):
            continue
        if not text.startswith("*"):
            text = f"*{text.strip('*')}*"
        end = min(t + hold, duration)
        if any(w.start < end and w.end > t for w in out):
            continue
        out.append(TimedWord(t, end, text, sfx=True))
    return sorted(out, key=lambda w: w.start)


def ass_color(hex_color: str, alpha: int = 0) -> str:
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6 or not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        h = "FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def ts(t: float) -> str:
    t = max(0.0, t)
    hh = int(t // 3600)
    mm = int(t % 3600 // 60)
    ss = t % 60
    return f"{hh}:{mm:02d}:{ss:05.2f}"


def clean(text: str) -> str:
    return re.sub(r"[{}\\]", "", text).replace("\n", " ").strip()


def caption_text(text: str) -> str:
    """Caption pages drop trailing commas and periods ("7," -> "7"); ! and ? stay."""
    t = clean(text)
    return t.rstrip(",.") or t


def _is_number(text: str) -> bool:
    return NUMBER_RE.match(text.strip()) is not None


def map_words(words: list[Word], pieces: list[tuple[float, float]]) -> list[TimedWord]:
    """Place source-timeline words onto the output timeline (pieces are concatenated in order)."""
    out: list[TimedWord] = []
    offset = 0.0
    for a, b in pieces:
        for w in words:
            if w.end <= a or w.start >= b:
                continue
            s = max(w.start, a) - a + offset
            e = min(w.end, b) - a + offset
            if e - s <= 0.02:
                continue
            if out and w.text.startswith("-") and len(w.text) > 1 and s - out[-1].end < 0.3:
                out[-1] = TimedWord(out[-1].start, e, out[-1].text.rstrip(",.") + w.text)  # "fat" "-ass" -> "fat-ass"
            else:
                out.append(TimedWord(s, e, w.text))
        offset += b - a
    return out


def chunk_words(words: list[TimedWord], per_chunk: int, max_chars: int = 16, gap: float = 0.45
                ) -> list[list[TimedWord]]:
    chunks: list[list[TimedWord]] = []
    cur: list[TimedWord] = []
    for w in words:
        chars = sum(len(x.text) + 1 for x in cur) + len(w.text)
        brk = bool(cur) and (
            w.sfx or cur[-1].sfx  # sound descriptors always stand alone
            or _is_number(w.text) or _is_number(cur[-1].text)  # so do numbers (blown up in build_ass)
            or len(cur) >= per_chunk
            or chars > max_chars
            or w.start - cur[-1].end > gap
            or cur[-1].text.endswith((".", "?", "!", ","))
        )
        if brk:
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    return chunks


def caption_y(position: str, layout_mode: str, split_top_h: int = 960) -> int:
    if layout_mode == "stack":
        # The seam holds the headline; captions sit in the upper part of the game panel.
        seam = split_top_h
        return {"upper": seam, "center": int(seam + (H - seam) * 0.25),
                "lower_third": int(seam + (H - seam) * 0.55)}.get(position, int(seam + (H - seam) * 0.25))
    if layout_mode == "split":
        # Classic streamer-clip look: captions sit on the seam between facecam and gameplay.
        seam = split_top_h
        return {"upper": seam, "center": seam, "lower_third": int(seam + (H - seam) * 0.62)}.get(position, seam)
    if layout_mode == "blur_pad":
        # Video band sits in the middle; keep captions off the speaker.
        return {"upper": 470, "center": 1420, "lower_third": 1480}.get(position, 1420)
    return {"upper": 620, "center": 1180, "lower_third": 1440}.get(position, 1180)


@dataclass
class Region:
    """A stretch of the output timeline with one layout (a clip can cut from the streamer's desktop to a
    full-screen camera); captions sit where that layout wants them."""
    start: float
    end: float
    mode: str
    seam: int = 960                      # cam/content seam for split and stack layouts
    avoid: tuple[int, int] | None = None  # band held by a persistent headline in this stretch
    y: int | None = None                  # explicit caption y, overriding the layout's default


def build_ass(
    words: list[TimedWord],
    style: EditStyle,
    duration: float,
    layout_mode: str,
    watermark: str = "",
    caption_y_shift: int = 0,
    size_scale: float = 1.0,
    split_top_h: int = 960,
    avoid: tuple[int, int] | None = None,
    regions: list[Region] | None = None,
) -> str:
    """ASS captions. `avoid` is a (top, bottom) band held by a persistent headline; captions move below it.

    `regions` (output timeline) place captions per layout when a clip changes layout part way; without
    them the whole clip uses `layout_mode` / `split_top_h` / `avoid`. Caption pages never span two regions.
    """
    c = style.captions
    size = max(40, int(c.font_size * size_scale))
    max_chars = max(8, int(16 * 96 / size))
    prim = ass_color(c.primary_color)
    hl = ass_color(c.highlight_color or c.primary_color)
    outline = ass_color(c.outline_color or "#000000")
    regions = sorted(regions or [Region(0.0, duration, layout_mode, split_top_h, avoid)], key=lambda r: r.start)

    def region_y(r: Region) -> int:
        y = (r.y if r.y is not None else caption_y(c.position, r.mode, r.seam)) + caption_y_shift
        if r.avoid and r.avoid[0] - size <= y <= r.avoid[1] + size:
            y = r.avoid[1] + 40 + size // 2
        return y

    def region_at(t: float) -> int:
        idx = 0
        for i, r in enumerate(regions):
            if r.start <= t + 1e-6:
                idx = i
        return idx

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {W}",
        f"PlayResY: {H}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{c.font},{size},{prim},{hl},{outline},&H80000000,0,0,0,0,100,100,1,0,1,"
        f"{max(0, c.outline_width)},3,5,70,70,0,1",
        "Style: Mark,Poppins ExtraBold,34,&H80FFFFFF,&H80FFFFFF,&H90000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,40,40,260,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    chunks: list[list[TimedWord]] = []
    chunk_region: list[int] = []
    if c.enabled:
        by_region: dict[int, list[TimedWord]] = {}
        for w in words:
            by_region.setdefault(region_at(w.start), []).append(w)
        for ri in sorted(by_region):
            for ch in chunk_words(by_region[ri], max(1, c.words_per_chunk), max_chars=max_chars):
                chunks.append(ch)
                chunk_region.append(ri)
    for ci, chunk in enumerate(chunks):
        region = regions[chunk_region[ci]]
        y = region_y(region)
        chunk_end = chunk[-1].end + 0.25
        if ci + 1 < len(chunks):
            nxt = chunks[ci + 1][0].start
            chunk_end = nxt if nxt - chunk[-1].end < 0.5 else min(chunk_end, nxt)
        chunk_end = min(chunk_end, duration)
        if chunk_region[ci] + 1 < len(regions):  # don't carry a page over a layout change
            chunk_end = min(chunk_end, max(regions[chunk_region[ci] + 1].start, chunk[-1].end))
        texts = [caption_text(w.text.upper() if c.uppercase else w.text) for w in chunk]
        for wi, w in enumerate(chunk):
            start = w.start if wi else chunk[0].start
            end = chunk[wi + 1].start if wi + 1 < len(chunk) else chunk_end
            if end - start < 0.03:
                continue
            parts = []
            for k, t in enumerate(texts):
                if k == wi and c.animation != "none":
                    pop = r"\fscx112\fscy112" if c.animation == "pop_scale" else ""
                    parts.append(f"{{\\c{hl}{pop}}}{t}{{\\c{prim}\\fscx100\\fscy100}}")
                else:
                    parts.append(t)
            intro = ""
            if wi == 0 and c.animation == "pop_scale":
                intro = r"\fscx80\fscy80\t(0,90,\fscx100\fscy100)"
            big = len(chunk) == 1 and NUMBER_RE.match(texts[0]) is not None
            want = int(size * 2.3) if big else size  # countdowns and money land harder when they are huge
            fit = fit_size(" ".join(texts), c.font, want)
            if big:
                intro += f"\\c{hl}"
            if fit != size:
                intro += f"\\fs{fit}"
            lines.append(
                f"Dialogue: 1,{ts(start)},{ts(end)},Cap,,0,0,0,,{{\\an5\\pos({W // 2},{y}){intro}}}" + " ".join(parts)
            )

    if watermark.strip():
        lines.append(f"Dialogue: 0,{ts(0)},{ts(duration)},Mark,,0,0,0,,{clean(watermark)}")
    return "\n".join(lines) + "\n"


NUMBER_RE = re.compile(r"^\$?\d[\d,.]*[KMB%]?[,.!?]?$", re.IGNORECASE)

FONT_FILES = {
    "Anton": "Anton-Regular.ttf",
    "Bebas Neue": "BebasNeue-Regular.ttf",
    "Poppins Black": "Poppins-Black.ttf",
    "Poppins ExtraBold": "Poppins-ExtraBold.ttf",
}


def fit_size(text: str, font: str, size: int, max_w: int = W - 140) -> int:
    """Font size at which `text` fits on one line of the 1080 canvas (big single-word captions can overflow).

    libass scales a font so its ascent+descent equals the style's font size, so the rendered width is
    Pillow's width at `size` times size / (ascent + descent).
    """
    from functools import lru_cache

    from PIL import ImageFont

    from ..config import FONTS_DIR

    @lru_cache(maxsize=8)
    def _font(name: str, px: int):
        f = FONTS_DIR / FONT_FILES.get(name, "Poppins-Black.ttf")
        return ImageFont.truetype(str(f), px) if f.exists() else None

    pil = _font(font, size)
    if pil is None or not text:
        return size
    asc, desc = pil.getmetrics()
    width = pil.getlength(text) * size / max(1, asc + desc)
    return size if width <= max_w else max(30, int(size * max_w / width))


def write_ass(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
