"""Animated word-by-word captions and hook banner as an ASS subtitle file.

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
            if e - s > 0.02:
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
            len(cur) >= per_chunk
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


def caption_y(position: str, layout_mode: str) -> int:
    if layout_mode == "split":
        # Classic streamer-clip look: captions sit on the seam between facecam and gameplay.
        return {"upper": 790, "center": 790, "lower_third": 1500}.get(position, 790)
    if layout_mode == "blur_pad":
        # Video band sits in the middle; keep captions off the speaker.
        return {"upper": 470, "center": 1420, "lower_third": 1480}.get(position, 1420)
    return {"upper": 620, "center": 1180, "lower_third": 1440}.get(position, 1180)


def _wrap_banner(text: str, max_line: int = 20) -> str:
    words, lines, cur = clean(text).split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_line:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return r"\N".join(lines[:3])


def build_ass(
    words: list[TimedWord],
    style: EditStyle,
    duration: float,
    layout_mode: str,
    hook_text: str = "",
    watermark: str = "",
    caption_y_shift: int = 0,
    size_scale: float = 1.0,
) -> str:
    c = style.captions
    size = max(40, int(c.font_size * size_scale))
    max_chars = max(8, int(16 * 96 / size))
    prim = ass_color(c.primary_color)
    hl = ass_color(c.highlight_color or c.primary_color)
    outline = ass_color(c.outline_color or "#000000")
    y = caption_y(c.position, layout_mode) + caption_y_shift

    if style.hook_banner_style == "white_box":
        hook_style = f"Style: Hook,{c.font},74,&H00111111,&H00111111,&H00FFFFFF,&H00FFFFFF,0,0,0,0,100,100,0,0,3,18,0,8,80,80,0,1"
    elif style.hook_banner_style == "black_box":
        hook_style = f"Style: Hook,{c.font},74,&H00FFFFFF,&H00FFFFFF,&H30000000,&H30000000,0,0,0,0,100,100,0,0,3,18,0,8,80,80,0,1"
    else:
        hook_style = f"Style: Hook,{c.font},80,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,6,2,8,80,80,0,1"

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
        hook_style,
        "Style: Mark,Poppins ExtraBold,34,&H80FFFFFF,&H80FFFFFF,&H90000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,40,40,260,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    chunks = chunk_words(words, max(1, c.words_per_chunk), max_chars=max_chars)
    for ci, chunk in enumerate(chunks):
        chunk_end = chunk[-1].end + 0.25
        if ci + 1 < len(chunks):
            nxt = chunks[ci + 1][0].start
            chunk_end = nxt if nxt - chunk[-1].end < 0.5 else min(chunk_end, nxt)
        chunk_end = min(chunk_end, duration)
        texts = [clean(w.text.upper() if c.uppercase else w.text) for w in chunk]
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
            lines.append(
                f"Dialogue: 1,{ts(start)},{ts(end)},Cap,,0,0,0,,{{\\an5\\pos({W // 2},{y}){intro}}}" + " ".join(parts)
            )

    if style.hook_banner and hook_text.strip():
        hook_y = {"blur_pad": 420, "split": 900}.get(layout_mode, 300)
        lines.append(
            f"Dialogue: 2,{ts(0)},{ts(min(duration, style.hook_banner_seconds))},Hook,,0,0,0,,"
            f"{{\\an8\\pos({W // 2},{hook_y})\\fad(0,150)}}{_wrap_banner(hook_text)}"
        )
    if watermark.strip():
        lines.append(f"Dialogue: 0,{ts(0)},{ts(duration)},Mark,,0,0,0,,{clean(watermark)}")
    return "\n".join(lines) + "\n"


def write_ass(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path
