"""Headline overlays rendered as PNG (Pillow), so they can use TikTok's own font and real color emoji.

Styles seen on top streamer clips (Nov 2026 research, docs/style-research.md):
  tiktok_box   white rounded box hugging each line, black text, sentence case with CAPS on the key
               words, emoji at the end (TJR's official channel; fan pages' "context" headlines)
  plain_white  bold white text, soft shadow, no box ("same age btw.", fan pages' "bro's $3.5M car...")
  black_box    white text on a translucent black box
  white_box    the original heavy all-caps hook banner
An optional quote line ("I blew all of the accounts") sits under the headline in white.
libass can't draw color emoji, which is why these aren't ASS subtitles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import FONTS_DIR

W = 1080
EMOJI_FONT_CANDIDATES = [
    FONTS_DIR / "NotoColorEmoji.ttf",
    Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"),
    Path("/usr/share/fonts/noto/NotoColorEmoji.ttf"),
    Path("/System/Library/Fonts/Apple Color Emoji.ttc"),
]
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿〰〽㊗㊙]"
    "[️‍\U0001F3FB-\U0001F3FF\U000E0020-\U000E007F]*"
    "(?:‍[\U0001F000-\U0001FAFF☀-➿][️]?)*)+"
)


@dataclass
class Overlay:
    path: Path
    y: int          # top edge on the 1080x1920 canvas
    start: float
    end: float      # seconds on the output timeline


@lru_cache(maxsize=16)
def _text_font(size: int, weight: str) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS_DIR / "TikTokSans.ttf"), size)
    try:
        f.set_variation_by_name(weight)
    except (OSError, ValueError):
        pass
    return f


@lru_cache(maxsize=1)
def _emoji_font() -> ImageFont.FreeTypeFont | None:
    for p in EMOJI_FONT_CANDIDATES:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), 109)  # bitmap emoji fonts only exist at 109px
            except OSError:
                continue
    return None


def _runs(text: str) -> list[tuple[str, bool]]:
    out, pos = [], 0
    for m in EMOJI_RE.finditer(text):
        if m.start() > pos:
            out.append((text[pos:m.start()], False))
        out.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def _emoji_img(seq: str, px: int) -> Image.Image | None:
    ef = _emoji_font()
    if ef is None:
        return None
    probe = Image.new("RGBA", (140 * max(1, len(seq)), 140), (0, 0, 0, 0))
    d = ImageDraw.Draw(probe)
    d.text((0, 0), seq, font=ef, embedded_color=True)
    bbox = probe.getbbox()
    if not bbox:
        return None
    img = probe.crop(bbox)
    scale = px / img.height
    return img.resize((max(1, int(img.width * scale)), px), Image.LANCZOS)


def _measure(text: str, font: ImageFont.FreeTypeFont, emoji_px: int) -> int:
    width = 0
    for run, is_emoji in _runs(text):
        if is_emoji:
            img = _emoji_img(run, emoji_px)
            width += (img.width if img else 0) + 4
        else:
            width += int(font.getlength(run))
    return width


def _wrap(text: str, font: ImageFont.FreeTypeFont, emoji_px: int, max_w: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and _measure(trial, font, emoji_px) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return _balance(words, lines[:4], font, emoji_px, max_w)


def _balance(words: list[str], lines: list[str], font, emoji_px: int, max_w: int) -> list[str]:
    """Re-break the same number of lines so they're as even as possible (no lone word on the last line),
    the way TikTok's own text boxes read."""
    n = len(lines)
    if n < 2 or len(words) > 16:
        return lines
    from itertools import combinations

    best, best_key = lines, None
    for cuts in combinations(range(1, len(words)), n - 1):
        bounds = (0, *cuts, len(words))
        cand = [" ".join(words[a:b]) for a, b in zip(bounds, bounds[1:])]
        widths = [_measure(c, font, emoji_px) for c in cand]
        if max(widths) > max_w:
            continue
        key = (max(widths) - min(widths), -widths[0])  # most even; ties: longer top line
        if best_key is None or key < best_key:
            best, best_key = cand, key
    return best


def _draw_line(canvas: Image.Image, x: int, y: int, text: str, font, emoji_px: int, fill, stroke: int = 0) -> None:
    d = ImageDraw.Draw(canvas)
    ascent, _ = font.getmetrics()
    for run, is_emoji in _runs(text):
        if is_emoji:
            img = _emoji_img(run, emoji_px)
            if img:
                canvas.alpha_composite(img, (x + 2, y + max(0, (ascent - emoji_px) // 2 + 4)))
                x += img.width + 4
        else:
            d.text((x, y), run, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            x += int(font.getlength(run))


def strip_emoji(text: str) -> str:
    return EMOJI_RE.sub("", text).strip()


def render_headline(text: str, style: str, out: Path, quote: str = "", font_size: int = 52,
                    max_width: int = 760) -> tuple[Path, int]:
    """Render the headline block to a transparent 1080-wide PNG. Returns (path, height)."""
    text = " ".join(text.split())
    if _emoji_font() is None:
        text, quote = strip_emoji(text), strip_emoji(quote)
    weight = "SemiBold" if style == "tiktok_box" else "Bold"
    if style == "white_box":
        text, weight = text.upper(), "Black"
    font = _text_font(font_size, weight)
    emoji_px = int(font_size * 1.05)
    lines = _wrap(text, font, emoji_px, max_width) if text else []
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    pad_x, pad_y, gap = (22, 10, 0) if style in ("tiktok_box", "white_box", "black_box") else (0, 0, 6)

    qfont = _text_font(int(font_size * 0.82), "SemiBold")
    qlines = _wrap(f"“{quote.strip()}”", qfont, int(font_size * 0.8), max_width) if quote.strip() else []
    q_h = sum(qfont.getmetrics()) + 4

    height = len(lines) * (line_h + 2 * pad_y + gap) + (len(qlines) * q_h + 14 if qlines else 0) + 24
    canvas = Image.new("RGBA", (W, max(height, 10)), (0, 0, 0, 0))
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    y = 8
    for line in lines:
        lw = _measure(line, font, emoji_px)
        x = (W - lw) // 2
        if style in ("tiktok_box", "white_box", "black_box"):
            box = (x - pad_x, y, x + lw + pad_x, y + line_h + 2 * pad_y)
            fill = (255, 255, 255, 255) if style != "black_box" else (0, 0, 0, 190)
            ImageDraw.Draw(canvas).rounded_rectangle(box, radius=int(line_h * 0.32), fill=fill)
            color = (0, 0, 0, 255) if style != "black_box" else (255, 255, 255, 255)
            _draw_line(canvas, x, y + pad_y - 2, line, font, emoji_px, color)
            y += line_h + 2 * pad_y - 6  # TikTok's per-line boxes overlap slightly into one shape
        else:  # plain_white: bold white with a soft drop shadow
            _draw_line(shadow_layer, x + 3, y + 3, line, font, emoji_px, (0, 0, 0, 200))
            _draw_line(canvas, x, y, line, font, emoji_px, (255, 255, 255, 255), stroke=2)
            y += line_h + gap
    y += 10
    for q in qlines:
        qw = _measure(q, qfont, int(font_size * 0.8))
        qx = (W - qw) // 2
        _draw_line(shadow_layer, qx + 2, y + 2, q, qfont, int(font_size * 0.8), (0, 0, 0, 230))
        _draw_line(canvas, qx, y, q, qfont, int(font_size * 0.8), (255, 255, 255, 255), stroke=3)
        y += q_h
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(3))
    final = Image.alpha_composite(shadow_layer, canvas)
    bbox = final.getbbox()
    if bbox:
        final = final.crop((0, bbox[1], W, bbox[3]))
    out.parent.mkdir(parents=True, exist_ok=True)
    final.save(out)
    return out, final.height
