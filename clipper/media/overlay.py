"""Headline overlays rendered as PNG (Pillow): TikTok's own font in TikTok-style boxes.

Styles (docs/style-research.md):
  tiktok_box    white rounded box per line, heavy black text, soft drop shadow (TikTok's native text look)
  bold_outline  heavy white text with a thick black outline
  plain_white   bold white text, soft shadow, no box ("same age btw.")
  black_box     white text on a translucent black box
  white_box     heavy all-caps black text on white
With highlight=True, words wrapped in *asterisks* get a yellow marker (boxed styles) or turn yellow.
An optional quote line ("I blew all of the accounts") sits under the headline.

Emoji: viewers expect the iPhone (Apple) set, but Apple's artwork isn't licensed for commercial use, so by
default headlines carry no emoji and the emoji goes in the post title/caption, where each viewer's phone
draws its own. A pack you hold the rights to can be used instead: point CLIPPER_EMOJI_DIR at a folder of PNGs
named by codepoint (1f62d.png, 1f62d-fe0f.png or emoji_u1f62d.png). Fallbacks: Microsoft's Fluent 3D set
(assets/emoji, MIT), then Noto. libass can't draw color emoji, which is why headlines aren't ASS subtitles.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..config import ASSETS_DIR, FONTS_DIR

W = 1080
EMOJI_DIR = ASSETS_DIR / "emoji"
EMOJI_FONT_CANDIDATES = [
    FONTS_DIR / "NotoColorEmoji.ttf",
    Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"),
    Path("/usr/share/fonts/noto/NotoColorEmoji.ttf"),
]
EMOJI_RE = re.compile(
    "(?:[\U0001F000-\U0001FAFF☀-➿⬀-⯿⌀-⏿〰〽㊗㊙]"
    "[️‍\U0001F3FB-\U0001F3FF\U000E0020-\U000E007F]*"
    "(?:‍[\U0001F000-\U0001FAFF☀-➿][️]?)*)+"
)
YELLOW = (255, 214, 0, 255)
BOXED = ("tiktok_box", "white_box", "black_box")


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


@lru_cache(maxsize=1)
def _fluent_index() -> dict[str, str]:
    try:
        return json.loads((EMOJI_DIR / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def has_emoji_support() -> bool:
    return bool(_fluent_index()) or _emoji_font() is not None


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


def _custom_emoji_file(seq: str) -> Path | None:
    """PNG for `seq` in the pack at CLIPPER_EMOJI_DIR (files named by codepoint), if one is configured."""
    root = os.environ.get("CLIPPER_EMOJI_DIR", "").strip()
    if not root or not Path(root).is_dir():
        return None
    full = [f"{ord(c):x}" for c in seq]
    bare = [c for c in full if c != "fe0f"]
    for cps in (full, bare):
        for name in ("-".join(cps), "_".join(cps), "emoji_u" + "_".join(cps)):
            f = Path(root) / f"{name}.png"
            if f.exists():
                return f
    return None


def _fit_emoji(path: Path, px: int) -> Image.Image:
    img = Image.open(path).convert("RGBA")
    bbox = img.getbbox()
    img = img.crop(bbox) if bbox else img
    scale = px / img.height
    return img.resize((max(1, int(img.width * scale)), px), Image.LANCZOS)


@lru_cache(maxsize=128)
def _emoji_img(seq: str, px: int) -> Image.Image | None:
    custom = _custom_emoji_file(seq)
    if custom:
        return _fit_emoji(custom, px)
    idx = _fluent_index()
    name = idx.get(seq) or idx.get(seq.replace("️", "")) or idx.get(seq + "️")
    if name and (EMOJI_DIR / name).exists():
        return _fit_emoji(EMOJI_DIR / name, px)
    ef = _emoji_font()
    if ef is None:
        return None
    probe = Image.new("RGBA", (140 * max(1, len(seq)), 140), (0, 0, 0, 0))
    ImageDraw.Draw(probe).text((0, 0), seq, font=ef, embedded_color=True)
    bbox = probe.getbbox()
    if not bbox:
        return None
    img = probe.crop(bbox)
    scale = px / img.height
    return img.resize((max(1, int(img.width * scale)), px), Image.LANCZOS)


def _measure(text: str, font: ImageFont.FreeTypeFont, emoji_px: int) -> int:
    width = 0
    for run, is_emoji in _runs(text.replace("*", "")):
        if is_emoji:
            img = _emoji_img(run, emoji_px)
            width += (img.width if img else 0) + 6
        else:
            width += int(font.getlength(run))
    return width


# ------------------------------------------------------------------ words with *emphasis*
Token = tuple[str, bool]  # (word, emphasised)


def _tokens(text: str) -> list[Token]:
    out: list[Token] = []
    emph = False
    for raw in text.split():
        starts, ends = raw.startswith("*"), raw.endswith("*") and len(raw) > 1
        word = raw.strip("*")
        if starts:
            emph = True
        if word:
            out.append((word, emph))
        if ends or (starts and raw.count("*") >= 2):
            emph = False
    return out


def _line_text(line: list[Token]) -> str:
    return " ".join(w for w, _ in line)


def _wrap_tokens(tokens: list[Token], font, emoji_px: int, max_w: int) -> list[list[Token]]:
    lines: list[list[Token]] = []
    cur: list[Token] = []
    for t in tokens:
        if cur and _measure(_line_text(cur + [t]), font, emoji_px) > max_w:
            lines.append(cur)
            cur = [t]
        else:
            cur.append(t)
    if cur:
        lines.append(cur)
    lines = lines[:4]
    n = len(lines)
    if n < 2 or len(tokens) > 16:
        return lines
    from itertools import combinations

    best, best_key = lines, None
    for cuts in combinations(range(1, len(tokens)), n - 1):
        bounds = (0, *cuts, len(tokens))
        cand = [tokens[a:b] for a, b in zip(bounds, bounds[1:])]
        widths = [_measure(_line_text(c), font, emoji_px) for c in cand]
        if max(widths) > max_w:
            continue
        key = (max(widths) - min(widths), -widths[0])  # most even; ties: longer top line
        if best_key is None or key < best_key:
            best, best_key = cand, key
    return best


def _wrap(text: str, font: ImageFont.FreeTypeFont, emoji_px: int, max_w: int) -> list[str]:
    return [_line_text(l) for l in _wrap_tokens(_tokens(text), font, emoji_px, max_w)]


def _draw_text(canvas: Image.Image, x: int, y: int, text: str, font, emoji_px: int, fill, stroke: int = 0) -> int:
    """Draw text (with emoji) at x,y; returns the x after it."""
    d = ImageDraw.Draw(canvas)
    ascent, descent = font.getmetrics()
    for run, is_emoji in _runs(text):
        if is_emoji:
            img = _emoji_img(run, emoji_px)
            if img:
                canvas.alpha_composite(img, (x + 3, y + max(0, (ascent + descent - emoji_px) // 2 - 2)))
                x += img.width + 6
        else:
            d.text((x, y), run, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
            x += int(font.getlength(run))
    return x


def _draw_line(canvas: Image.Image, x: int, y: int, line: list[Token], font, emoji_px: int, style: str) -> None:
    space = int(font.getlength(" "))
    ascent, descent = font.getmetrics()
    d = ImageDraw.Draw(canvas)
    i = 0
    while i < len(line):
        word, emph = line[i]
        if emph and style in BOXED:
            j = i
            while j < len(line) and line[j][1]:
                j += 1
            run = " ".join(w for w, _ in line[i:j])
            rw = _measure(run, font, emoji_px)
            d.rounded_rectangle((x - 8, y + 4, x + rw + 8, y + ascent + descent - 2), radius=10, fill=YELLOW)
            x = _draw_text(canvas, x, y, run, font, emoji_px, (0, 0, 0, 255)) + space
            i = j
            continue
        if style in BOXED:
            color = (255, 255, 255, 255) if style == "black_box" else (0, 0, 0, 255)
            x = _draw_text(canvas, x, y, word, font, emoji_px, color) + space
        else:
            stroke = 7 if style == "bold_outline" else 2
            color = YELLOW if emph else (255, 255, 255, 255)
            x = _draw_text(canvas, x, y, word, font, emoji_px, color, stroke=stroke) + space
        i += 1


def strip_emoji(text: str) -> str:
    return EMOJI_RE.sub("", text).strip()


def render_headline(text: str, style: str, out: Path, quote: str = "", font_size: int = 60,
                    max_width: int = 860, emoji: bool = True, highlight: bool = False) -> tuple[Path, int]:
    """Render the headline block to a transparent 1080-wide PNG. Returns (path, height).

    emoji=False drops emoji from the burned-in text; highlight=False renders *marked* words like the rest."""
    if not highlight:
        text, quote = text.replace("*", ""), quote.replace("*", "")
    if not (emoji and has_emoji_support()):
        text, quote = strip_emoji(text), strip_emoji(quote)
    text = " ".join(text.split())
    weight = {"tiktok_box": "ExtraBold", "bold_outline": "Black", "white_box": "Black"}.get(style, "Bold")
    if style == "white_box":
        text = text.upper()
    font = _text_font(font_size, weight)
    emoji_px = int(font_size * 1.12)
    lines = _wrap_tokens(_tokens(text), font, emoji_px, max_width) if text else []
    ascent, descent = font.getmetrics()
    line_h = ascent + descent
    pad_x, pad_y = (26, 12) if style in BOXED else (0, 0)
    step = line_h + 2 * pad_y - 8 if style in BOXED else line_h + 4

    qfont = _text_font(int(font_size * 0.8), "Bold")
    qtokens = _tokens(f"“{quote.strip()}”") if quote.strip() else []
    qlines = _wrap_tokens(qtokens, qfont, int(font_size * 0.8), max_width) if qtokens else []
    q_h = sum(qfont.getmetrics()) + 4

    height = len(lines) * step + 2 * pad_y + (len(qlines) * q_h + 18 if qlines else 0) + 40
    canvas = Image.new("RGBA", (W, max(height, 10)), (0, 0, 0, 0))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    y = 12
    for line in lines:
        lw = _measure(_line_text(line), font, emoji_px)
        x = (W - lw) // 2
        if style in BOXED:
            box = (x - pad_x, y, x + lw + pad_x, y + line_h + 2 * pad_y)
            fill = (0, 0, 0, 200) if style == "black_box" else (255, 255, 255, 255)
            sd.rounded_rectangle((box[0], box[1] + 6, box[2], box[3] + 6), radius=int(line_h * 0.3),
                                 fill=(0, 0, 0, 110))
            ImageDraw.Draw(canvas).rounded_rectangle(box, radius=int(line_h * 0.3), fill=fill)
            _draw_line(canvas, x, y + pad_y - 3, line, font, emoji_px, style)
        else:
            _draw_line(shadow, x + 3, y + 4, [(w, False) for w, _ in line], font, emoji_px, "plain_white")
            _draw_line(canvas, x, y, line, font, emoji_px, style)
        y += step
    y += pad_y + 12
    for q in qlines:
        qw = _measure(_line_text(q), qfont, int(font_size * 0.8))
        qx = (W - qw) // 2
        _draw_line(shadow, qx + 2, y + 2, q, qfont, int(font_size * 0.8), "plain_white")
        _draw_line(canvas, qx, y, q, qfont, int(font_size * 0.8), "bold_outline")
        y += q_h
    shadow = shadow.filter(ImageFilter.GaussianBlur(6))
    final = Image.alpha_composite(shadow, canvas)
    bbox = final.getbbox()
    if bbox:
        final = final.crop((0, bbox[1], W, bbox[3]))
    out.parent.mkdir(parents=True, exist_ok=True)
    final.save(out)
    return out, final.height
