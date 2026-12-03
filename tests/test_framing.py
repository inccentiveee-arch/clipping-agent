"""Fixes found while rendering a real Lacy practice clip (Twitch footage with a tweet on screen)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipper.config import Source
from clipper.media.captions import TimedWord, build_ass, fit_size
from clipper.media.overlay import _measure, _text_font, _wrap
from clipper.media.reframe import ReframePlan, drop_static_faces, plan_reframe
from clipper.media.probe import MediaInfo
from clipper.media.transcribe import load_audio
from clipper.schemas import preset_playbook


def test_photos_on_screen_are_not_mistaken_for_the_facecam():
    """A tweet with player photos was picked over the streamer's live cam."""
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (180, 320), dtype=np.uint8)
    thumbs, samples = [], []
    for i in range(12):
        frame = base.copy()
        # live cam top-left: pixels change every sample (movement + sensor noise)
        frame[10:60, 20:70] = rng.integers(0, 255, (50, 50), dtype=np.uint8)
        thumbs.append(frame)
        cam = (0.14, 0.19, 0.12, 0.2, 0.9)          # live face
        photo = (0.75, 0.5, 0.06, 0.1, 0.95)        # face in a still image (bigger score, never moves)
        samples.append((i * 0.25, [cam, photo]))
    kept = drop_static_faces(samples, thumbs)
    assert all(len(fs) == 1 and fs[0][0] == 0.14 for _, fs in kept)


def test_configured_facecam_box_and_content_box():
    info = MediaInfo(duration=30, width=1920, height=1080, fps=30, has_audio=True)
    plan = plan_reframe(Path("/nonexistent.mp4"), info, 0, 10, [], force="auto", split_top_h=920,
                        cam_box=(0.09, 0.08, 0.14, 0.21), content_box=(0.59, 0.18, 0.4, 0.66))
    assert plan.mode == "split" and plan.content_box is not None  # no detection needed
    (cx, cy, cw, ch), (gx, gy, gw, gh) = plan.split_boxes(1920, 1080)
    assert abs(cw / ch - 1080 / 920) < 0.02 and abs(gw / gh - 1080 / 1000) < 0.02
    assert gx + gw <= 1920 and gy + gh <= 1080 and cx >= 0 and cy >= 0


def test_facecam_box_config_validation():
    ok = Source(name="Lacy", url="https://www.twitch.tv/lacy", kind="twitch", authorization="x",
                facecam_box=[0.09, 0.08, 0.14, 0.21])
    assert ok.facecam_box[2] == 0.14
    with pytest.raises(ValueError):
        Source(name="Lacy", url="u", kind="twitch", authorization="x", facecam_box=[0.5, 0.5, 1.5])


def test_headline_lines_are_balanced():
    font = _text_font(52, "SemiBold")
    lines = _wrap("Lacy reveals what he's paying Ajerss 😳", font, 55, 760)
    assert len(lines) == 2 and len(lines[-1].split()) >= 2  # no lone word on the last line
    widths = [_measure(l, font, 55) for l in lines]
    assert max(widths) - min(widths) < 200


def test_long_single_word_captions_shrink_to_fit():
    assert fit_size("FERRARI", "Anton", 180) == 180
    assert fit_size("SUPERCALIFRAGILISTICEXPIALIDOCIOUS", "Anton", 180) < 180
    style = preset_playbook("irl_streamer").alt_edit_style  # Lacy's own one-word Anton look
    ass = build_ass([TimedWord(0, 0.5, "supercalifragilisticexpialidocious")], style, 2.0, "split", split_top_h=920)
    assert "\\fs" in ass and "Style: Cap,Anton,180" in ass


def test_lacy_presets_follow_feedback():
    pb = preset_playbook("irl_streamer")
    main, alt = pb.edit_style, pb.alt_edit_style
    # main: small cam (~1/4 of the frame), persistent boxed headline, punchy 2-word captions
    assert main.layout == "stack" and main.split_cam_share <= 0.3
    assert main.hook_banner and main.hook_banner_seconds == 0 and main.hook_banner_style == "tiktok_box"
    assert main.captions.words_per_chunk == 2 and main.captions.highlight_color.upper() == "#FFD600"
    assert not main.hook_banner_emoji  # no non-Apple emoji burned into the video
    # challenger: Lacy's own channel look (one huge word at a time, no headline)
    assert alt.captions.words_per_chunk == 1 and alt.captions.font_size >= 170 and not alt.hook_banner


def test_audio_decodes_without_pyav(tmp_path):
    """faster-whisper's PyAV decoder breaks on newer PyAV; we decode with ffmpeg."""
    f = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=2", str(f)], check=True)
    a = load_audio(f)
    assert a.dtype == np.float32 and 30_000 < len(a) < 34_000 and float(np.abs(a).max()) > 0.1


# ---------------------------------------------------------------- second practice clip (GTA 6 launch)

def test_headline_emoji_use_the_3d_set():
    from clipper.media.overlay import _emoji_img, _fluent_index

    idx = _fluent_index()
    for e in ("😭", "😳", "💀", "🔥"):
        assert e in idx, e
    img = _emoji_img("😭", 64)
    assert img is not None and img.height == 64 and img.mode == "RGBA"


def test_headline_emphasis_markup():
    from clipper.media.overlay import _tokens

    toks = _tokens("Lacy's reaction when *GTA 6* finally dropped 😭")
    assert [w for w, e in toks if e] == ["GTA", "6"]
    assert ("finally", False) in toks and ("😭", False) in toks
    assert _tokens("pays *$500K*") == [("pays", False), ("$500K", True)]


def _yellow_px(path) -> int:
    from PIL import Image

    from clipper.media.overlay import YELLOW

    px = np.asarray(Image.open(path).convert("RGBA")).astype(int)
    return int(((abs(px[..., 0] - YELLOW[0]) < 10) & (abs(px[..., 1] - YELLOW[1]) < 10) & (px[..., 2] < 40)
                & (px[..., 3] > 200)).sum())


def test_headline_is_plain_unless_highlight_is_asked_for(tmp_path):
    from PIL import Image

    from clipper.media.overlay import render_headline

    text = "Lacy's reaction when *GTA 6* finally dropped 😭"
    plain, h = render_headline(text, "tiktok_box", tmp_path / "plain.png", emoji=False)
    assert Image.open(plain).height == h and 80 < h < 400
    assert _yellow_px(plain) == 0  # user: no yellow marker on the headline
    marked, _ = render_headline(text, "tiktok_box", tmp_path / "marked.png", highlight=True)
    assert _yellow_px(marked) > 500


def test_headline_emoji_can_be_dropped_or_come_from_your_own_pack(tmp_path, monkeypatch):
    from PIL import Image

    from clipper.media import overlay

    with_emoji, _ = overlay.render_headline("GTA 6 is out 😭", "tiktok_box", tmp_path / "a.png")
    without, _ = overlay.render_headline("GTA 6 is out 😭", "tiktok_box", tmp_path / "b.png", emoji=False)
    assert Image.open(without).getbbox()[2] < Image.open(with_emoji).getbbox()[2]  # emoji gone -> narrower

    pack = tmp_path / "pack"
    pack.mkdir()
    Image.new("RGBA", (72, 72), (0, 200, 255, 255)).save(pack / "1f62d.png")
    monkeypatch.setenv("CLIPPER_EMOJI_DIR", str(pack))
    overlay._emoji_img.cache_clear()
    img = overlay._emoji_img("😭", 64)
    assert img.size == (64, 64) and img.getpixel((32, 32)) == (0, 200, 255, 255)
    assert overlay._custom_emoji_file("🔥") is None  # not in the pack -> falls back to the bundled set
    overlay._emoji_img.cache_clear()


def test_stack_layout_puts_the_cam_at_the_top_and_fills_with_the_game():
    from clipper.media.reframe import default_stack

    geo = default_stack(0.26)
    cam_y, cam_h, content_y, content_h = geo
    assert cam_y == 0 and content_y == cam_h and content_y + content_h == 1920 and cam_h < 1920 * 0.3
    info = MediaInfo(duration=30, width=1920, height=1080, fps=30, has_audio=True)
    plan = plan_reframe(Path("/nonexistent.mp4"), info, 0, 10, [], force="stack",
                        cam_box=(0.04, 0.04, 0.25, 0.2), stack=geo)
    assert plan.mode == "stack"
    (cx, cy, cw, ch), (gx, gy, gw, gh) = plan.stack_boxes(1920, 1080)
    assert abs(cw / ch - 1080 / cam_h) < 0.02 and abs(gw / gh - 1080 / content_h) < 0.02
    assert gx >= int(0.29 * 1920) - 1 and gx + gw <= 1920  # never shows the facecam twice


def test_content_box_config_validation():
    ok = Source(name="Lacy", url="u", kind="twitch", authorization="x", content_box=[0.3, 0.0, 0.43, 1.0])
    assert ok.content_box[3] == 1.0
    with pytest.raises(ValueError, match="content_box"):
        Source(name="Lacy", url="u", kind="twitch", authorization="x", content_box=[0.3, 0.0, 2.0, 1.0])


def test_big_numbers_are_blown_up():
    style = preset_playbook("irl_streamer").edit_style
    ass = build_ass([TimedWord(0, 0.3, "in"), TimedWord(0.35, 0.6, "10,"), TimedWord(1.0, 1.4, "seconds"),
                     TimedWord(1.4, 1.8, "left.")], style, 3.0, "stack", split_top_h=498)
    lines = [l for l in ass.splitlines() if l.startswith("Dialogue")]
    shown = [re.sub(r"\{[^}]*\}", "", l.split(",", 9)[9]) for l in lines]
    assert shown == ["IN", "10", "SECONDS LEFT", "SECONDS LEFT"]  # "10" stands alone; "10," / "LEFT." lose the dot
    number = lines[1]
    assert f"\\fs{int(style.captions.font_size * 2.3)}" in number and "&H0000D6FF" in number
    assert not any(re.search(r"\\fs\d", l) for l in lines if "SECONDS" in l)  # normal words keep their size


def test_punch_ins_zoom_only_the_cam_panel(tmp_path):
    """Full-frame zooms shifted the cam/game seam under the headline and read as a glitchy, moving frame."""
    from clipper.media.overlay import Overlay
    from clipper.media.reframe import default_stack
    from clipper.media.render import RenderJob, build_command

    info = MediaInfo(duration=30, width=1920, height=1080, fps=30, has_audio=True)
    style = preset_playbook("irl_streamer").edit_style

    def filters(plan, punch=((1.0, 2.0),)):
        job = RenderJob(src=Path("in.mp4"), info=info, pieces=[(1, 3), (5, 9)], reframes=[plan, plan],
                        ass_path=None, out_path=tmp_path / "o.mp4", style=style, punch_windows=list(punch),
                        overlays=[Overlay(tmp_path / "h.png", 180, 0.0, 6.0)])
        cmd = build_command(job)
        assert cmd.count("-loop") == 1
        return cmd[cmd.index("-filter_complex") + 1]

    def stack(geo):
        return plan_reframe(Path("/nonexistent.mp4"), info, 0, 5, [], force="stack",
                            cam_box=(0.04, 0.04, 0.25, 0.2), stack=geo)

    fc = filters(stack(default_stack(0.26)))  # cam at the top, game below: a plain vstack, no background
    assert "vstack=inputs=2" in fc and "boxblur" not in fc and "scale=1080:498" in fc and "scale=1080:1422" in fc
    assert "crop=1080:498:0:0,zoompan" in fc and "s=1080x498" in fc and "overlay=0:0[vz0]" in fc
    assert "s=1080x1920" not in fc and "in/30)" not in fc.split("between")[0]  # no full-frame zoom, no drift
    assert "acompressor" in fc and "loudnorm=I=-14" in fc
    assert "zoompan" not in filters(stack(default_stack(0.26)), punch=())  # no punch-ins: nothing moves

    floating = default_stack(0.26, content_share=0.37, top=350)  # panels over a blurred background
    fc = filters(stack(floating))
    assert "split=3" in fc and f"overlay=0:{floating[0]}" in fc and f"overlay=0:{floating[2]}" in fc
    assert f"crop=1080:{floating[1]}:0:{floating[0]},zoompan" in fc

    fc = filters(ReframePlan(mode="blur_pad"))  # one-panel layouts still zoom the whole frame
    assert "s=1080x1920" in fc
