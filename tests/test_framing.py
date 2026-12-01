"""Fixes found while rendering a real Lacy practice clip (Twitch footage with a tweet on screen)."""

from __future__ import annotations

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
    style = preset_playbook("irl_streamer").edit_style
    ass = build_ass([TimedWord(0, 0.5, "supercalifragilisticexpialidocious")], style, 2.0, "split", split_top_h=920)
    assert "\\fs" in ass and "Style: Cap,Anton,180" in ass


def test_lacy_presets_match_research():
    pb = preset_playbook("irl_streamer")
    assert pb.edit_style.captions.words_per_chunk == 1 and pb.edit_style.captions.font_size >= 170
    assert pb.alt_edit_style.hook_banner and not pb.alt_edit_style.captions.enabled  # fan pages: headline only


def test_audio_decodes_without_pyav(tmp_path):
    """faster-whisper's PyAV decoder breaks on newer PyAV; we decode with ffmpeg."""
    f = tmp_path / "tone.m4a"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=2", str(f)], check=True)
    a = load_audio(f)
    assert a.dtype == np.float32 and 30_000 < len(a) < 34_000 and float(np.abs(a).max()) > 0.1
