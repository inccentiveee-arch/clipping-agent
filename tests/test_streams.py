"""Livestream features: hype detection, chat parsing, facecam split, campaign rules, long-VOD pipeline."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from clipper.agents.producer import Producer
from clipper.agents.publisher import Publisher, apply_campaign_rules
from clipper.config import Config
from clipper.media import signals
from clipper.media.probe import probe
from clipper.media.reframe import ReframePlan, _facecam_box, is_facecam
from clipper.media.transcribe import Segment, Transcript, Word
from clipper.orchestrator import Team
from clipper.schemas import ClipPlan, default_playbook
from clipper.store import Store

from .conftest import FakeLLM


# ------------------------------------------------------------------------------ signals
def test_hype_finds_loud_spikes_and_windows_dont_overlap():
    rng = np.random.default_rng(0)
    loud = (-30 + rng.normal(0, 1.0, 3600)).astype(np.float32)  # an hour of steady talking
    for peak in (600, 1800, 3000):
        loud[peak:peak + 6] += 15  # three screams
    hype = signals.build_hype(loud)
    wins = signals.pick_windows(hype, k=5, before=120, after=60)
    peaks = sorted(w.peak for w in wins)
    for true in (600, 1800, 3000):
        assert any(abs(p - true) < 15 for p in peaks), peaks
    for a, b in zip(wins, wins[1:]):
        assert a.end <= b.start
    assert all(w.end - w.start <= 181 for w in wins)
    assert "LOUD" in hype.describe(595, 610)
    assert hype.describe(100, 110) == ""


def test_chat_spike_adds_to_hype():
    loud = np.full(1200, -30.0, dtype=np.float32)
    msgs = [(float(t), "hi") for t in range(0, 1200, 5)]
    msgs += [(900 + i * 0.1, "LMAO KEKW") for i in range(150)]  # chat explodes at 900s
    hype = signals.build_hype(loud, signals.chat_rate(msgs, 1200))
    assert abs(int(np.argmax(hype.score)) - 900) < 20
    assert "chat x" in hype.describe(890, 905)


def test_parse_youtube_and_twitch_chat(tmp_path):
    yt = tmp_path / "chat.live_chat.json"
    yt.write_text("\n".join(json.dumps({"replayChatItemAction": {"videoOffsetTimeMsec": str(ms), "actions": [
        {"addChatItemAction": {"item": {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": "W"}]}}}}}]}})
        for ms in (1000, 2500, 61000)))
    assert signals.parse_chat_file(yt) == [(1.0, "W"), (2.5, "W"), (61.0, "W")]
    tw = tmp_path / "chat.rechat.json"
    tw.write_text(json.dumps({"comments": [{"content_offset_seconds": 12.5, "message": {"body": "KEKW"}}]}))
    assert signals.parse_chat_file(tw) == [(12.5, "KEKW")]


# ------------------------------------------------------------------------------ layout
def test_facecam_detection_and_box_aspect():
    cam = [(0.12, 0.8, 0.06, 0.1, 0.9)] * 20             # small face parked in a corner
    talking_head = [(0.5, 0.4, 0.25, 0.4, 0.9)] * 20     # full-frame face
    assert is_facecam(cam) and not is_facecam(talking_head)
    for top_h in (768, 998):  # 40% and TJR's ~52% facecam panel
        x, y, w, h = _facecam_box(cam, 16 / 9, top_h)
        assert 0 <= x and 0 <= y and x + w <= 1.0001 and y + h <= 1.0001
        assert abs((w * 1920) / (h * 1080) - 1080 / top_h) < 0.02
        plan = ReframePlan("split", cam_box=(x, y, w, h), top_h=top_h)
        (cx, cy, cw, ch), (gx, gy, gw, gh) = plan.split_boxes(1920, 1080)
        assert gh == 1080 and abs(gw / gh - 1080 / (1920 - top_h)) < 0.01 and cw % 2 == 0 and ch % 2 == 0


# ------------------------------------------------------------------------------ campaign rules
def test_campaign_rules_added_to_caption():
    desc, tags = apply_campaign_rules("he did NOT see that coming", ["gaming"], ["Lacy", "#LACY"])
    assert desc.endswith("Lacy") and tags[0] == "LACY"
    desc2, tags2 = apply_campaign_rules("Lacy loses it", ["lacy"], ["Lacy", "#LACY"])
    assert desc2 == "Lacy loses it" and tags2 == ["lacy"]


def test_clip_must_stay_inside_one_window():
    words, segs, t = [], [], 100.0
    while t < 200:
        words.append(Word(t, t + 0.3, "word."))
        t += 0.5
    tr = Transcript("en", words, [Segment(100, 200, "x")])
    acct = Config.model_validate({"accounts": [{
        "id": "p", "display_name": "p", "niche": "n", "platforms": [{"platform": "tiktok"}],
        "sources": [{"name": "s", "url": "/tmp", "kind": "local_dir", "authorization": "ok"}]}]}).accounts[0]
    plan = ClipPlan(start=110, end=140, cold_open_start=0, cold_open_end=0, hook_formula="x", on_screen_hook="x",
                    quote_line="", sound_captions=[], title="t", description="d", hashtags=[], why_it_will_retain="", predicted_score=5,
                    experiment="", punch_in_times=[])
    pb = default_playbook(20, 60)
    assert Producer.validate(plan, tr, 300, pb, acct, [], windows=[(100, 150)])
    assert Producer.validate(plan, tr, 300, pb, acct, [], windows=[(100, 125), (126, 150)]) is None


# ------------------------------------------------------------------------------ long VOD end to end
@pytest.fixture
def vod_config(tmp_path) -> Config:
    vods = tmp_path / "vods"
    vods.mkdir()
    # 4-minute "stream": quiet talking with two loud moments at 80s and 170s.
    vol = "if(between(t,80,84)+between(t,170,174),1.0,0.05)"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=240",
        "-f", "lavfi", "-i", "anoisesrc=d=240:c=pink:a=0.5",
        "-filter_complex", f"[1:a]volume='{vol}':eval=frame[a]", "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(vods / "stream_vod.mp4"),
    ], check=True)
    return Config.model_validate({
        "settings": {"data_dir": str(tmp_path / "data"), "dry_run": True, "timezone": "UTC",
                     "producer": {"long_source_minutes": 1, "hype_windows": 4, "window_before_seconds": 30,
                                  "window_after_seconds": 20, "source_videos_per_day": 1}},
        "accounts": [{
            "id": "lacy-clips", "display_name": "Lacy Clips", "niche": "stream highlights",
            "sources": [{"name": "Lacy", "url": str(vods), "kind": "local_dir", "authorization": "test",
                         "required_in_caption": ["Lacy", "#LACY"],
                         "campaign_rules": "Lacy must be the main focus."}],
            "platforms": [{"platform": "tiktok"}], "posts_per_day": 2, "posting_windows": ["00:00-23:59"],
            "min_clip_seconds": 10, "max_clip_seconds": 40,
        }],
    })


def test_long_vod_windowed_pipeline(vod_config, tmp_path, monkeypatch):
    seen_windows: list[tuple[float, float]] = []

    def fake_transcribe_windows(audio, windows, settings, cache_dir, language=None):
        words, segs = [], []
        for a, b in windows:
            seen_windows.append((a, b))
            t = a + 0.5
            while t < b - 1:
                sent_start = t
                for w in "no way he actually did that bro.".split():
                    words.append(Word(t, t + 0.3, w))
                    t += 0.4
                segs.append(Segment(sent_start, t, "no way he actually did that bro."))
                t += 0.5
        return Transcript("en", words, segs)

    monkeypatch.setattr("clipper.agents.producer.transcribe_windows", fake_transcribe_windows)
    llm = FakeLLM(ranges=((55.0, 78.0), (147.0, 169.0)))
    team = Team(vod_config, store=Store(tmp_path / "data" / "clipper.db"), llm=llm)
    res = team.daily()["lacy-clips"]
    assert not isinstance(res, BaseException), res
    assert res["produce"] == 2 and res["render"] == 2, res

    # Only windows around the two loud moments were transcribed.
    assert seen_windows and all(b - a <= 51 for a, b in seen_windows)
    assert any(a <= 80 <= b for a, b in seen_windows) and any(a <= 170 <= b for a, b in seen_windows)

    # The producer saw stream guidance, LOUD markers and the campaign rules.
    system, prompt = next(p for p in llm.prompts if "WINDOW" in p[1])
    assert "LIVESTREAM VOD" in system
    assert "LOUD +" in prompt and "Lacy must be the main focus" in prompt and "#LACY" in prompt

    st = team.ctx.store
    for c in st.q("SELECT * FROM clips"):
        info = probe(Path(c["render_path"]))
        assert (info.width, info.height) == (1080, 1920)

    st.x("UPDATE posts SET scheduled_for='2000-01-01T00:00:00+00:00'")
    assert Publisher(team.ctx).post_due() >= 1
    caption = next((tmp_path / "data" / "exports").rglob("*.txt")).read_text()
    assert "Lacy" in caption and "#LACY" in caption


# ------------------------------------------------------------------------------ analyst fallback
def test_analyst_falls_back_to_youtube_preview_frames(config, tmp_path, monkeypatch):
    import cv2
    from types import SimpleNamespace

    from clipper.agents.analyst import Analyst

    ok, jpg = cv2.imencode(".jpg", np.full((1920, 1080, 3), 128, np.uint8))
    requested = []

    def refuse(*a, **k):
        raise RuntimeError("Sign in to confirm you're not a bot")

    def fake_get(url, timeout=30):
        requested.append(url)
        return SimpleNamespace(ok=True, content=jpg.tobytes())

    monkeypatch.setattr("clipper.agents.analyst.dl.download", refuse)
    monkeypatch.setattr("clipper.agents.analyst.requests.get", fake_get)
    llm = FakeLLM()
    team = Team(config, store=Store(tmp_path / "data" / "clipper.db"), llm=llm)
    acct = config.accounts[0]
    team.ctx.store.upsert_scouted(acct.id, {"id": "youtube:abc123", "platform": "youtube",
                                            "url": "https://www.youtube.com/shorts/abc123", "title": "t",
                                            "views": 900_000, "outlier": 9.0, "score": 5.0})
    assert Analyst(team.ctx).run(acct, limit=1) == 1
    assert any("oar2" in u for u in requested) and llm.images == 4
    system, prompt = llm.prompts[-1]
    assert "preview frames" in prompt
    row = team.ctx.store.one("SELECT status FROM scouted WHERE id='youtube:abc123'")
    assert row["status"] == "analyzed"
