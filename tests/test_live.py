"""Chat radar, Twitch helpers, layout switches and the live (recording VOD) pipeline."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from clipper.config import Config
from clipper.media import chatradar, twitch
from clipper.media.captions import Region, TimedWord, build_ass
from clipper.media.probe import MediaInfo
from clipper.media.reframe import ReframePlan, default_stack, scene_kinds, scene_runs
from clipper.media.transcribe import Segment, Transcript, Word
from clipper.schemas import preset_playbook
from clipper.store import Store

from .conftest import FakeLLM, make_video


# ------------------------------------------------------------------------------ chat radar
def test_chat_lines_are_normalized_and_classified():
    assert chatradar.normalize("@bob LMAOOOOO \u034f") == "lmaoo"
    assert chatradar.normalize("UR A DIRTY SCAMMER\u034f") == chatradar.normalize("ur a dirty scammer")
    assert chatradar.reaction_of("KEKW") == "funny"
    assert chatradar.reaction_of("💀💀💀") == "funny"
    assert chatradar.reaction_of("???") == "shock"
    assert chatradar.reaction_of("WWWW") == "W"
    assert chatradar.reaction_of("L L L") == "L"
    assert chatradar.reaction_of("CLIP IT") == "clip" or chatradar.reaction_of("!clip") == "clip"
    assert chatradar.reaction_of("what game is this") is None


def _chat(spikes: dict[int, tuple[str, float]], length: int, base: float = 0.5):
    """Synthetic chat: `base` msgs/s of small talk, and for each spike second a 15 s flood of `line`."""
    msgs, speed = [], np.full(length, base, dtype=np.float32)
    for t in np.arange(0, length, 1 / base):
        msgs.append(twitch.ChatMsg(float(t), "u", "what game is this"))
    for at, (line, rate) in spikes.items():
        speed[at:at + 15] = rate
        for k in range(int(15 * rate)):
            msgs.append(twitch.ChatMsg(at + k / rate, f"v{k}", line + ("\u034f" if k % 2 else "")))
    msgs.sort(key=lambda m: m.t)
    return msgs, speed


def test_radar_finds_what_chat_reacts_to():
    msgs, speed = _chat({1800: ("KEKW LACY GOT COOKED", 8.0), 3000: ("???", 4.0)}, 3600)
    clips = [{"vod": "1", "offset": 2400.0, "duration": 30.0, "views": 50_000, "title": "lacy W"}]
    moments = chatradar.find_moments(msgs, speed, clips, k=6)
    assert 1795 <= moments[0].peak <= 1820 and moments[0].kind == "funny" and moments[0].speed > 6
    assert moments[0].top_lines[0][0] == "kekw lacy got cooked"  # the spam, with the dodge character removed
    assert moments[0].event < moments[0].peak  # chat lags the moment
    assert any(2990 <= m.peak <= 3020 and m.kind == "shock" for m in moments)
    assert any(2400 <= m.peak <= 2440 and m.clips for m in moments)  # community clip alone marks a moment
    assert moments[0].describe().startswith("chat x16.0 speed, mostly funny")  # 8 msgs/s vs a 0.5 msgs/s normal
    assert chatradar.find_moments(*_chat({}, 3600), k=6) == []  # steady chat: nothing to clip


def test_chat_context_line():
    msgs, _ = _chat({100: ("W LACY", 5.0)}, 300)
    line = chatradar.chat_context(msgs, 95, 120)
    assert line.startswith("chat (") and "W" in line and '"w lacy"' in line


# ------------------------------------------------------------------------------ twitch helpers
def test_twitch_url_helpers_and_playlists():
    assert twitch.vod_id_of("https://www.twitch.tv/videos/2946439768") == "2946439768"
    assert twitch.vod_id_of("https://www.twitch.tv/lacy") is None
    assert twitch.login_of("https://www.twitch.tv/Lacy/videos") == "lacy"
    assert twitch.login_of("https://www.twitch.tv/videos/2946439768") is None

    master = ("#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080\nhttps://x/chunked/index.m3u8\n"
              "#EXT-X-STREAM-INF:BANDWIDTH=1000000,RESOLUTION=640x360\nhttps://x/360p30/index.m3u8\n"
              "#EXT-X-STREAM-INF:BANDWIDTH=160000,CODECS=\"mp4a\"\nhttps://x/audio_only/index.m3u8\n")
    assert twitch.pick_variant(master, 1080).endswith("chunked/index.m3u8")
    assert twitch.pick_variant(master, 480).endswith("360p30/index.m3u8")
    media = "#EXTM3U\n#EXTINF:10.000,\n0.ts\n#EXTINF:10.000,\n1-muted.ts\n#EXTINF:4.5,\n2.ts\n#EXT-X-ENDLIST\n"
    segs = twitch.parse_media_playlist(media, "https://x/360p30/index.m3u8")
    assert segs == [("https://x/360p30/0.ts", 0.0, 10.0), ("https://x/360p30/1-muted.ts", 10.0, 10.0),
                    ("https://x/360p30/2.ts", 20.0, 4.5)]

    assert twitch.page_density([0, 1, 2]) is None
    assert twitch.page_density([float(t) for t in range(0, 60, 2)]) == pytest.approx(0.5)
    rate = twitch.ChatSample([], [(10.0, 1.0), (30.0, 3.0)], 0.0, 40.0).rate_per_second(60)
    assert rate[20] == pytest.approx(2.0) and rate[50] == 0.0


# ------------------------------------------------------------------------------ layout switches
def test_scene_runs_follow_the_streamers_scene_switch():
    cam = (0.73, 0.0, 0.27, 0.27)
    desk = [(0.86, 0.15, 0.05, 0.1, 0.9), (0.5, 0.5, 0.1, 0.2, 0.9)]  # Lacy in his overlay + a guest on screen
    full = [(0.52, 0.55, 0.21, 0.4, 0.9)]                             # one big face: full-screen camera
    samples = [(t * 0.5, desk if t < 20 else ([] if t == 25 else full)) for t in range(40)]
    kinds = scene_kinds(samples, cam)
    assert kinds[0] == "desk" and kinds[30] == "full" and kinds[25] is None
    runs = scene_runs([t for t, _ in samples], kinds, 20.0)
    assert runs == [(0.0, 10.0, "desk"), (10.0, 20.0, "full")]
    # a one-second blip (a hand over the face) is not a layout change
    kinds2 = ["desk"] * 20 + ["full"] * 2 + ["desk"] * 18
    assert scene_runs([t * 0.5 for t in range(40)], kinds2, 20.0) == [(0.0, 20.0, "desk")]
    # a nearby hard cut wins over the sample grid
    assert scene_runs([t * 0.5 for t in range(40)], kinds, 20.0, cuts=[9.3])[0][1] == 9.3


def test_captions_and_headline_follow_each_layout(tmp_path):
    from clipper.agents.editor import place_text
    from clipper.media.render import RenderJob, build_command

    style = preset_playbook("irl_streamer").edit_style
    geo = default_stack(style.split_cam_share)
    stack = ReframePlan(mode="stack", cam_box=(0.73, 0.0, 0.27, 0.27), stack=geo)
    face = ReframePlan(mode="face_crop", face_bottom=0.75)
    info = MediaInfo(duration=60, width=1920, height=1080, fps=30, has_audio=True)
    pieces = [(0.0, 4.0), (10.0, 13.0), (20.0, 26.0)]  # desk, desk, full camera
    overlays, regions = place_text(tmp_path / "h.png", 150, style, [stack, stack, face], pieces, info, 13.0)
    assert [(o.start, o.end) for o in overlays] == [(0.0, 7.0), (7.0, 13.0)]
    assert overlays[0].y == geo[2] - 40 and overlays[1].y == 250  # on the seam, then under the app's top bar
    assert [(r.start, r.end, r.mode) for r in regions] == [(0.0, 7.0, "stack"), (7.0, 13.0, "face_crop")]
    assert regions[1].y > 0.75 * 1920  # under the chin, not across the face

    words = [TimedWord(t, t + 0.4, w) for t, w in [(5.5, "one"), (6.2, "two"), (7.1, "three"), (7.6, "four")]]
    ass = build_ass(words, style, 13.0, "stack", regions=regions)
    pages = {re.sub(r"\{[^}]*\}", "", l.split(",,")[-1]): int(re.search(r"\\pos\(\d+,(\d+)\)", l).group(1))
             for l in ass.splitlines() if l.startswith("Dialogue: 1")}
    assert set(pages) == {"ONE TWO", "THREE FOUR"}  # pages are split at the layout change
    assert pages["ONE TWO"] != pages["THREE FOUR"] == regions[1].y
    two_end = [l for l in ass.splitlines() if l.startswith("Dialogue: 1") and "{\\c&H0000D6FF" in l and "TWO" in l]
    assert two_end and two_end[-1].split(",")[2] <= "0:00:07.00"  # a caption page never runs into the next layout

    # punch-ins: the cam panel in the desk part, the whole frame in the full-camera part
    job = RenderJob(src=Path("in.mp4"), info=info, pieces=pieces, reframes=[stack, stack, face], ass_path=None,
                    out_path=tmp_path / "o.mp4", style=style, punch_windows=[(1.0, 2.0), (8.0, 9.5)])
    fc = build_command(job)[build_command(job).index("-filter_complex") + 1]
    assert f"crop=1080:{geo[1]}:0:0,zoompan" in fc and "between(in/30,1.00,2.00)" in fc
    assert "s=1080x1920" in fc and "between(in/30,8.00,9.50)" in fc


# ------------------------------------------------------------------------------ live pipeline
@pytest.fixture
def live_config(tmp_path) -> Config:
    return Config.model_validate({
        "settings": {"data_dir": str(tmp_path / "data"), "dry_run": True, "timezone": "UTC",
                     "producer": {"hype_windows": 4, "chat_window_before_seconds": 30,
                                  "chat_window_after_seconds": 20}},
        "accounts": [{
            "id": "lacy-clips", "display_name": "Lacy Clips", "niche": "stream highlights",
            "sources": [{"name": "Lacy", "url": "https://www.twitch.tv/lacy", "kind": "twitch",
                         "authorization": "test"}],
            "platforms": [{"platform": "tiktok"}], "posts_per_day": 2, "posting_windows": ["00:00-23:59"],
            "min_clip_seconds": 10, "max_clip_seconds": 40,
        }],
    })


def test_live_stream_is_clipped_from_chat_while_it_records(live_config, tmp_path, monkeypatch):
    from clipper.agents.editor import Editor
    from clipper.agents.producer import Producer
    from clipper.orchestrator import Team

    state = {"length": 600.0}
    chat_calls: list[tuple[float, float]] = []
    msgs, _ = _chat({300: ("KEKW", 6.0), 585: ("NO WAY ???", 6.0)}, 1200)

    def fake_channel(login, vods=5):
        vod = twitch.Vod("123", "stream", "2026-12-03T00:00:00Z", state["length"], 0, "RECORDING")
        return twitch.Channel(login, "1", {"title": "stream", "vod": vod}, [vod])

    def fake_vod_chat(vod_id, start, end, step=8.0, workers=6):
        chat_calls.append((start, end))
        dens = [(t + 4.0, 6.0 if (300 <= t < 315 or 585 <= t < 600) else 0.5) for t in np.arange(start, end, 8.0)]
        return twitch.ChatSample([m for m in msgs if start <= m.t <= end], dens, start, end)

    def fake_section(vod_id, start, end, out, max_height=1080, segments=None):
        out.parent.mkdir(parents=True, exist_ok=True)
        return make_video(out, end - start), start

    def fake_transcribe(path, settings, language=None, cache=None):
        n = float(probe_duration(path))
        words, segs, t = [], [], 0.5
        while t < n - 2:
            s0 = t
            for w in "no way he actually said that to me bro.".split():
                words.append(Word(t, t + 0.3, w))
                t += 0.4
            segs.append(Segment(s0, t, "no way he actually said that to me bro."))
            t += 0.4
        return Transcript("en", words, segs)

    from clipper.media.probe import probe

    def probe_duration(p):
        return probe(Path(p)).duration

    monkeypatch.setattr(twitch, "channel", fake_channel)
    monkeypatch.setattr(twitch, "vod_chat", fake_vod_chat)
    monkeypatch.setattr(twitch, "vod_clips", lambda login, vod_id=None, period="LAST_WEEK": [])
    monkeypatch.setattr(twitch, "vod_segments", lambda vod_id, max_height=1080: [])
    monkeypatch.setattr(twitch, "download_vod_section", fake_section)
    monkeypatch.setattr("clipper.agents.producer.transcribe", fake_transcribe)

    llm = FakeLLM(ranges=((273.0, 296.0), (298.0, 320.0)), no_share={1})
    team = Team(live_config, store=Store(tmp_path / "data" / "clipper.db"), llm=llm)
    acct = live_config.accounts[0]

    # 10 minutes into the stream: the KEKW flood at 5:00 is clipped; the one at 9:45 is too close to the live
    # edge (its aftermath isn't recorded yet).
    assert Producer(team.ctx).live_tick(acct) == 1  # the second plan had no share trigger
    system, prompt = llm.prompts[-1]
    assert "LIVE right now" in system and "Twitch stream" in system
    assert re.search(r"CHAT PEAK at 3[01]\ds", prompt) and "{chat x" in prompt and "funny x" in prompt
    src = team.ctx.store.one("SELECT * FROM sources")
    assert src["id"] == "twitch:v123" and src["status"] == "planned"
    assert chat_calls == [(0.0, 600.0)]

    # 20 minutes in: only the new chat is read, and the 9:45 moment is clipped now.
    state["length"] = 1200.0
    llm.ranges = ((558.0, 582.0),)
    assert Producer(team.ctx).live_tick(acct) == 1
    assert chat_calls[-1] == (584.0, 1200.0)
    assert team.ctx.store.one("SELECT status FROM sources")["status"] == "planned"  # still recording

    # Clips render from sections downloaded straight from the VOD.
    assert Editor(team.ctx).run(acct, 2) == 2
    for c in team.ctx.store.q("SELECT * FROM clips"):
        info = probe(Path(c["render_path"]))
        assert (info.width, info.height) == (1080, 1920)
