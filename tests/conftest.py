from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from clipper.config import Config
from clipper.media.transcribe import Segment, Transcript, Word
from clipper.schemas import ClipPlan, ClipPlanBatch, Playbook, QAResult, default_playbook

SENTENCES = [
    "Nobody tells you this about money but the rich think differently.",
    "Here is the thing most people get completely wrong about saving.",
    "I lost everything at twenty five and it was the best thing ever.",
    "You do not need more motivation you need a better system today.",
    "The first million is the hardest and nobody talks about why.",
    "So I tried this for thirty days and the results were insane.",
]


def make_video(path: Path, seconds: float = 60, size: str = "1280x720") -> Path:
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={seconds}",
        "-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}",
        "-shortest", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True)
    return path


def make_transcript(seconds: float) -> Transcript:
    words, segs, t, i = [], [], 0.5, 0
    while t < seconds - 3:
        sent = SENTENCES[i % len(SENTENCES)]
        start = t
        for w in sent.split():
            words.append(Word(round(t, 2), round(t + 0.3, 2), w))
            t += 0.38
        segs.append(Segment(round(start, 2), round(t, 2), sent))
        t += 0.6
        i += 1
    return Transcript("en", words, segs)


class FakeLLM:
    """Stands in for Claude: returns schema-valid canned answers and records calls."""

    def __init__(self, ranges=((0.4, 25.0), (26.0, 50.0), (10.0, 30.0)), no_share=()):  # third overlaps -> dropped
        self.calls: list[tuple[str, str]] = []
        self.prompts: list[tuple[str, str]] = []
        self.ranges = ranges
        self.no_share = set(no_share)  # plans returned without a share trigger (the producer must drop them)

    def structured(self, *, agent, account_id, system, content, schema, effort, max_tokens=64000):
        self.calls.append((agent, account_id))
        text = content if isinstance(content, str) else "\n".join(c.get("text", "") for c in content)
        self.prompts.append((system, text))
        self.images = 0 if isinstance(content, str) else sum(1 for c in content if c.get("type") == "image")
        if schema is ClipPlanBatch:
            clips = []
            for k, (s, e) in enumerate(self.ranges):
                clips.append(ClipPlan(
                    start=s, end=e, cold_open_start=s + 8 if k == 0 else 0, cold_open_end=s + 11 if k == 0 else 0,
                    hook_formula="bold_claim", on_screen_hook="Nobody tells you this 😳", quote_line="", sound_captions=[], title=f"Clip {k}",
                    description="watch till the end", hashtags=["money", "#mindset"],
                    why_it_will_retain="payoff at the end", predicted_score=8 - k, experiment="",
                    share_trigger="" if k in self.no_share else "people take sides in the comments",
                    punch_in_times=[2.0, 6.5],
                ))
            return ClipPlanBatch(clips=clips, notes="")
        if schema is QAResult:
            return QAResult(passed=True, issues=[], fix="none")
        if schema is Playbook:
            return default_playbook()
        if schema.__name__ == "VideoBreakdown":
            return schema.model_construct(one_line_summary="fake breakdown")
        raise AssertionError(f"unexpected schema {schema}")


@pytest.fixture
def media_dir(tmp_path) -> Path:
    d = tmp_path / "media"
    d.mkdir()
    video = make_video(d / "episode1.mp4", 60)
    Path(str(video) + ".words.json").write_text(make_transcript(60).to_json())
    return d


@pytest.fixture
def config(tmp_path, media_dir) -> Config:
    def page(pid: str) -> dict:
        return {
            "id": pid, "display_name": pid, "niche": "money",
            "sources": [{"name": "Creator", "url": str(media_dir), "kind": "local_dir",
                         "authorization": "test fixture"}],
            "platforms": [{"platform": "tiktok"}, {"platform": "youtube"}],
            "posts_per_day": 2, "posting_windows": ["00:00-23:59"],
            "min_clip_seconds": 10, "max_clip_seconds": 40,
        }

    return Config.model_validate({
        "settings": {"data_dir": str(tmp_path / "data"), "dry_run": True, "timezone": "UTC",
                     "producer": {"source_videos_per_day": 1}},
        "accounts": [page("page-a"), page("page-b")],
    })
