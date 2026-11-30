"""Analyst: break down *why* a scouted clip performed.

Measures what can be measured locally (cut rate, speech pace, time to first
word, dead air, length), transcribes it, grabs frames weighted toward the first
3 seconds, then has Claude explain the hook, the retention mechanics, and the
editing system with concrete numbers our editors can copy.

Retention graphs for other people's videos aren't public. The analyst infers
retention from structure plus engagement ratios and says how confident it is;
our own posts get real retention numbers from the tracker.
"""

from __future__ import annotations

import json
import logging
import shutil
from typing import Any

import requests

from ..concurrency import heavy_job
from ..config import Account
from ..context import Ctx
from ..llm import image_block, text_block
from ..media import download as dl
from ..media.probe import detect_cuts, grab_frames, probe
from ..media.transcribe import transcribe
from ..schemas import VideoBreakdown
from ..store import iso, utcnow

log = logging.getLogger(__name__)

SYSTEM = """You are the lead analyst on a short-form clipping team that runs several TikTok / YouTube Shorts / Instagram Reels clip pages.

You receive one clip that is outperforming its own page's average (an "outlier"), with its stats, locally measured editing metrics, a timestamped transcript, and frames (dense in the first 3 seconds, then spread across the video).

Your job: explain precisely why it held attention and got distributed, so our editors can reproduce the *mechanics* on different source material. Do not suggest re-uploading or copying this clip; we only clip creators who authorized us.

Rules:
- Be concrete and measurable. "Hook lands at 1.2s with a bold claim in 6 words", "2 words per caption chunk, white Poppins-like heavy sans, yellow active word, centered at ~60% height", "cut every 1.8s". Not "engaging hook".
- Ground claims in the evidence provided (transcript timestamps, frames, metrics). If something can't be seen in the frames, say "unknown" rather than inventing it.
- Retention: we can't see the retention graph. Infer from structure (open loops, payoff timing, length vs. payoff, loopable ending) and engagement ratios (likes/views above ~5% and comments/views above ~0.2% are strong for short-form). State your reasoning.
- replicable_lessons are instructions to an editor, imperative and specific, ordered by impact.
- clip_selection_signal describes what kind of moment inside a long podcast/stream/video we should hunt for to make a clip like this.
- Colors as hex. Times in seconds from the start of the clip."""


def _rate(a: int | None, b: int | None) -> float | None:
    return round(a / b, 5) if a is not None and b else None


class Analyst:
    name = "analyst"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def run(self, account: Account, limit: int | None = None) -> int:
        limit = limit if limit is not None else self.ctx.settings.scout.analyze_per_day
        rows = self.ctx.store.q(
            "SELECT * FROM scouted WHERE account_id=? AND status='new' ORDER BY score DESC LIMIT ?",
            account.id, limit,
        )
        done = 0
        for row in rows:
            try:
                self.analyze(account, dict(row))
                done += 1
            except Exception as e:  # noqa: BLE001
                self.ctx.store.x(
                    "UPDATE scouted SET status='failed', error=? WHERE id=? AND account_id=?",
                    str(e)[:1000], row["id"], account.id,
                )
                self.ctx.event(self.name, f"failed on {row['url']}: {e}", account.id, "warn")
                if "budget" in str(e).lower():
                    break
        if rows:
            self.ctx.event(self.name, f"analyzed {done}/{len(rows)} videos", account.id)
        return done

    def analyze(self, account: Account, row: dict[str, Any]) -> VideoBreakdown:
        # Pages in overlapping niches often scout the same clip; reuse a recent breakdown.
        prior = self.ctx.store.one(
            "SELECT metrics_json, breakdown_json FROM breakdowns WHERE video_id=? ORDER BY id DESC LIMIT 1", row["id"]
        )
        if prior:
            self._save(account, row, json.loads(prior["metrics_json"]), json.loads(prior["breakdown_json"]))
            return VideoBreakdown.model_validate_json(prior["breakdown_json"])

        work = self.ctx.path("scout_media", row["id"].replace(":", "_"))
        try:
            stats = {
                "views": row.get("views"),
                "likes": row.get("likes"),
                "comments": row.get("comments"),
                "like_rate": _rate(row.get("likes"), row.get("views")),
                "comment_rate": _rate(row.get("comments"), row.get("views")),
                "page_median_views": row.get("channel_median_views"),
                "outlier_multiple": row.get("outlier"),
                "page_followers": row.get("channel_followers"),
            }
            try:
                metrics, transcript, labeled = self._measure(row, work)
                metrics.update(stats)
                note = "FRAMES follow, each labeled with its timestamp."
            except Exception as e:  # noqa: BLE001
                labeled = self._preview_frames(row, work)
                if not labeled:
                    raise
                # YouTube often refuses downloads from server IPs; its public preview frames still show the edit.
                log.info("analyzing %s from preview frames (download failed: %s)", row["id"], str(e)[:120])
                metrics, transcript = {"duration_s": row.get("duration"), **stats}, ""
                note = ("Only YouTube's preview frames were available (the opening frame and the 25/50/75% marks); "
                        "no audio, transcript or cut data. Judge the visual system from the frames; mark spoken "
                        "hook and pacing fields as inferred from the title and on-screen text.")

            content: list[dict[str, Any]] = [text_block(
                f"PAGE WE'RE LEARNING FOR: {account.display_name} | niche: {account.niche} | audience: {account.audience}\n\n"
                f"CLIP: {row.get('title')!r} by {row.get('channel')} on {row.get('platform')}\n"
                f"Description: {(row.get('description') or '')[:600]!r}\n\n"
                f"MEASURED METRICS:\n{json.dumps(metrics, indent=1)}\n\n"
                f"TRANSCRIPT (seconds):\n{transcript or '(not available)'}\n\n{note}"
            )]
            for label, f in labeled:
                content += [text_block(label), image_block(f)]
            content.append(text_block("Produce the breakdown."))

            bd = self.ctx.llm.structured(
                agent=self.name, account_id=account.id, system=SYSTEM, content=content,
                schema=VideoBreakdown, effort=self.ctx.settings.llm.effort_analysis, max_tokens=32000,
            )
            self._save(account, row, metrics, bd.model_dump())
            return bd
        finally:
            if not self.ctx.settings.keep_competitor_media:
                shutil.rmtree(work, ignore_errors=True)

    def _measure(self, row: dict[str, Any], work) -> tuple[dict[str, Any], str, list[tuple[str, Any]]]:
        """Download the clip and measure pacing, speech and frames."""
        path = dl.download(row["url"], work, max_height=720, name="video")
        with heavy_job():
            info = probe(path)
            cuts = detect_cuts(path, 0, info.duration)
            tr = transcribe(path, self.ctx.settings.whisper, cache=work / "words.json")
            d = info.duration
            times = [0.0, 0.5, 1.0, 1.7, 2.5] + [3 + (d - 4) * k / 6 for k in range(7) if d > 5]
            frames = grab_frames(path, [t for t in times if t < d - 0.05], work / "frames", width=480)
        metrics = {
            "duration_s": round(d, 2),
            "source_resolution": f"{info.width}x{info.height}",
            "hard_cuts": len(cuts),
            "cuts_per_minute": round(len(cuts) / d * 60, 1) if d else 0,
            "avg_shot_s": round(d / (len(cuts) + 1), 2) if d else 0,
            "words_per_second": round(tr.words_per_second(), 2),
            "first_word_at_s": tr.first_word_time(),
            "longest_pause_s": round(tr.longest_pause(), 2),
            "first_3s_transcript": tr.text_between(0, 3.0),
            "last_3s_transcript": tr.text_between(max(0, d - 3), d),
        }
        labeled = [(f"t={float(f.stem.split('_')[-1]):.1f}s", f) for f in frames]
        return metrics, tr.timestamped(max_chars=20000) or "(no speech detected)", labeled

    @staticmethod
    def _preview_frames(row: dict[str, Any], work) -> list[tuple[str, Any]]:
        """YouTube's public preview frames: opening frame + full-res frames at 25/50/75% of the video."""
        if row.get("platform") != "youtube" or ":" not in row["id"]:
            return []
        vid = row["id"].split(":", 1)[1]
        work.mkdir(parents=True, exist_ok=True)
        out = []
        for name, label in (("frame0", "opening frame (t=0)"), ("oar1", "25% through"), ("oar2", "50% through"),
                            ("oar3", "75% through")):
            try:
                r = requests.get(f"https://i.ytimg.com/vi/{vid}/{name}.jpg", timeout=30)
            except requests.RequestException:
                continue
            if r.ok and r.content:
                f = work / f"{name}.jpg"
                f.write_bytes(r.content)
                out.append((label, f))
        return out

    def _save(self, account: Account, row: dict[str, Any], metrics: dict, breakdown: dict) -> None:
        self.ctx.store.x(
            "INSERT INTO breakdowns(account_id, video_id, created_at, metrics_json, breakdown_json) VALUES (?,?,?,?,?)",
            account.id, row["id"], iso(utcnow()), json.dumps(metrics), json.dumps(breakdown),
        )
        self.ctx.store.x("UPDATE scouted SET status='analyzed' WHERE id=? AND account_id=?", row["id"], account.id)
