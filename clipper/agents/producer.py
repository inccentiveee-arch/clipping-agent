"""Producer: find the best clip-able moments in authorized long-form videos.

Reads the page's current Playbook (what to hunt for, hook formulas, length,
structure) and the full timestamped transcript of a source video, and asks
Claude for clip plans: exact in/out points, an optional cold-open teaser, the
hook banner text, title, caption and hashtags. Plans are snapped to word
boundaries, length-checked and de-duplicated against clips already cut.

Only sources listed in the page's config (with an authorization note) are ever
clipped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Any

from ..concurrency import heavy_job
from ..config import Account, Source
from ..context import Ctx
from ..llm import text_block
from ..media import download as dl
from ..media.probe import probe
from ..media.transcribe import Transcript, transcribe
from ..schemas import ClipPlan, ClipPlanBatch, Playbook
from ..store import iso, parse_iso, utcnow

log = logging.getLogger(__name__)

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}

SYSTEM = """You are the clip producer on a short-form team. You read the full timestamped transcript of a long-form video from a creator we are authorized to clip, and pick the moments that will perform as standalone vertical clips, following the page's playbook.

What makes a great clip:
- It stands alone: a cold viewer understands it with zero context.
- The first sentence is a hook (per the playbook's hook formulas). If the strongest line comes later, use a cold open: set cold_open_start/cold_open_end to a 1.5-4s teaser *inside* the clip (not at its very start) that is shown first, then the clip plays from `start`.
- One idea, a clear build, and a payoff before the end. End on the payoff or a line that loops back to the opening; never end mid-thought.
- No dead intros ("so, um, yeah"), no ad reads, no inside references.

Rules:
- start/end are seconds in the source transcript. Start on the first word of a sentence; end right after a sentence ends.
- Respect the playbook's target length. Never overlap the already-used ranges listed.
- on_screen_hook: max 8 words, punchy, not just a repeat of the first spoken words; no emojis.
- title: under 80 characters. description: 1-2 lines in the playbook's description style. hashtags: 3-6, no '#'.
- punch_in_times: 2-5 emphasis moments in seconds from the clip start (key words, reveals, reactions).
- hook_formula must name one of the playbook's hook formulas.
- experiment: if the playbook lists experiments, tag roughly the requested share of clips with that experiment's name and follow its instructions for those clips; otherwise "".
- predicted_score: be honest and spread the scores; a 9-10 should be rare.
- Return clips sorted best first. Fewer great clips beat many average ones."""


_dl_locks: dict[str, threading.Lock] = {}
_dl_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _dl_guard:
        return _dl_locks.setdefault(key, threading.Lock())


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)[:80]


def choose_variant(clip_id: str, share: float) -> str:
    h = int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "alt" if h < share else "main"


class Producer:
    name = "producer"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.ps = ctx.settings.producer

    # ---------------------------------------------------------------- sources
    def ingest_sources(self, account: Account) -> int:
        added = 0
        for src in account.sources:
            try:
                for v in self._list_source(src):
                    exists = self.ctx.store.one(
                        "SELECT 1 FROM sources WHERE id=? AND account_id=?", v["id"], account.id
                    )
                    if exists:
                        continue
                    self.ctx.store.x(
                        """INSERT INTO sources(id, account_id, source_name, url, title, duration, published_at,
                           added_at) VALUES (?,?,?,?,?,?,?,?)""",
                        v["id"], account.id, src.name, v["url"], v.get("title"), v.get("duration"),
                        v.get("published_at"), iso(),
                    )
                    added += 1
            except Exception as e:  # noqa: BLE001
                self.ctx.event(self.name, f"listing source {src.name} failed: {e}", account.id, "warn")
        if added:
            self.ctx.event(self.name, f"found {added} new source videos", account.id)
        return added

    def _list_source(self, src: Source) -> list[dict[str, Any]]:
        if src.kind == "local_dir":
            root = Path(src.url).expanduser()
            out = []
            for p in sorted(root.glob("*")):
                if p.suffix.lower() in VIDEO_EXT:
                    sid = "local:" + hashlib.sha1(str(p.resolve()).encode()).hexdigest()[:16]
                    out.append({"id": sid, "url": str(p.resolve()), "title": p.stem, "duration": None,
                                "published_at": None})
            return out
        if src.kind == "video":
            vids = [dl.video_metadata(src.url)]
        else:
            vids = dl.list_videos(src.url, limit=15, youtube_tab="videos")
        keep = []
        for v in vids:
            if v.get("duration") and v["duration"] < src.min_minutes * 60:
                continue
            if v.get("published_at") and parse_iso(v["published_at"]) < utcnow() - timedelta(days=src.max_age_days):
                continue
            keep.append(v)
        return keep

    def source_media(self, row: dict[str, Any]) -> Path:
        """Download (once, shared across pages) and return the local media path."""
        if row["id"].startswith("local:"):
            path = Path(row["url"])
            if not path.exists():
                raise FileNotFoundError(path)
        else:
            key = _safe(row["id"])
            with _lock_for(key):
                cached = self.ctx.store.one(
                    "SELECT media_path FROM sources WHERE id=? AND media_path IS NOT NULL", row["id"])
                if cached and Path(cached["media_path"]).exists():
                    path = Path(cached["media_path"])
                else:
                    path = dl.download(row["url"], self.ctx.path("sources"), max_height=1080, name=key)
        self.ctx.store.x("UPDATE sources SET media_path=? WHERE id=?", str(path), row["id"])
        return path

    def transcript(self, path: Path, account: Account) -> Transcript:
        with heavy_job():
            return transcribe(path, self.ctx.settings.whisper, language=account.language or None)

    # -------------------------------------------------------------- producing
    def run(self, account: Account, clips_needed: int) -> int:
        if clips_needed <= 0:
            return 0
        rows = self.ctx.store.q(
            """SELECT * FROM sources WHERE account_id=? AND status IN ('new','planned')
               ORDER BY status='planned', COALESCE(published_at, added_at) DESC LIMIT ?""",
            account.id, self.ps.source_videos_per_day,
        )
        version, pb = self.ctx.playbook(account)
        planned = 0
        for row in rows:
            if planned >= clips_needed:
                break
            try:
                planned += self.plan_source(account, dict(row), pb, version)
            except Exception as e:  # noqa: BLE001
                self.ctx.store.x("UPDATE sources SET status='failed', error=? WHERE id=? AND account_id=?",
                                 str(e)[:1000], row["id"], account.id)
                self.ctx.event(self.name, f"planning {row['url']} failed: {e}", account.id, "warn")
                if "budget" in str(e).lower():
                    break
        return planned

    def plan_source(self, account: Account, row: dict[str, Any], pb: Playbook, version: int) -> int:
        path = self.source_media(row)
        with heavy_job():
            info = probe(path)
        tr = self.transcript(path, account)
        if not tr.words:
            raise RuntimeError("no speech found in source")
        taken = [(r["start"], r["end"]) for r in self.ctx.store.q(
            "SELECT start, end FROM clips WHERE account_id=? AND source_id=?", account.id, row["id"])]

        playbook_brief = pb.model_dump(exclude={"edit_style", "alt_edit_style", "alt_style_hypothesis",
                                                "alt_style_share", "changes_from_previous"})
        content = [text_block(
            f"PAGE: {account.display_name} | niche: {account.niche} | audience: {account.audience}\n"
            f"Allowed length: {pb.target_min_seconds}-{pb.target_max_seconds}s (hard limits "
            f"{account.min_clip_seconds}-{account.max_clip_seconds}s)\n\n"
            f"PLAYBOOK:\n{json.dumps(playbook_brief, indent=1)}\n\n"
            f"SOURCE: {row.get('title')!r} from {row['source_name']} ({info.duration / 60:.1f} min)\n"
            f"ALREADY-USED RANGES (do not overlap): {json.dumps([[round(a, 1), round(b, 1)] for a, b in taken])}\n\n"
            f"TRANSCRIPT [start-end seconds]:\n{tr.timestamped(max_chars=self.ps.max_transcript_chars)}\n\n"
            f"Return up to {self.ps.plans_per_source} clips."
        )]
        batch = self.ctx.llm.structured(
            agent=self.name, account_id=account.id, system=SYSTEM, content=content, schema=ClipPlanBatch,
            effort=self.ctx.settings.llm.effort_production, max_tokens=32000,
        )
        added = 0
        for plan in batch.clips:
            fixed = self.validate(plan, tr, info.duration, pb, account, taken)
            if not fixed:
                continue
            clip_id = f"{account.id}-{uuid.uuid4().hex[:10]}"
            self.ctx.store.x(
                """INSERT INTO clips(id, account_id, source_id, start, end, plan_json, playbook_version, variant,
                   score, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                clip_id, account.id, row["id"], fixed.start, fixed.end, fixed.model_dump_json(), version,
                choose_variant(clip_id, pb.alt_style_share), fixed.predicted_score, iso(),
            )
            taken.append((fixed.start, fixed.end))
            added += 1
        status = "exhausted" if added < 2 and row["status"] == "planned" else "planned"
        self.ctx.store.x("UPDATE sources SET status=? WHERE id=? AND account_id=?", status, row["id"], account.id)
        self.ctx.event(self.name, f"planned {added} clips from {row.get('title')!r}", account.id)
        return added

    @staticmethod
    def validate(plan: ClipPlan, tr: Transcript, duration: float, pb: Playbook, account: Account,
                 taken: list[tuple[float, float]]) -> ClipPlan | None:
        p = plan.model_copy(deep=True)
        s = tr.snap_start(max(0.0, p.start))
        e = tr.snap_end(min(duration, p.end))
        if e - s > account.max_clip_seconds:
            e = tr.snap_end(s + account.max_clip_seconds - 2, tolerance=2.0)
            e = min(e, s + account.max_clip_seconds)
        if e - s < max(account.min_clip_seconds, pb.target_min_seconds * 0.7) or e > duration + 0.5:
            return None
        for a, b in taken:
            if max(0.0, min(e, b) - max(s, a)) > 0.3 * (e - s):
                return None
        p.start, p.end = round(s, 3), round(min(e, duration), 3)

        if p.cold_open_end > p.cold_open_start:
            cs = tr.snap_start(p.cold_open_start)
            ce = tr.snap_end(p.cold_open_end, tolerance=0.6)
            ok = (p.start + 2.0 <= cs < ce <= p.end) and 1.0 <= ce - cs <= 5.0
            p.cold_open_start, p.cold_open_end = (round(cs, 3), round(ce, 3)) if ok else (0.0, 0.0)
        else:
            p.cold_open_start, p.cold_open_end = 0.0, 0.0

        length = p.end - p.start
        p.punch_in_times = sorted({round(t, 2) for t in p.punch_in_times if 0.5 < t < length - 0.5})[:6]
        p.hashtags = [h.lstrip("#").replace(" ", "") for h in p.hashtags if h.strip()][:6]
        p.predicted_score = int(min(max(p.predicted_score, 1), 10))
        p.on_screen_hook = " ".join(p.on_screen_hook.split()[:10])
        p.title = p.title[:95]
        return p
