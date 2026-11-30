"""Publisher: schedule rendered clips into each page's posting windows and post them.

Slots are deterministic per page and day (spread evenly across the posting
windows with a small fixed jitter), so re-running the scheduler never
double-books. Each slot posts the best rendered clip to every enabled platform
of that page. Due posts for all pages go out concurrently.

In dry-run mode (the default), or when a page/platform has no credentials yet,
clips are exported to data/exports/<page>/<date>/ with their caption, ready to
post by hand.
"""

from __future__ import annotations

import logging
import random
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from ..concurrency import run_per_account
from ..config import Account
from ..context import Ctx
from ..platforms import get_client
from ..platforms.base import NotConfigured, PermanentPostError, PostRequest
from ..platforms.export import ExportClient
from ..schemas import ClipPlan
from ..store import iso, parse_iso, utcnow

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 4


def apply_campaign_rules(description: str, hashtags: list[str], required: list[str]) -> tuple[str, list[str]]:
    """Make sure every required string (e.g. "Lacy", "#LACY", "@lacy") is in the caption.

    Hashtags go into the tag list; anything else is appended to the description if missing.
    """
    tags = [h.lstrip("#") for h in hashtags]
    desc = description.strip()
    for req in required:
        req = req.strip()
        if not req:
            continue
        if req.startswith("#"):
            if req[1:].lower() not in {t.lower() for t in tags}:
                tags.insert(0, req[1:])
        elif req.lower() not in desc.lower():
            desc = f"{desc} {req}".strip()
    return desc, list(dict.fromkeys(tags))


def slot_times(account: Account, day: date, tz: str) -> list[datetime]:
    """N posting times (UTC) for `day`, spread across the page's windows."""
    zone = ZoneInfo(tz)
    windows = []
    for w in account.posting_windows:
        a, b = w.split("-")
        ta, tb = time.fromisoformat(a), time.fromisoformat(b)
        start = datetime.combine(day, ta, zone)
        end = datetime.combine(day, tb, zone)
        if end <= start:
            end += timedelta(days=1)
        windows.append((start, end))
    total = sum((b - a).total_seconds() for a, b in windows)
    n = account.posts_per_day
    if n <= 0 or total <= 0:
        return []
    rng = random.Random(f"{account.id}:{day.isoformat()}")
    out = []
    for k in range(n):
        target = total * (k + 0.5) / n
        for a, b in windows:
            span = (b - a).total_seconds()
            if target <= span:
                jitter = rng.uniform(-0.25, 0.25) * min(span, total / n)
                t = a + timedelta(seconds=min(max(target + jitter, 0), span))
                out.append(t.replace(second=0, microsecond=0).astimezone(timezone.utc))
                break
            target -= span
    return sorted(out)


class Publisher:
    name = "publisher"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    # --------------------------------------------------------------- schedule
    def schedule(self, account: Account, days: int = 2) -> int:
        tz = self.ctx.config.tz_for(account)
        today = datetime.now(ZoneInfo(tz)).date()
        targets = [t for t in account.platforms if t.enabled]
        if not targets:
            return 0
        booked = 0
        now = utcnow()
        for d in range(days):
            for slot in slot_times(account, today + timedelta(days=d), tz):
                if slot < now + timedelta(minutes=10):
                    continue
                if self.ctx.store.one("SELECT 1 FROM posts WHERE account_id=? AND scheduled_for=?",
                                      account.id, iso(slot)):
                    continue
                clip = self.ctx.store.one(
                    "SELECT id FROM clips WHERE account_id=? AND status='rendered' ORDER BY score DESC, created_at LIMIT 1",
                    account.id,
                )
                if not clip:
                    return booked
                with self.ctx.store.tx() as c:
                    for t in targets:
                        c.execute(
                            "INSERT INTO posts(clip_id, account_id, platform, scheduled_for) VALUES (?,?,?,?)",
                            (clip["id"], account.id, t.platform, iso(slot)),
                        )
                    c.execute("UPDATE clips SET status='scheduled' WHERE id=?", (clip["id"],))
                booked += 1
        if booked:
            self.ctx.event(self.name, f"scheduled {booked} clips", account.id)
        return booked

    def queue_depth(self, account: Account) -> int:
        """Clips rendered or scheduled but not yet posted."""
        r = self.ctx.store.one(
            "SELECT COUNT(*) n FROM clips WHERE account_id=? AND status IN ('rendered','scheduled')", account.id
        )
        return int(r["n"])

    # ------------------------------------------------------------------- post
    def post_due(self) -> int:
        due = self.ctx.store.q(
            "SELECT * FROM posts WHERE status='scheduled' AND scheduled_for <= ? ORDER BY scheduled_for", iso()
        )
        if not due:
            return 0
        by_account: dict[str, list[dict]] = {}
        for p in due:
            by_account.setdefault(p["account_id"], []).append(dict(p))
        accounts = [a for a in self.ctx.config.active_accounts() if a.id in by_account]
        results = run_per_account(
            accounts, lambda a: self._post_account(a, by_account[a.id]),
            self.ctx.settings.max_parallel_accounts, "post",
        )
        return sum(v for v in results.values() if isinstance(v, int))

    def _post_account(self, account: Account, posts: list[dict]) -> int:
        ok = 0
        for p in posts:
            if self._post_one(account, p):
                ok += 1
        return ok

    def _post_one(self, account: Account, p: dict) -> bool:
        claimed = self.ctx.store.x("UPDATE posts SET status='posting' WHERE id=? AND status='scheduled'", p["id"])
        if not claimed:
            return False
        clip = self.ctx.store.one("SELECT * FROM clips WHERE id=?", p["clip_id"])
        plan = ClipPlan.model_validate_json(clip["plan_json"])
        src_row = self.ctx.store.one("SELECT source_name FROM sources WHERE id=? AND account_id=?",
                                     clip["source_id"], account.id)
        src = account.source_named(src_row["source_name"]) if src_row else None
        description, tags = apply_campaign_rules(
            plan.description, plan.hashtags + [h.lstrip("#") for h in account.always_hashtags],
            src.required_in_caption if src else [],
        )
        req = PostRequest(video=Path(clip["render_path"]), title=plan.title, description=description,
                          hashtags=tags)
        target = next((t for t in account.platforms if t.platform == p["platform"]), None)
        try:
            if self.ctx.settings.dry_run or target is None:
                client = ExportClient(self.ctx, account, p["platform"], parse_iso(p["scheduled_for"]))
            else:
                try:
                    client = get_client(self.ctx, account, target)
                except NotConfigured as e:
                    self.ctx.event(self.name, f"{p['platform']} not connected ({e}); exporting instead",
                                   account.id, "warn")
                    client = ExportClient(self.ctx, account, p["platform"], parse_iso(p["scheduled_for"]))
            res = client.upload(req)
            status = "exported" if isinstance(client, ExportClient) else "posted"
            self.ctx.store.x(
                "UPDATE posts SET status=?, remote_id=?, remote_url=?, posted_at=?, attempts=attempts+1, error=NULL "
                "WHERE id=?",
                status, res.remote_id, res.url, iso(), p["id"],
            )
            self.ctx.store.x("UPDATE clips SET status='posted' WHERE id=?", p["clip_id"])
            self.ctx.event(self.name, f"{status} {p['clip_id']} to {p['platform']}: {res.url}", account.id)
            return True
        except Exception as e:  # noqa: BLE001
            attempts = p["attempts"] + 1
            permanent = isinstance(e, PermanentPostError) or attempts >= MAX_ATTEMPTS
            retry_at = utcnow() + timedelta(minutes=15 * attempts)
            self.ctx.store.x(
                "UPDATE posts SET status=?, attempts=?, error=?, scheduled_for=? WHERE id=?",
                "failed" if permanent else "scheduled", attempts, str(e)[:1000],
                p["scheduled_for"] if permanent else iso(retry_at), p["id"],
            )
            self.ctx.event(self.name, f"{p['platform']} post of {p['clip_id']} failed (attempt {attempts}): {e}",
                           account.id, "error" if permanent else "warn")
            return False
