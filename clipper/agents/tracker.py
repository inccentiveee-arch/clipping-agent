"""Tracker: pull real performance for our posts and feed it back to the strategist.

Snapshots at ~2h, 24h, 72h and 7 days after posting. Retention comes from
YouTube Analytics (average % viewed) and Instagram insights (average watch
time) where available; TikTok's API exposes counts only.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import defaultdict
from typing import Any

from ..context import Ctx
from ..store import iso, parse_iso, utcnow

log = logging.getLogger(__name__)

CHECKPOINTS_H = [2, 24, 72, 168]


class Tracker:
    name = "tracker"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def due_posts(self) -> list[dict[str, Any]]:
        rows = self.ctx.store.q(
            """SELECT p.*, (SELECT COUNT(*) FROM metrics m WHERE m.post_id=p.id) AS n_snap
               FROM posts p WHERE p.status='posted' AND p.remote_id IS NOT NULL AND p.posted_at IS NOT NULL"""
        )
        now = utcnow()
        due = []
        for r in rows:
            hours = (now - parse_iso(r["posted_at"])).total_seconds() / 3600
            passed = sum(1 for c in CHECKPOINTS_H if hours >= c)
            if passed > r["n_snap"] and hours < CHECKPOINTS_H[-1] + 48:
                d = dict(r)
                d["hours"] = hours
                due.append(d)
        return due

    def run(self) -> int:
        from ..platforms import get_client
        from ..platforms.base import NotConfigured

        due = self.due_posts()
        groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for p in due:
            groups[(p["account_id"], p["platform"])].append(p)
        captured = 0
        for (account_id, platform), posts in groups.items():
            try:
                account = self.ctx.config.account(account_id)
                target = next(t for t in account.platforms if t.platform == platform)
                client = get_client(self.ctx, account, target)
                stats = client.stats([p["remote_id"] for p in posts])
            except (KeyError, StopIteration, NotConfigured) as e:
                log.debug("skip stats %s/%s: %s", account_id, platform, e)
                continue
            except Exception as e:  # noqa: BLE001
                self.ctx.event(self.name, f"{platform} stats failed: {e}", account_id, "warn")
                continue
            for p in posts:
                s = stats.get(p["remote_id"])
                if not s:
                    continue
                self.ctx.store.x(
                    """INSERT INTO metrics(post_id, captured_at, hours_since_post, views, likes, comments, shares,
                       avg_view_pct, avg_watch_seconds, extra_json) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    p["id"], iso(), round(p["hours"], 2), s.views, s.likes, s.comments, s.shares,
                    s.avg_view_pct, s.avg_watch_seconds, json.dumps(s.extra),
                )
                captured += 1
        if captured:
            self.ctx.event(self.name, f"captured {captured} metric snapshots")
        return captured

    def performance_table(self, account_id: str, limit: int = 80) -> list[dict[str, Any]]:
        """One row per post with its best-known numbers, for the strategist."""
        rows = self.ctx.store.q(
            """SELECT p.id, p.platform, p.posted_at, c.plan_json, c.variant, c.start, c.end, c.playbook_version
               FROM posts p JOIN clips c ON c.id=p.clip_id
               WHERE p.account_id=? AND p.status='posted' ORDER BY p.posted_at DESC LIMIT ?""",
            account_id, limit,
        )
        out = []
        for r in rows:
            snaps = self.ctx.store.q(
                "SELECT * FROM metrics WHERE post_id=? ORDER BY hours_since_post", r["id"]
            )
            if not snaps:
                continue
            latest = snaps[-1]
            at24 = next((s for s in snaps if s["hours_since_post"] >= 20), None)
            plan = json.loads(r["plan_json"])
            out.append({
                "platform": r["platform"],
                "posted_at": r["posted_at"],
                "age_h": round(latest["hours_since_post"]),
                "views": latest["views"],
                "views_24h": at24["views"] if at24 else None,
                "likes": latest["likes"],
                "comments": latest["comments"],
                "shares": latest["shares"],
                "avg_view_pct": latest["avg_view_pct"],
                "avg_watch_s": latest["avg_watch_seconds"],
                "length_s": round((plan.get("end", 0) - plan.get("start", 0))
                                  + max(0.0, plan.get("cold_open_end", 0) - plan.get("cold_open_start", 0)), 1),
                "edit_variant": r["variant"],
                "playbook_v": r["playbook_version"],
                "hook_formula": plan.get("hook_formula"),
                "on_screen_hook": plan.get("on_screen_hook"),
                "title": plan.get("title"),
                "experiment": plan.get("experiment"),
                "cold_open": plan.get("cold_open_end", 0) > plan.get("cold_open_start", 0),
            })
        by_platform: dict[str, list[int]] = defaultdict(list)
        for o in out:
            if o["views"] is not None:
                by_platform[o["platform"]].append(o["views"])
        for o in out:
            vals = by_platform.get(o["platform"]) or []
            med = statistics.median(vals) if vals else 0
            o["rel"] = round(o["views"] / med, 2) if med and o["views"] is not None else None
        return out
