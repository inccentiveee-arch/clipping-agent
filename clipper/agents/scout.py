"""Scout: find short-form clips that are overperforming in each page's niche.

Signals:
  * Competitor clip pages (TikTok / YouTube Shorts profiles): we list their
    recent posts and score each against that page's own median. A clip doing
    10x the page median is an *outlier*, which says more about the content than
    raw views do.
  * YouTube Data API search (optional, needs YOUTUBE_API_KEY): top Shorts for the
    page's niche keywords in the lookback window, scored the same way against
    their channel's recent median.
"""

from __future__ import annotations

import logging
import math
import os
import re
import statistics
from datetime import timedelta
from typing import Any

from ..config import Account
from ..context import Ctx
from ..media import download as dl
from ..store import iso, parse_iso, utcnow

log = logging.getLogger(__name__)


def _age_days(published: str | None) -> float | None:
    if not published:
        return None
    return max(0.0, (utcnow() - parse_iso(published)).total_seconds() / 86400)


def score_video(views: int, outlier: float, age_days: float | None) -> float:
    recency = 1.0 / (1.0 + (age_days if age_days is not None else 10.0) / 14.0)
    return round(math.log10(max(views, 10)) * min(max(outlier, 0.1), 25.0) ** 0.6 * recency, 4)


def _iso_duration(s: str) -> float:
    m = re.fullmatch(r"P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", s or "")
    if not m:
        return 0.0
    d, h, mi, se = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mi * 60 + se


class Scout:
    name = "scout"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.s = ctx.settings.scout

    # ------------------------------------------------------------------ public
    def run(self, account: Account) -> int:
        found: list[dict[str, Any]] = []
        for url in account.competitor_accounts:
            try:
                found += self.from_profile(url)
            except Exception as e:  # noqa: BLE001 - one bad profile shouldn't stop the scout
                self.ctx.event(self.name, f"profile {url} failed: {e}", account.id, "warn")
        if os.environ.get("YOUTUBE_API_KEY") and account.niche_keywords:
            try:
                found += self.from_youtube_search(account)
            except Exception as e:  # noqa: BLE001
                self.ctx.event(self.name, f"YouTube search failed: {e}", account.id, "warn")

        keep = self.filter_and_rank(found)
        new = sum(1 for v in keep if self.ctx.store.upsert_scouted(account.id, v))
        self.ctx.event(self.name, f"scanned {len(found)} videos, {len(keep)} qualify, {new} new", account.id)
        return new

    def filter_and_rank(self, videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for v in videos:
            views = v.get("views") or 0
            if views < self.s.min_views:
                continue
            if v.get("duration") and v["duration"] > self.s.max_duration_seconds:
                continue
            age = _age_days(v.get("published_at"))
            if age is not None and age > self.s.lookback_days * 4:
                continue
            if (v.get("outlier") or 0) < self.s.min_outlier:
                continue
            v["score"] = score_video(views, v.get("outlier") or 1.0, age)
            if v["id"] not in seen or seen[v["id"]]["score"] < v["score"]:
                seen[v["id"]] = v
        return sorted(seen.values(), key=lambda x: x["score"], reverse=True)[: self.s.max_candidates]

    # ----------------------------------------------------------------- sources
    def from_profile(self, url: str) -> list[dict[str, Any]]:
        vids = dl.list_videos(url, limit=self.s.per_competitor_videos, youtube_tab="shorts")
        views = [v["views"] for v in vids if v.get("views")]
        if len(views) < 3:
            return []
        median = statistics.median(views)
        for v in vids:
            v["channel_median_views"] = median
            v["outlier"] = round((v.get("views") or 0) / max(median, 1), 2)
        return vids

    def from_youtube_search(self, account: Account) -> list[dict[str, Any]]:
        from googleapiclient.discovery import build

        yt = build("youtube", "v3", developerKey=os.environ["YOUTUBE_API_KEY"], cache_discovery=False)
        after = iso(utcnow() - timedelta(days=self.s.lookback_days)).replace("+00:00", "Z")
        ids: list[str] = []
        for kw in account.niche_keywords[:6]:  # search.list is 100 quota units per call
            resp = yt.search().list(
                q=kw, part="id", type="video", videoDuration="short", order="viewCount",
                publishedAfter=after, maxResults=25, relevanceLanguage=account.language,
            ).execute()
            ids += [it["id"]["videoId"] for it in resp.get("items", []) if it.get("id", {}).get("videoId")]
        ids = list(dict.fromkeys(ids))
        videos = self._yt_videos(yt, ids)
        medians = self._yt_channel_medians(yt, {v["channel_id"] for v in videos})
        for v in videos:
            med = medians.get(v["channel_id"]) or 0
            v["channel_median_views"] = med
            v["outlier"] = round(v["views"] / med, 2) if med else 1.0
        return videos

    def _yt_videos(self, yt, ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for i in range(0, len(ids), 50):
            resp = yt.videos().list(part="snippet,statistics,contentDetails", id=",".join(ids[i:i + 50])).execute()
            for it in resp.get("items", []):
                st, sn = it.get("statistics", {}), it["snippet"]
                out.append({
                    "id": f"youtube:{it['id']}",
                    "platform": "youtube",
                    "url": f"https://www.youtube.com/shorts/{it['id']}",
                    "channel": sn.get("channelTitle"),
                    "channel_id": sn.get("channelId"),
                    "title": sn.get("title", ""),
                    "description": sn.get("description", ""),
                    "published_at": sn.get("publishedAt"),
                    "duration": _iso_duration(it.get("contentDetails", {}).get("duration", "")),
                    "views": int(st.get("viewCount", 0)),
                    "likes": int(st.get("likeCount", 0)) if "likeCount" in st else None,
                    "comments": int(st.get("commentCount", 0)) if "commentCount" in st else None,
                })
        return out

    def _yt_channel_medians(self, yt, channel_ids: set[str]) -> dict[str, float]:
        """Median views of each channel's ~25 latest uploads (~3 quota units per channel)."""
        medians: dict[str, float] = {}
        ids = [c for c in channel_ids if c]
        for i in range(0, len(ids), 50):
            resp = yt.channels().list(part="contentDetails", id=",".join(ids[i:i + 50])).execute()
            for ch in resp.get("items", []):
                uploads = ch["contentDetails"]["relatedPlaylists"]["uploads"]
                try:
                    pl = yt.playlistItems().list(part="contentDetails", playlistId=uploads, maxResults=25).execute()
                    vids = [x["contentDetails"]["videoId"] for x in pl.get("items", [])]
                    stats = yt.videos().list(part="statistics", id=",".join(vids)).execute() if vids else {}
                    views = [int(x["statistics"].get("viewCount", 0)) for x in stats.get("items", [])]
                    if views:
                        medians[ch["id"]] = float(statistics.median(views))
                except Exception as e:  # noqa: BLE001
                    log.debug("median for %s failed: %s", ch["id"], e)
        return medians
