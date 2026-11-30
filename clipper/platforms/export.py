"""Dry-run / manual target: drop the video and its caption into data/exports/."""

from __future__ import annotations

import shutil
from datetime import datetime
from zoneinfo import ZoneInfo

from .base import PostRequest, PostResult, Stats


class ExportClient:
    def __init__(self, ctx, account, platform: str, when: datetime):
        self.ctx = ctx
        self.account = account
        self.platform = platform
        self.when = when.astimezone(ZoneInfo(ctx.config.tz_for(account)))

    def upload(self, req: PostRequest) -> PostResult:
        folder = self.ctx.path("exports", self.account.id, self.when.strftime("%Y-%m-%d"))
        stem = f"{self.when.strftime('%H%M')}_{self.platform}_{req.video.stem}"
        dest = folder / f"{stem}.mp4"
        shutil.copy2(req.video, dest)
        (folder / f"{stem}.txt").write_text(
            f"POST AT: {self.when.strftime('%Y-%m-%d %H:%M %Z')}\nPLATFORM: {self.platform}\n"
            f"TITLE: {req.title}\n\nCAPTION:\n{req.caption()}\n"
        )
        return PostResult(remote_id=f"export:{dest}", url=str(dest))

    def stats(self, remote_ids: list[str]) -> dict[str, Stats]:
        return {}
