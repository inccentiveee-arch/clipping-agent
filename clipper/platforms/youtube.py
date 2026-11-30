"""YouTube Shorts via the YouTube Data API v3 (upload + stats) and YouTube Analytics (retention).

Setup (once): create an OAuth client (Desktop app) in Google Cloud, enable
"YouTube Data API v3" and "YouTube Analytics API", set GOOGLE_CLIENT_SECRETS to
the downloaded JSON, then run `clipper auth youtube --account <page>` and sign
in with that page's Google account.

Note: videos uploaded by an API project that hasn't passed Google's audit are
locked to private. Request the audit for public uploads, and note each upload
costs ~1,600 of the default 10,000 daily quota units per project.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from pathlib import Path

from .base import NotConfigured, PermanentPostError, PostRequest, PostResult, Stats

log = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def authorize(cred_path: Path, port: int = 8765) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    secrets = os.environ.get("GOOGLE_CLIENT_SECRETS")
    if not secrets or not Path(secrets).exists():
        raise NotConfigured("set GOOGLE_CLIENT_SECRETS to your OAuth client JSON (Desktop app type)")
    flow = InstalledAppFlow.from_client_secrets_file(secrets, SCOPES)
    print(f"Open the URL below and sign in with this page's Google account.\n"
          f"(On a remote server, first run: ssh -L {port}:localhost:{port} <server>)")
    creds = flow.run_local_server(host="localhost", port=port, open_browser=False, prompt="consent")
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    cred_path.write_text(creds.to_json())
    print(f"saved {cred_path}")


class YouTubeClient:
    platform = "youtube"

    def __init__(self, ctx, account, target):
        self.ctx, self.account, self.target = ctx, account, target
        self.cred_path = ctx.credentials_file(account.id, "youtube")
        if not self.cred_path.exists():
            raise NotConfigured(f"run `clipper auth youtube --account {account.id}`")
        self._yt = None
        self._yta = None

    def _creds(self):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        creds = Credentials.from_authorized_user_file(str(self.cred_path), SCOPES)
        if not creds.valid:
            if creds.refresh_token:
                creds.refresh(Request())
                self.cred_path.write_text(creds.to_json())
            else:
                raise NotConfigured(f"YouTube token expired; re-run `clipper auth youtube --account {self.account.id}`")
        return creds

    def _services(self):
        from googleapiclient.discovery import build

        if self._yt is None:
            creds = self._creds()
            self._yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
            self._yta = build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)
        return self._yt, self._yta

    def upload(self, req: PostRequest) -> PostResult:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload

        yt, _ = self._services()
        title = req.title.strip()[:100]
        if "#shorts" not in title.lower() and len(title) <= 92:
            title = f"{title} #shorts"
        body = {
            "snippet": {
                "title": title,
                "description": req.caption(4900),
                "tags": [h.lstrip("#") for h in req.hashtags][:15],
                "categoryId": self.target.youtube_category_id,
            },
            "status": {"privacyStatus": self.target.youtube_privacy, "selfDeclaredMadeForKids": False},
        }
        media = MediaFileUpload(str(req.video), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
        try:
            request = yt.videos().insert(part="snippet,status", body=body, media_body=media)
            response = None
            while response is None:
                _, response = request.next_chunk(num_retries=3)
        except HttpError as e:
            if e.resp.status in (400, 401) or b"uploadLimitExceeded" in (e.content or b""):
                raise PermanentPostError(f"YouTube rejected upload: {e}") from e
            raise
        vid = response["id"]
        return PostResult(remote_id=vid, url=f"https://www.youtube.com/shorts/{vid}")

    def stats(self, remote_ids: list[str]) -> dict[str, Stats]:
        yt, yta = self._services()
        out: dict[str, Stats] = {}
        for i in range(0, len(remote_ids), 50):
            chunk = remote_ids[i:i + 50]
            resp = yt.videos().list(part="statistics", id=",".join(chunk)).execute()
            for it in resp.get("items", []):
                st = it.get("statistics", {})
                out[it["id"]] = Stats(
                    views=int(st.get("viewCount", 0)),
                    likes=int(st["likeCount"]) if "likeCount" in st else None,
                    comments=int(st["commentCount"]) if "commentCount" in st else None,
                )
            try:  # retention; Analytics lags 1-2 days, so early snapshots may be empty
                rep = yta.reports().query(
                    ids="channel==MINE",
                    startDate=(date.today() - timedelta(days=90)).isoformat(),
                    endDate=date.today().isoformat(),
                    metrics="views,averageViewPercentage,averageViewDuration,shares",
                    dimensions="video",
                    filters="video==" + ",".join(chunk),
                ).execute()
                for row in rep.get("rows", []) or []:
                    vid, _views, pct, dur, shares = row
                    if vid in out:
                        out[vid].avg_view_pct = float(pct)
                        out[vid].avg_watch_seconds = float(dur)
                        out[vid].shares = int(shares)
            except Exception as e:  # noqa: BLE001
                log.debug("YouTube Analytics query failed: %s", e)
        return out
