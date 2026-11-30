"""TikTok via the official Content Posting API (Direct Post) and Display API (stats).

Setup (once): create an app at developers.tiktok.com with the Content Posting API
(Direct Post enabled) and Login Kit, scopes user.info.basic, video.publish,
video.list. Put TIKTOK_CLIENT_KEY / TIKTOK_CLIENT_SECRET / TIKTOK_REDIRECT_URI in
.env, then run `clipper auth tiktok --account <page>`.

Until TikTok audits your app, posts can only be SELF_ONLY (private); set
tiktok_privacy_level accordingly in config. TikTok's API returns counts, not
retention.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import time
import urllib.parse
from pathlib import Path

import requests

from .base import NotConfigured, PermanentPostError, PostRequest, PostResult, Stats

log = logging.getLogger(__name__)

API = "https://open.tiktokapis.com"
AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
SCOPES = "user.info.basic,video.publish,video.list"
MB = 1024 * 1024
PERMANENT_CODES = {
    "unaudited_client_can_only_post_to_private_accounts",
    "privacy_level_option_mismatch",
    "invalid_params",
    "url_ownership_unverified",
    "scope_not_authorized",
}


def _app() -> tuple[str, str, str]:
    key, secret = os.environ.get("TIKTOK_CLIENT_KEY"), os.environ.get("TIKTOK_CLIENT_SECRET")
    redirect = os.environ.get("TIKTOK_REDIRECT_URI")
    if not (key and secret and redirect):
        raise NotConfigured("set TIKTOK_CLIENT_KEY, TIKTOK_CLIENT_SECRET and TIKTOK_REDIRECT_URI in .env")
    return key, secret, redirect


def _save_token(path: Path, tok: dict) -> None:
    tok["obtained_at"] = int(time.time())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tok))


def authorize(cred_path: Path) -> None:
    key, secret, redirect = _app()
    state = secrets.token_urlsafe(12)
    url = AUTH_URL + "?" + urllib.parse.urlencode(
        {"client_key": key, "scope": SCOPES, "response_type": "code", "redirect_uri": redirect, "state": state}
    )
    print("1) Open this URL, log in as this page's TikTok account and approve:\n\n" + url)
    print("\n2) You'll be redirected to your redirect URI. Paste the full URL you land on here:")
    landed = input("> ").strip()
    q = urllib.parse.parse_qs(urllib.parse.urlparse(landed).query)
    if q.get("state", [""])[0] != state:
        raise RuntimeError("state mismatch; start again")
    code = q.get("code", [""])[0]
    r = requests.post(f"{API}/v2/oauth/token/", data={
        "client_key": key, "client_secret": secret, "code": code,
        "grant_type": "authorization_code", "redirect_uri": redirect,
    }, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
    tok = r.json()
    if "access_token" not in tok:
        raise RuntimeError(f"token exchange failed: {tok}")
    _save_token(cred_path, tok)
    print(f"saved {cred_path}")


class TikTokClient:
    platform = "tiktok"

    def __init__(self, ctx, account, target):
        self.ctx, self.account, self.target = ctx, account, target
        self.cred_path = ctx.credentials_file(account.id, "tiktok")
        if not self.cred_path.exists():
            raise NotConfigured(f"run `clipper auth tiktok --account {account.id}`")
        self.s = requests.Session()

    # -------------------------------------------------------------- auth
    def _token(self) -> str:
        tok = json.loads(self.cred_path.read_text())
        if time.time() > tok.get("obtained_at", 0) + int(tok.get("expires_in", 0)) - 600:
            key, secret, _ = _app()
            r = self.s.post(f"{API}/v2/oauth/token/", data={
                "client_key": key, "client_secret": secret, "grant_type": "refresh_token",
                "refresh_token": tok["refresh_token"],
            }, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=30)
            new = r.json()
            if "access_token" not in new:
                raise NotConfigured(f"TikTok refresh failed ({new}); re-run `clipper auth tiktok --account {self.account.id}`")
            _save_token(self.cred_path, new)
            tok = new
        return tok["access_token"]

    def _call(self, path: str, body: dict, params: dict | None = None) -> dict:
        r = self.s.post(f"{API}{path}", params=params, json=body, timeout=60, headers={
            "Authorization": f"Bearer {self._token()}", "Content-Type": "application/json; charset=UTF-8"})
        try:
            data = r.json()
        except ValueError:
            r.raise_for_status()
            raise
        err = data.get("error", {})
        if err.get("code") not in (None, "ok"):
            msg = f"TikTok {path}: {err.get('code')} {err.get('message')} (log_id {err.get('log_id')})"
            if err.get("code") in PERMANENT_CODES:
                raise PermanentPostError(msg)
            raise RuntimeError(msg)
        return data.get("data", {})

    # ------------------------------------------------------------ upload
    def upload(self, req: PostRequest) -> PostResult:
        creator = self._call("/v2/post/publish/creator_info/query/", {})
        options = creator.get("privacy_level_options") or ["SELF_ONLY"]
        privacy = self.target.tiktok_privacy_level if self.target.tiktok_privacy_level in options else (
            "SELF_ONLY" if "SELF_ONLY" in options else options[0])
        size = req.video.stat().st_size
        if size <= 64 * MB:
            chunk, count = size, 1
        else:
            chunk = 10 * MB
            count = size // chunk  # TikTok: remainder rides on the last chunk
        init = self._call("/v2/post/publish/video/init/", {
            "post_info": {
                "title": req.caption(2200),
                "privacy_level": privacy,
                "disable_duet": False,
                "disable_comment": False,
                "disable_stitch": False,
                "video_cover_timestamp_ms": 1000,
            },
            "source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": chunk,
                            "total_chunk_count": count},
        })
        publish_id, upload_url = init["publish_id"], init["upload_url"]
        with open(req.video, "rb") as f:
            for i in range(count):
                start = i * chunk
                end = size - 1 if i == count - 1 else start + chunk - 1
                f.seek(start)
                data = f.read(end - start + 1)
                r = self.s.put(upload_url, data=data, timeout=300, headers={
                    "Content-Type": "video/mp4", "Content-Length": str(len(data)),
                    "Content-Range": f"bytes {start}-{end}/{size}"})
                if r.status_code not in (200, 201, 206):
                    raise RuntimeError(f"TikTok chunk {i + 1}/{count} upload failed: {r.status_code} {r.text[:300]}")

        deadline = time.time() + 15 * 60
        while time.time() < deadline:
            st = self._call("/v2/post/publish/status/fetch/", {"publish_id": publish_id})
            status = st.get("status")
            if status == "PUBLISH_COMPLETE":
                ids = st.get("publicaly_available_post_id") or []  # (sic) TikTok's field name
                username = creator.get("creator_username", "")
                if ids:
                    vid = str(ids[0])
                    return PostResult(remote_id=vid, url=f"https://www.tiktok.com/@{username}/video/{vid}")
                return PostResult(remote_id=f"publish:{publish_id}", url=f"https://www.tiktok.com/@{username}")
            if status == "FAILED":
                raise PermanentPostError(f"TikTok publish failed: {st.get('fail_reason')}")
            time.sleep(10)
        raise RuntimeError(f"TikTok publish {publish_id} still processing after 15 min")

    # ------------------------------------------------------------- stats
    def stats(self, remote_ids: list[str]) -> dict[str, Stats]:
        ids = [i for i in remote_ids if not i.startswith("publish:")]
        out: dict[str, Stats] = {}
        for k in range(0, len(ids), 20):
            data = self._call("/v2/video/query/", {"filters": {"video_ids": ids[k:k + 20]}},
                              params={"fields": "id,view_count,like_count,comment_count,share_count"})
            for v in data.get("videos", []):
                out[str(v["id"])] = Stats(views=v.get("view_count"), likes=v.get("like_count"),
                                          comments=v.get("comment_count"), shares=v.get("share_count"))
        return out
