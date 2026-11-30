"""Instagram Reels via the Instagram Graph API (Content Publishing + Insights).

Setup (once per page): the Instagram account must be a Business or Creator
account linked to a Facebook Page. Create a Meta app with
instagram_content_publish + instagram_basic + instagram_manage_insights +
pages_read_engagement; in development mode it works for accounts that have a
role on the app. Generate a long-lived token (a System User token from Business
Settings doesn't expire), then run:
  clipper auth instagram --account <page> --ig-user-id <id> --token <token>
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import requests

from .base import NotConfigured, PermanentPostError, PostRequest, PostResult, Stats

log = logging.getLogger(__name__)

DEFAULT_VERSION = "v23.0"
INSIGHT_METRICS = ["views", "reach", "likes", "comments", "shares", "saved", "ig_reels_avg_watch_time",
                   "ig_reels_video_view_total_time"]


def save_credentials(cred_path: Path, ig_user_id: str, token: str, version: str = DEFAULT_VERSION) -> None:
    r = requests.get(f"https://graph.facebook.com/{version}/{ig_user_id}",
                     params={"fields": "username", "access_token": token}, timeout=30)
    data = r.json()
    if "error" in data:
        raise RuntimeError(f"token check failed: {data['error'].get('message')}")
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    cred_path.write_text(json.dumps({"ig_user_id": ig_user_id, "access_token": token, "api_version": version,
                                     "username": data.get("username")}))
    print(f"connected @{data.get('username')} -> {cred_path}")


class InstagramClient:
    platform = "instagram"

    def __init__(self, ctx, account, target):
        self.ctx, self.account, self.target = ctx, account, target
        path = ctx.credentials_file(account.id, "instagram")
        if not path.exists():
            raise NotConfigured(f"run `clipper auth instagram --account {account.id} --ig-user-id ... --token ...`")
        c = json.loads(path.read_text())
        self.ig, self.token = c["ig_user_id"], c["access_token"]
        self.ver = c.get("api_version", DEFAULT_VERSION)
        self.graph = f"https://graph.facebook.com/{self.ver}"
        self.s = requests.Session()

    def _req(self, method: str, url: str, **kw) -> dict:
        params = kw.pop("params", {})
        params["access_token"] = self.token
        r = self.s.request(method, url, params=params, timeout=kw.pop("timeout", 60), **kw)
        data = r.json() if r.content else {}
        if "error" in data:
            e = data["error"]
            msg = f"Instagram: {e.get('message')} (code {e.get('code')}/{e.get('error_subcode')})"
            if e.get("code") in (100, 190, 200, 10):  # bad params, bad token, missing permission
                raise PermanentPostError(msg)
            raise RuntimeError(msg)
        return data

    def upload(self, req: PostRequest) -> PostResult:
        size = req.video.stat().st_size
        container = self._req("POST", f"{self.graph}/{self.ig}/media", params={
            "media_type": "REELS", "upload_type": "resumable", "caption": req.caption(2200), "share_to_feed": "true",
        })
        cid = container["id"]
        uri = container.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{self.ver}/{cid}"
        with open(req.video, "rb") as f:
            r = self.s.post(uri, data=f, timeout=600, headers={
                "Authorization": f"OAuth {self.token}", "offset": "0", "file_size": str(size)})
        if r.status_code >= 300:
            raise RuntimeError(f"Instagram upload failed: {r.status_code} {r.text[:300]}")

        deadline = time.time() + 15 * 60
        while time.time() < deadline:
            st = self._req("GET", f"{self.graph}/{cid}", params={"fields": "status_code,status"})
            code = st.get("status_code")
            if code == "FINISHED":
                break
            if code in ("ERROR", "EXPIRED"):
                raise PermanentPostError(f"Instagram processing {code}: {st.get('status')}")
            time.sleep(10)
        else:
            raise RuntimeError("Instagram container still processing after 15 min")

        media = self._req("POST", f"{self.graph}/{self.ig}/media_publish", params={"creation_id": cid})
        mid = media["id"]
        link = self._req("GET", f"{self.graph}/{mid}", params={"fields": "permalink"}).get("permalink", "")
        return PostResult(remote_id=mid, url=link)

    def stats(self, remote_ids: list[str]) -> dict[str, Stats]:
        out: dict[str, Stats] = {}
        for mid in remote_ids:
            metrics = list(INSIGHT_METRICS)
            vals: dict[str, float] = {}
            for _ in range(3):  # drop metrics the API rejects for this media / version
                try:
                    data = self._req("GET", f"{self.graph}/{mid}/insights", params={"metric": ",".join(metrics)})
                    for m in data.get("data", []):
                        v = (m.get("values") or [{}])[0].get("value")
                        if isinstance(v, (int, float)):
                            vals[m["name"]] = v
                    break
                except (RuntimeError, PermanentPostError) as e:
                    bad = [m for m in metrics if m in str(e)]
                    if not bad:
                        log.debug("insights %s failed: %s", mid, e)
                        break
                    metrics = [m for m in metrics if m not in bad]
            if vals:
                out[mid] = Stats(
                    views=int(vals["views"]) if "views" in vals else None,
                    likes=int(vals["likes"]) if "likes" in vals else None,
                    comments=int(vals["comments"]) if "comments" in vals else None,
                    shares=int(vals["shares"]) if "shares" in vals else None,
                    avg_watch_seconds=(vals["ig_reels_avg_watch_time"] / 1000.0)
                    if "ig_reels_avg_watch_time" in vals else None,
                    extra={k: v for k, v in vals.items() if k in ("reach", "saved")},
                )
        return out
