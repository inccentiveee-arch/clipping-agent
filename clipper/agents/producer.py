"""Producer: find the best clip-able moments in authorized long-form content.

Short sources (podcasts, YouTube videos): full timestamped transcript -> Claude.

Twitch streams (finished VODs and the VOD of a stream that is still live):
  1. sample the chat replay and read it with the chat radar (chat speed vs. this stream's normal pace,
     reaction floods, spammed lines, community clips cut from the VOD)
  2. download and transcribe only the minutes around the strongest chat moments
  3. show Claude those windows with what chat was doing on every line
While a streamer is live this runs every few minutes on the recording VOD (`live_tick`).

Other long livestream VODs (Kick / YouTube streams, often 4-8 hours):
  1. download audio only
  2. score every second for hype: loudness spikes vs. the streamer's normal
     level + chat activity from the chat replay where available
  3. transcribe only the top windows around those spikes
  4. show Claude those windows, annotated with LOUD / chat markers, plus the
     streamer's most-viewed community clips this week and the campaign rules
Video is downloaded later, only for the seconds that become clips.

Claude returns clip plans (in/out points, optional cold open, hook banner,
title, caption, hashtags); they're snapped to word boundaries, kept inside a
single window, length-checked and de-duplicated against clips already cut.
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

import numpy as np

from ..concurrency import heavy_job
from ..config import Account, Source
from ..context import Ctx
from ..llm import text_block
from ..media import chatradar, twitch
from ..media import download as dl
from ..media import signals
from ..media.probe import probe
from ..media.transcribe import Segment, Transcript, Word, transcribe, transcribe_windows
from ..schemas import ClipPlan, ClipPlanBatch, Playbook
from ..store import iso, parse_iso, utcnow

log = logging.getLogger(__name__)

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".ts", ".flv"}

SYSTEM = """You are the clip producer on a short-form team. You read the timestamped transcript of long-form content from a creator or streamer we are authorized to clip, and pick the moments that will perform as standalone vertical clips, following the page's playbook.

What makes a great clip:
- It stands alone: a cold viewer understands it with zero context.
- The first sentence is a hook (per the playbook's hook formulas). If the strongest line comes later, use a cold open: set cold_open_start/cold_open_end to a 1.5-4s teaser *inside* the clip (not at its very start) that is shown first, then the clip plays from `start`.
- One idea, a clear build, and a payoff before the end. End on the payoff or a line that loops back to the opening; never end mid-thought.
- No dead intros ("so, um, yeah"), no ad reads, no inside references a new viewer can't follow.

Rules:
- start/end are seconds in the source timeline. Start on the first word of a sentence; end right after a sentence ends (or after the reaction finishes).
- Respect the playbook's target length. Never overlap the already-used ranges listed.
- on_screen_hook is the on-screen headline, the first thing a scroller reads. Write it the way top clip pages do: sentence case with the stakes in CAPS and one emoji at the end ("TJR puts 1 MILLION dollars into NVIDIA earnings 😳", "Lacy's reaction when GTA 6 finally dropped after 13 YEARS 😭"). Max ~12 words; it must make sense to someone who has never heard of the streamer; don't just repeat the first spoken line. Put the same emoji in the title too: the video's burned-in headline may drop it, and the title is drawn by each viewer's own phone.
- Push the curiosity gap as hard as the facts allow: lead with the most extreme TRUE detail, frame it as a question or an unfinished story, name the biggest number in the clip. Never state something the clip doesn't show (no invented amounts, people or outcomes): a headline that the clip contradicts gets called out in the comments and kills shares.
- Retention: the first 3 seconds must already be the story (the stakes said out loud, the countdown running, the argument starting), never setup or dead air. For a build-up with a payoff (countdowns, reveals, openings, a bet resolving), start ON the build and let the payoff come once: don't cold-open on the payoff, it spoils the reason to keep watching. But nobody waits 10 seconds for it: the payoff must land within ~7 s of the clip start, so keep only the last beats of a build (a countdown from 3, not 10) and use a cold open only for moments without a build (a scream, a fall, a one-liner).
- quote_line: optional short quote from the clip that sharpens the headline ("I blew all of the accounts"); "" if none.
- sound_captions: mark non-speech moments that matter (a scream, a crash, a reveal on screen) with seconds from the clip start and a short ALL-CAPS descriptor in asterisks, e.g. *SCREAMS*, *CRASH FALLS*, *FORTNITE SKIN*. Use them only where nobody is talking; [] if none.
- title: under 80 characters. description: 1-2 lines in the playbook's description style. hashtags: 3-6, no '#'.
- punch_in_times: 0-2 moments in seconds from the clip start, only the biggest reaction (the scream, the reveal). Each holds a zoom on the facecam for ~1.3 s; more than that reads as a glitchy, jumpy frame.
- hook_formula must name one of the playbook's hook formulas.
- experiment: if the playbook lists experiments, tag roughly the requested share of clips with that experiment's name and follow its instructions for those clips; otherwise "".
- Follow the CAMPAIGN RULES exactly when given; a clip that breaks them earns nothing.
- share_trigger: one sentence on why a viewer would comment, repost or tag a friend: drama to take sides on, someone getting cooked, a confession or hot take, a relatable L, a W fans repost, a line people will quote. Comments and reposts are what push a clip to more people. A moment that only shows something happening, with no reaction, stakes or conflict, doesn't get them: leave it out ('' drops the clip).
- predicted_score: be honest and spread the scores; a 9-10 should be rare.
- Return clips sorted best first. Fewer great clips beat many average ones."""

STREAM_GUIDE = """

This source is a LIVESTREAM VOD. You only see windows around hype spikes. Markers on transcript lines: LOUD +NdB = the streamer is far louder than their normal level (yelling, screaming, laughing); chat xN = chat is moving N times faster than normal.
- The spikes point at moments; you decide whether there's a real clip. Many spikes are just game noise or a loud song.
- Best stream clips: genuine reactions (rage, shock, laughing fits), wins and losses with real stakes, wild chat / donation / TTS interactions, beef and hot takes, IRL chaos, storytimes, running bits fans know.
- Start a few seconds before the trigger so a cold viewer gets the setup; the reaction is the payoff. A clip can be mostly reaction when the reaction is the content.
- A LOUD line with few words is often a scream or laughing fit, which makes a strong cold open; you may end the clip a couple of seconds after the last word to let the reaction land.
- You can't see the screen. Visual-only moments (a play, a chart move) only work if the streamer narrates them.
- A clip must sit inside ONE window. The streamer must be the main focus of every clip.
- Use the community's most-viewed clips this week to recognize running jokes, storylines and what this audience reacts to."""

CHAT_GUIDE = """

This source is a Twitch stream{live}. The windows were picked by the CHAT RADAR: where chat sped up far past its normal pace, flooded with one reaction, spammed the same line, or viewers cut community clips. Each window opens with what chat did at its peak; transcript lines carry {{chat xN: reaction}} markers. Chat reacts 3-10 s AFTER what happened, so the moment is a few seconds before the marker.
- Chat tells you what the audience felt: funny (KEKW, 💀, ICANT), shock (???, WTF, NO WAY), W / L, hype (POG, LETS GO), or "CLIP IT". Spammed lines usually name the moment ("LACY GOT SWATTED", "ur a dirty scammer").
- A spike is not automatically a clip: giveaways, raids, subathon timers, ad breaks, emote walls and sponsor reads spike chat too. Skip those.
- What gets shared from streams: drama and beef (comments take sides), a hater or chatter getting cooked, a confession or hot take, a W or L with real stakes, a rage or laughing fit with a clear cause, IRL chaos. Each clip needs a share_trigger.
- Start a few seconds before the trigger so a cold viewer gets the setup; the reaction is the payoff.
- You can't see the screen: on-screen moments only work if the streamer narrates them.
- A clip must sit inside ONE window. The streamer must be the main focus of every clip."""

_dl_locks: dict[str, threading.Lock] = {}
_dl_guard = threading.Lock()


def _lock_for(key: str) -> threading.Lock:
    with _dl_guard:
        return _dl_locks.setdefault(key, threading.Lock())


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in s)[:80]


def _hms(t: float) -> str:
    t = int(t)
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def choose_variant(clip_id: str, share: float) -> str:
    h = int(hashlib.sha1(clip_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "alt" if h < share else "main"


def source_dir(ctx: Ctx, source_id: str) -> Path:
    return ctx.path("sources", _safe(source_id))


def load_source_transcript(ctx: Ctx, src_row: dict[str, Any], language: str | None) -> Transcript:
    """Transcript in the source's own timeline: windowed for long VODs, full for everything else."""
    f = source_dir(ctx, src_row["id"]) / "windows_transcript.json"
    if f.exists() and not src_row.get("media_path"):
        return Transcript.from_json(f.read_text())
    if src_row.get("audio_path"):
        if not f.exists():
            raise RuntimeError(f"no windowed transcript for {src_row['id']}")
        return Transcript.from_json(f.read_text())
    return transcribe(Path(src_row["media_path"]), ctx.settings.whisper, language=language)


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
        if src.kind == "twitch" and (login := twitch.login_of(src.url)):
            # The VOD of a stream that is live right now is listed too (status RECORDING); it is clipped while
            # it grows (see live_tick), so the minimum length doesn't apply to it.
            ch = twitch.channel(login, vods=10)
            vods = [{"id": f"twitch:v{v.id}", "url": v.url, "title": v.title, "duration": v.length,
                     "published_at": v.created_at, "recording": v.recording} for v in ch.vods]
            return [v for v in vods if v["recording"] or (
                v["duration"] >= src.min_minutes * 60
                and not (v["published_at"] and parse_iso(v["published_at"]) < utcnow() - timedelta(days=src.max_age_days)))]
        if src.kind == "video":
            vids = [dl.video_metadata(src.url)]
        elif src.kind in ("twitch", "kick"):
            vids = dl.list_videos(src.listing_url(), limit=10)
        elif src.kind == "youtube_streams":
            vids = dl.list_videos(src.url, limit=10, youtube_tab="streams")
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
        """Full video, downloaded once and shared across pages (short sources and local files)."""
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

    def source_audio(self, row: dict[str, Any]) -> Path:
        """Audio for long VODs: local files are read directly; remote VODs download audio only."""
        if row["id"].startswith("local:"):
            path = Path(row["url"])
            if not path.exists():
                raise FileNotFoundError(path)
            self.ctx.store.x("UPDATE sources SET media_path=? WHERE id=?", str(path), row["id"])
        else:
            key = _safe(row["id"])
            with _lock_for(key):
                cached = self.ctx.store.one(
                    "SELECT audio_path FROM sources WHERE id=? AND audio_path IS NOT NULL", row["id"])
                if cached and Path(cached["audio_path"]).exists():
                    path = Path(cached["audio_path"])
                else:
                    path = dl.download_audio(row["url"], source_dir(self.ctx, row["id"]), name="vod")
        self.ctx.store.x("UPDATE sources SET audio_path=? WHERE id=?", str(path), row["id"])
        return path

    def hype_map(self, row: dict[str, Any], audio: Path) -> signals.HypeMap:
        d = source_dir(self.ctx, row["id"])
        loud_file = d / "loudness.npy"
        with heavy_job():
            if loud_file.exists():
                loud = np.load(loud_file)
            else:
                loud = signals.loudness_per_second(audio)
                np.save(loud_file, loud)
        chat = None
        if not row["id"].startswith("local:"):
            msgs = signals.fetch_chat_times(row["url"], d / "chat")
            if msgs:
                chat = signals.chat_rate(msgs, len(loud))
        return signals.build_hype(loud, chat)

    def community_clips(self, src: Source | None) -> list[dict[str, Any]]:
        """The streamer's most-viewed community clips this week (titles say what viewers found clip-worthy)."""
        url = src.buzz_url() if src else None
        if not url:
            return []
        try:
            clips = dl.list_videos(url, limit=15)
        except Exception as e:  # noqa: BLE001
            log.info("community clips for %s unavailable: %s", url, e)
            return []
        clips.sort(key=lambda c: c.get("views") or 0, reverse=True)
        return [{"title": c.get("title"), "views": c.get("views")} for c in clips[:15] if c.get("title")]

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

    def _duration(self, row: dict[str, Any]) -> float:
        if row.get("duration"):
            return float(row["duration"])
        if row["id"].startswith("local:"):
            return probe(Path(row["url"])).duration
        meta = dl.video_metadata(row["url"])
        return float(meta.get("duration") or 0)

    def plan_source(self, account: Account, row: dict[str, Any], pb: Playbook, version: int) -> int:
        src = account.source_named(row["source_name"])
        if src and src.kind == "twitch" and (vod_id := twitch.vod_id_of(row["url"])):
            return self.plan_twitch(account, row, src, pb, version, vod_id)
        if src and src.is_stream and not row["id"].startswith("local:"):
            meta = dl.video_metadata(row["url"])
            if meta.get("is_live") or meta.get("live_status") in ("is_live", "is_upcoming"):
                self.ctx.event(self.name, f"{row.get('title')!r} is still live; will clip it after", account.id)
                return 0
        duration = self._duration(row)
        is_long = duration > self.ps.long_source_minutes * 60
        windows: list[signals.Window] = []

        if is_long:
            audio = self.source_audio(row)
            hype = self.hype_map(row, audio)
            used = json.loads(row.get("windows_json") or "[]")
            masked = signals.HypeMap(hype.duration, hype.loud_excess_db, hype.chat_rate, hype.score.copy())
            for a, b in used:
                masked.score[int(a):int(b)] = -np.inf
            windows = signals.pick_windows(masked, self.ps.hype_windows, self.ps.window_before_seconds,
                                           self.ps.window_after_seconds)
            if not windows:
                self.ctx.store.x("UPDATE sources SET status='exhausted' WHERE id=? AND account_id=?",
                                 row["id"], account.id)
                return 0
            with heavy_job():
                tr = transcribe_windows(audio, [(w.start, w.end) for w in windows], self.ctx.settings.whisper,
                                        source_dir(self.ctx, row["id"]) / "windows", account.language or None)
            self._save_windows_transcript(row, tr)
            transcript_text = self._annotated(tr, hype, windows)
            self.ctx.store.x("UPDATE sources SET windows_json=? WHERE id=? AND account_id=?",
                             json.dumps(used + [[w.start, w.end] for w in windows]), row["id"], account.id)
        else:
            path = self.source_media(row)
            with heavy_job():
                duration = probe(path).duration
                tr = transcribe(path, self.ctx.settings.whisper, language=account.language or None)
            transcript_text = tr.timestamped(max_chars=self.ps.max_transcript_chars)
        if not tr.words:
            raise RuntimeError("no speech found in source")
        stream = bool(src and src.is_stream) or is_long
        buzz = self.community_clips(src) if stream else []
        buzz_text = (f"COMMUNITY'S MOST-VIEWED CLIPS OF {src.name.upper()} THIS WEEK:\n{json.dumps(buzz, indent=1)}\n\n"
                     if buzz and src else "")
        return self._plan_with_llm(account, row, src, pb, version, tr, transcript_text, duration, windows,
                                   guide=STREAM_GUIDE if stream else "", buzz_text=buzz_text,
                                   kind=", livestream VOD" if stream else "")

    def _plan_with_llm(self, account: Account, row: dict[str, Any], src: Source | None, pb: Playbook, version: int,
                       tr: Transcript, transcript_text: str, duration: float, windows: list[signals.Window],
                       guide: str, buzz_text: str, kind: str, still_growing: bool = False) -> int:
        """Ask Claude for clip plans on the prepared transcript, validate them and queue them for the editor."""
        taken = [(r["start"], r["end"]) for r in self.ctx.store.q(
            "SELECT start, end FROM clips WHERE account_id=? AND source_id=?", account.id, row["id"])]
        playbook_brief = pb.model_dump(exclude={"edit_style", "alt_edit_style", "alt_style_hypothesis",
                                                "alt_style_share", "changes_from_previous"})
        rules = ""
        if src and (src.campaign_rules or src.required_in_caption):
            rules = (f"CAMPAIGN RULES for {src.name}: {src.campaign_rules or '(none beyond captions)'}\n"
                     f"Every caption must contain: {', '.join(src.required_in_caption) or '(nothing specific)'}\n\n")
        content = [text_block(
            f"PAGE: {account.display_name} | niche: {account.niche} | audience: {account.audience}\n"
            f"Allowed length: {pb.target_min_seconds}-{pb.target_max_seconds}s (hard limits "
            f"{account.min_clip_seconds}-{account.max_clip_seconds}s)\n\n"
            f"PLAYBOOK:\n{json.dumps(playbook_brief, indent=1)}\n\n"
            f"{rules}"
            + buzz_text
            + f"SOURCE: {row.get('title')!r} from {row['source_name']} ({duration / 60:.0f} min{kind})\n"
            f"ALREADY-USED RANGES (do not overlap): {json.dumps([[round(a, 1), round(b, 1)] for a, b in taken])}\n\n"
            f"TRANSCRIPT [start-end seconds]:\n{transcript_text}\n\n"
            f"Return up to {self.ps.plans_per_source} clips."
        )]
        batch = self.ctx.llm.structured(
            agent=self.name, account_id=account.id, system=SYSTEM + guide,
            content=content, schema=ClipPlanBatch, effort=self.ctx.settings.llm.effort_production, max_tokens=32000,
        )
        win_bounds = [(w.start, w.end) for w in windows] or None
        added = 0
        for plan in batch.clips:
            if not plan.share_trigger.strip():  # nothing to comment on or repost: it won't travel
                continue
            fixed = self.validate(plan, tr, duration, pb, account, taken, windows=win_bounds)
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
        status = "exhausted" if added < 2 and row["status"] == "planned" and not still_growing else "planned"
        self.ctx.store.x("UPDATE sources SET status=? WHERE id=? AND account_id=?", status, row["id"], account.id)
        self.ctx.event(self.name, f"planned {added} clips from {row.get('title')!r}"
                                  + (f" ({len(windows)} hype windows)" if windows else ""), account.id)
        return added

    # ------------------------------------------------------------ twitch: chat radar
    def live_tick(self, account: Account) -> int:
        """While a page's Twitch streamer is live, clip what chat reacts to from the VOD that is still recording,
        a few minutes behind the stream. Returns the number of clips planned."""
        planned = 0
        version, pb = self.ctx.playbook(account)
        for src in account.sources:
            login = twitch.login_of(src.url) if src.kind == "twitch" else None
            if not login:
                continue
            try:
                vod = (twitch.channel(login, vods=1).live or {}).get("vod")
                if not vod or not vod.recording:
                    continue
                sid = f"twitch:v{vod.id}"
                if not self.ctx.store.one("SELECT 1 FROM sources WHERE id=? AND account_id=?", sid, account.id):
                    self.ctx.store.x(
                        """INSERT INTO sources(id, account_id, source_name, url, title, duration, published_at,
                           added_at) VALUES (?,?,?,?,?,?,?,?)""",
                        sid, account.id, src.name, vod.url, vod.title, vod.length, vod.created_at, iso())
                    self.ctx.event(self.name, f"{login} is live: watching chat on {vod.url}", account.id)
                row = dict(self.ctx.store.one("SELECT * FROM sources WHERE id=? AND account_id=?", sid, account.id))
                planned += self.plan_twitch(account, row, src, pb, version, vod.id, vod=vod)
            except Exception as e:  # noqa: BLE001 - try again next poll
                self.ctx.event(self.name, f"live check of {login} failed: {e}", account.id, "warn")
        return planned

    def chat_radar(self, row: dict[str, Any], vod_id: str, length: float, clips: list[dict[str, Any]]
                   ) -> tuple[list[twitch.ChatMsg], np.ndarray, list[chatradar.Moment]]:
        """Chat of the VOD up to `length` (sampled incrementally and cached: a live VOD keeps growing) and the
        moments the chat radar finds in it."""
        f = source_dir(self.ctx, row["id"]) / "chat.json"
        cache = json.loads(f.read_text()) if f.exists() else {"scanned_to": 0.0, "messages": [], "density": []}
        start = max(0.0, cache["scanned_to"] - 16)
        if length - start > 30:
            s = twitch.vod_chat(vod_id, start, length)
            seen = {tuple(m) for m in cache["messages"]}
            cache["messages"] += [m for m in ([x.t, x.user, x.text] for x in s.messages) if tuple(m) not in seen]
            dens = {round(t, 1): r for t, r in cache["density"]}
            dens.update({round(t, 1): r for t, r in s.density})
            cache["density"] = sorted([t, r] for t, r in dens.items())
            cache["scanned_to"] = length
            f.write_text(json.dumps(cache))
        msgs = [twitch.ChatMsg(t, u, x) for t, u, x in sorted(cache["messages"], key=lambda m: m[0])]
        sample = twitch.ChatSample(msgs, [(t, r) for t, r in cache["density"]], 0.0, cache["scanned_to"])
        speed = sample.rate_per_second(length)
        moments = chatradar.find_moments(msgs, speed, [c for c in clips if c["vod"] == vod_id], k=40)
        return msgs, speed, moments

    def plan_twitch(self, account: Account, row: dict[str, Any], src: Source, pb: Playbook, version: int,
                    vod_id: str, vod: twitch.Vod | None = None) -> int:
        login = twitch.login_of(src.url) or ""
        if vod is None and login:
            ch = twitch.channel(login, vods=20)
            vod = next((v for v in [(ch.live or {}).get("vod"), *ch.vods] if v and v.id == vod_id), None)
        length = vod.length if vod else self._duration(row)
        recording = bool(vod and vod.recording)
        try:
            clips = twitch.vod_clips(login) if login else []
        except Exception as e:  # noqa: BLE001 - clips only sharpen the radar
            log.info("community clips of %s unavailable: %s", login, e)
            clips = []
        msgs, speed, moments = self.chat_radar(row, vod_id, length, clips)

        used = json.loads(row.get("windows_json") or "[]")
        before, after = self.ps.chat_window_before_seconds, self.ps.chat_window_after_seconds
        horizon = length - after - 20 if recording else length  # live: wait until the aftermath is recorded
        picks = [m for m in moments if m.score >= self.ps.chat_min_score and m.peak <= horizon
                 and not any(a <= m.peak <= b for a, b in used)][: self.ps.hype_windows]
        if not picks:
            if not recording:
                self.ctx.store.x("UPDATE sources SET status='exhausted' WHERE id=? AND account_id=?",
                                 row["id"], account.id)
            return 0
        windows = signals.merge_windows([
            signals.Window(max(0.0, m.event - before), min(length, m.peak + after), m.peak, m.score) for m in picks])
        tr = self._transcribe_twitch(row, vod_id, windows, account)
        self._save_windows_transcript(row, tr)
        self.ctx.store.x("UPDATE sources SET windows_json=?, duration=? WHERE id=? AND account_id=?",
                         json.dumps(used + [[w.start, w.end] for w in windows]), length, row["id"], account.id)
        if not tr.words:
            return 0
        text = self._annotated_chat(tr, windows, msgs, speed, picks)
        top = sorted(clips, key=lambda c: -c["views"])[:15]
        buzz_text = ("COMMUNITY'S MOST-VIEWED CLIPS OF " + src.name.upper() + " THIS WEEK:\n"
                     + json.dumps([{"title": c["title"], "views": c["views"]} for c in top], indent=1, ensure_ascii=False)
                     + "\n\n") if top else ""
        live = " that is LIVE right now (its VOD is still recording; plan only what has finished happening)"
        return self._plan_with_llm(account, row, src, pb, version, tr, text, length, windows,
                                   guide=CHAT_GUIDE.format(live=live if recording else ""), buzz_text=buzz_text,
                                   kind=", Twitch stream" + (", LIVE" if recording else " VOD"),
                                   still_growing=recording)

    def _transcribe_twitch(self, row: dict[str, Any], vod_id: str, windows: list[signals.Window],
                           account: Account) -> Transcript:
        """Download just the windows (low resolution: only the audio is used here) and transcribe them into
        the VOD's timeline."""
        d = source_dir(self.ctx, row["id"]) / "windows"
        segs = twitch.vod_segments(vod_id, max_height=360)
        words: list[Word] = []
        segments: list[Segment] = []
        language = account.language or None
        for w in windows:
            path, t0 = twitch.download_vod_section(vod_id, w.start, w.end, d / f"{int(w.start)}-{int(w.end)}.mp4",
                                                   max_height=360, segments=segs)
            with heavy_job():
                t = transcribe(path, self.ctx.settings.whisper, language=language)
            language = language or t.language
            words += [Word(x.start + t0, x.end + t0, x.text) for x in t.words if w.start <= x.start + t0 <= w.end]
            segments += [Segment(x.start + t0, x.end + t0, x.text) for x in t.segments
                         if w.start <= x.start + t0 <= w.end]
        return Transcript(language or "en", sorted(words, key=lambda x: x.start),
                          sorted(segments, key=lambda x: x.start))

    @staticmethod
    def _annotated_chat(tr: Transcript, windows: list[signals.Window], msgs: list[twitch.ChatMsg],
                        speed: np.ndarray, moments: list[chatradar.Moment]) -> str:
        """Windows of transcript with what chat did: a summary at each chat peak, and on every line how fast
        chat was moving and how it reacted in the seconds after (chat lags the moment)."""
        live = speed[speed > 0]
        base = float(np.median(live)) if len(live) else 0.0
        out = []
        for w in windows:
            out.append(f"=== WINDOW {_hms(w.start)}-{_hms(w.end)} ({w.start:.0f}-{w.end:.0f}s) ===")
            for m in sorted((m for m in moments if w.start <= m.peak <= w.end), key=lambda m: m.peak):
                out.append(f"CHAT PEAK at {m.peak:.0f}s ({_hms(m.peak)}): {m.describe()}")
                out += [f'  community clip from here: "{c["title"]}" ({c["views"]:,} views)' for c in m.clips[:3]]
            for s in tr.segments:
                if s.end <= w.start or s.start >= w.end:
                    continue
                a, b = int(s.start) + 2, int(s.end) + 10
                parts = []
                if base > 0 and a < len(speed):
                    mult = float(np.max(speed[a:min(b, len(speed))])) / base
                    if mult >= 2.5:
                        parts.append(f"chat x{mult:.1f}")
                reactions, _, _ = chatradar.summarize(msgs, a, b)
                kind, n = max(reactions.items(), key=lambda kv: kv[1])
                if n >= 4:
                    parts.append(f"{kind} x{n}")
                mark = ": ".join(parts) if len(parts) == 2 else (parts[0] if parts else "")
                out.append(f"[{s.start:7.1f}-{s.end:7.1f}] {('{' + mark + '} ') if mark else ''}{s.text.strip()}")
        return "\n".join(out)

    def _save_windows_transcript(self, row: dict[str, Any], tr: Transcript) -> None:
        f = source_dir(self.ctx, row["id"]) / "windows_transcript.json"
        if f.exists():
            old = Transcript.from_json(f.read_text())
            seen = {(round(w.start, 2), w.text) for w in tr.words}
            tr = Transcript(tr.language,
                            sorted(tr.words + [w for w in old.words if (round(w.start, 2), w.text) not in seen],
                                   key=lambda w: w.start),
                            sorted(tr.segments + [s for s in old.segments
                                                  if not any(abs(s.start - n.start) < 0.01 for n in tr.segments)],
                                   key=lambda s: s.start))
        f.write_text(tr.to_json())

    @staticmethod
    def _annotated(tr: Transcript, hype: signals.HypeMap, windows: list[signals.Window]) -> str:
        out = []
        for w in windows:
            out.append(f"=== WINDOW {_hms(w.start)}-{_hms(w.end)} ({w.start:.0f}-{w.end:.0f}s) | biggest spike at "
                       f"{w.peak:.0f}s, hype {w.score:.1f} ===")
            last = w.start
            for s in tr.segments:
                if s.end <= w.start or s.start >= w.end:
                    continue
                if s.start - last > 6:
                    gap = hype.describe(last, s.start)
                    out.append(f"[{last:7.1f}-{s.start:7.1f}] (no speech{': ' + gap if gap else ''})")
                mark = hype.describe(s.start, s.end)
                out.append(f"[{s.start:7.1f}-{s.end:7.1f}] {('{' + mark + '} ') if mark else ''}{s.text.strip()}")
                last = s.end
        return "\n".join(out)

    @staticmethod
    def validate(plan: ClipPlan, tr: Transcript, duration: float, pb: Playbook, account: Account,
                 taken: list[tuple[float, float]], windows: list[tuple[float, float]] | None = None
                 ) -> ClipPlan | None:
        p = plan.model_copy(deep=True)
        s = tr.snap_start(max(0.0, p.start))
        e = tr.snap_end(min(duration, p.end))
        # Let a reaction (laugh, scream) after the last word play out, up to 4s.
        if p.end > e and not tr.words_between(e, p.end):
            e = min(p.end, e + 4.0, duration)
        if e - s > account.max_clip_seconds:
            e = tr.snap_end(s + account.max_clip_seconds - 2, tolerance=2.0)
            e = min(e, s + account.max_clip_seconds)
        if e - s < max(account.min_clip_seconds, pb.target_min_seconds * 0.7) or e > duration + 0.5:
            return None
        if windows and not any(a - 1.0 <= s and e <= b + 1.0 for a, b in windows):
            return None
        for a, b in taken:
            if max(0.0, min(e, b) - max(s, a)) > 0.3 * (e - s):
                return None
        p.start, p.end = round(s, 3), round(min(e, duration), 3)

        if p.cold_open_end > p.cold_open_start:
            if tr.words_between(p.cold_open_start, p.cold_open_end):
                cs = tr.snap_start(p.cold_open_start)
                ce = tr.snap_end(p.cold_open_end, tolerance=0.6)
            else:  # non-verbal reaction: keep Claude's times
                cs, ce = p.cold_open_start, p.cold_open_end
            ok = (p.start + 2.0 <= cs < ce <= p.end) and 1.0 <= ce - cs <= 5.0
            p.cold_open_start, p.cold_open_end = (round(cs, 3), round(ce, 3)) if ok else (0.0, 0.0)
        else:
            p.cold_open_start, p.cold_open_end = 0.0, 0.0

        length = p.end - p.start
        p.punch_in_times = sorted({round(t, 2) for t in p.punch_in_times if 0.5 < t < length - 0.5})[:6]
        p.hashtags = [h.lstrip("#").replace(" ", "") for h in p.hashtags if h.strip()][:6]
        p.predicted_score = int(min(max(p.predicted_score, 1), 10))
        p.on_screen_hook = " ".join(p.on_screen_hook.split()[:14])
        p.quote_line = " ".join(p.quote_line.strip().strip('"\u201c\u201d').split()[:12])
        p.sound_captions = [sc for sc in p.sound_captions if 0 <= sc.at < length and sc.text.strip()][:6]
        p.title = p.title[:95]
        return p
