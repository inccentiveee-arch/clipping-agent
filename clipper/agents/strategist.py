"""Strategist: turn breakdowns + our own results into each page's Playbook.

This is the hand-off between research and production. The Playbook says what
moments to hunt for, which hook formulas to use, how long clips should be, and
(as machine-readable EditStyle) exactly how the editor should render: font,
caption chunking, colors, layout, punch-ins. It also runs an A/B: a share of
clips use alt_edit_style, and the tracker's numbers decide which style wins.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..config import Account
from ..context import Ctx
from ..llm import text_block
from ..schemas import Playbook
from .tracker import Tracker

log = logging.getLogger(__name__)

SYSTEM = """You are the head of strategy for a team that runs several short-form clip pages. You write the playbook that the clip producer and the video editor follow for one page.

Inputs: the page's niche and constraints, breakdowns of recent outlier clips in the niche (from other pages), our own posted clips with their real performance (views at checkpoints, retention where available, which edit style/experiment they used), and the previous playbook.

How to decide:
- Our own results outrank competitor patterns once we have ~10+ posts with 24h data. Compare like with like (same platform, similar age). Treat <5 posts per bucket as noise and say so in learnings.
- Keep what works. Change one or two things at a time and put uncertain bets into alt_edit_style (A/B, alt_style_share 0.2-0.5) or experiments rather than the main style.
- If the alt style has clearly beaten the main style on 8+ posts each, promote it to edit_style and design a new alt.
- edit_style must use only what the renderer supports: fonts {Poppins Black, Poppins ExtraBold, Anton, Bebas Neue}; layouts {auto (picks per clip: face-tracked crop for full-face shots, split = facecam on top + gameplay/chart below when the face is a small overlay, blurred background when there's no face), face_crop, blur_pad, split, stack = headline zone on top, a short full-width facecam (split_cam_share ~0.26), the full-width game/content below, blurred background}; split_cam_share (facecam panel height in split, 0.35-0.6); pad_background {blur, black} behind a centered 16:9 frame; captions can be turned off (captions.enabled); caption animations {karaoke_highlight, pop_scale, none}; caption positions {upper, center, lower_third}; headline (hook_banner) styles {tiktok_box = TikTok's white rounded box with black text and real emoji, plain_white, black_box, white_box = heavy all-caps}; hook_banner_seconds 0 keeps the headline up the whole clip; *SOUND* descriptor captions come from the producer; punch-in zoom factor 1.0-1.25; optional progress bar. Font size is in pixels on a 1080x1920 canvas (85-125 typical). Colors are hex.
- Hook formulas must be things a producer can find in a raw long-form transcript (e.g. "open on the most contrarian sentence", "cold-open the punchline then rewind"), with an example.
- target_min_seconds / target_max_seconds must stay inside the page's allowed range.
- changes_from_previous: list what you changed and why (empty on first version)."""


def _condense(bd: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    ed = bd.get("editing", {})
    return {
        "summary": bd.get("one_line_summary"),
        "angle": bd.get("content_angle"),
        "hook": {"type": bd.get("hook_type"), "spoken": bd.get("spoken_hook"),
                 "on_screen": bd.get("on_screen_hook_text"), "lands_at_s": bd.get("seconds_until_hook_lands")},
        "why_it_performed": bd.get("why_it_performed"),
        "retention": [bd.get("retention_estimate"), bd.get("retention_reasoning")],
        "editing": {k: ed.get(k) for k in ("layout", "cuts_per_minute", "zoom_punch_ins", "progress_bar",
                                            "on_screen_hook_banner", "captions")},
        "lessons": bd.get("replicable_lessons"),
        "avoid": bd.get("avoid"),
        "moment_to_hunt": bd.get("clip_selection_signal"),
        "title_formula": bd.get("title_formula"),
        "stats": {k: metrics.get(k) for k in ("duration_s", "views", "outlier_multiple", "like_rate",
                                               "comment_rate", "cuts_per_minute", "words_per_second")},
    }


class Strategist:
    name = "strategist"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def needs_update(self, account: Account) -> bool:
        latest = self.ctx.store.one(
            "SELECT created_at FROM playbooks WHERE account_id=? ORDER BY version DESC LIMIT 1", account.id
        )
        if not latest:
            return True
        since = latest["created_at"]
        new_bd = self.ctx.store.one(
            "SELECT COUNT(*) n FROM breakdowns WHERE account_id=? AND created_at > ?", account.id, since
        )["n"]
        new_metrics = self.ctx.store.one(
            "SELECT COUNT(*) n FROM metrics m JOIN posts p ON p.id=m.post_id WHERE p.account_id=? AND m.captured_at > ?",
            account.id, since,
        )["n"]
        return new_bd >= 2 or new_metrics >= 10

    def run(self, account: Account, force: bool = False) -> int | None:
        version, prev = self.ctx.playbook(account)
        if not force and not self.needs_update(account):
            return None
        rows = self.ctx.store.q(
            "SELECT metrics_json, breakdown_json, created_at FROM breakdowns WHERE account_id=? ORDER BY id DESC LIMIT 25",
            account.id,
        )
        perf = Tracker(self.ctx).performance_table(account.id)
        if not rows and not perf:
            return None

        breakdowns = [_condense(json.loads(r["breakdown_json"]), json.loads(r["metrics_json"])) for r in rows]
        content = [text_block(
            f"PAGE: {account.display_name} (id {account.id})\nNiche: {account.niche}\nAudience: {account.audience}\n"
            f"Platforms: {[p.platform for p in account.platforms if p.enabled]}\n"
            f"Allowed clip length: {account.min_clip_seconds}-{account.max_clip_seconds}s; posts/day: {account.posts_per_day}\n"
            f"Creators we clip: {[s.name for s in account.sources]}\n\n"
            f"RECENT OUTLIER BREAKDOWNS IN THIS NICHE ({len(breakdowns)}):\n{json.dumps(breakdowns, indent=1)}\n\n"
            f"OUR POSTS AND THEIR PERFORMANCE ({len(perf)}; 'rel' = views / page median on that platform):\n"
            f"{json.dumps(perf, indent=1) if perf else '(none yet)'}\n\n"
            f"PREVIOUS PLAYBOOK (v{version}):\n{prev.model_dump_json(indent=1)}\n\n"
            "Write the next playbook."
        )]
        pb = self.ctx.llm.structured(
            agent=self.name, account_id=account.id, system=SYSTEM, content=content, schema=Playbook,
            effort=self.ctx.settings.llm.effort_strategy, max_tokens=32000,
        )
        pb = self.sanitize(pb, account)
        new_version = self.ctx.store.save_playbook(account.id, pb.model_dump())
        self.ctx.event(self.name, f"playbook v{new_version}: {pb.thesis[:160]}", account.id)
        return new_version

    @staticmethod
    def sanitize(pb: Playbook, account: Account) -> Playbook:
        lo, hi = account.min_clip_seconds, account.max_clip_seconds
        pb.target_min_seconds = int(min(max(pb.target_min_seconds, lo), hi - 5))
        pb.target_max_seconds = int(max(min(pb.target_max_seconds, hi), pb.target_min_seconds + 5))
        pb.alt_style_share = float(min(max(pb.alt_style_share, 0.0), 0.5))
        for st in (pb.edit_style, pb.alt_edit_style):
            st.captions.words_per_chunk = int(min(max(st.captions.words_per_chunk, 1), 4))
            st.captions.font_size = int(min(max(st.captions.font_size, 60), 140))
            st.captions.outline_width = int(min(max(st.captions.outline_width, 0), 12))
            st.punch_in_zoom = float(min(max(st.punch_in_zoom, 1.0), 1.25))
            st.punch_in_every_seconds = float(max(st.punch_in_every_seconds, 0.0))
            st.hook_banner_seconds = float(min(max(st.hook_banner_seconds, 1.0), 6.0))
        for ex in pb.experiments:
            ex.share_of_clips = float(min(max(ex.share_of_clips, 0.0), 0.5))
        return pb

