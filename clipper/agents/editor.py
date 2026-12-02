"""Editor: render planned clips in the playbook's style, then QA them.

Render = trim (cold open + main segment), face-tracked reframe per piece,
punch-in zooms, word-by-word captions and hook banner from the EditStyle.
QA = Claude looks at frames from the finished video (cheap, low effort) and
either passes it, applies one automatic fix (re-layout or caption move), or
discards it.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..concurrency import heavy_job
from ..config import Account
from ..context import Ctx
from ..llm import image_block, text_block
from ..media.captions import add_sound_captions, build_ass, map_words, write_ass
from ..media.overlay import Overlay, render_headline
from ..media.probe import detect_cuts, grab_frames, probe
from ..media.reframe import default_stack, plan_reframe
from ..media.render import RenderJob, render
from ..media import download as dl
from ..media.signals import refine_offset
from ..schemas import ClipPlan, EditStyle, QAResult
from .producer import load_source_transcript, source_dir

log = logging.getLogger(__name__)

QA_SYSTEM = """You check finished vertical short-form clips before they're posted. You see 4 frames (with timestamps) from a 1080x1920 render plus the intended hook text.

Fail it only for real problems a viewer would notice:
- the speaker's face is cut off or the crop shows mostly background/empty space while someone is talking
- captions or the hook banner cover the speaker's face/mouth, run off-screen, or are unreadable
- the frame is black, frozen, corrupted, or obviously the wrong content
- on-screen text has a glaring typo or is offensive

Intended styles, not problems: split screen (facecam on top, gameplay/chart below) with captions on the seam; a blurred copy of the video behind a centered 16:9 frame.

Pick at most one fix: switch_to_blur_pad (bad crop), move_captions_up / move_captions_down (captions on the face), shrink_captions (too big / off-screen), discard (unfixable), or none."""


class Editor:
    name = "editor"

    def __init__(self, ctx: Ctx):
        self.ctx = ctx

    def run(self, account: Account, limit: int) -> int:
        rows = self.ctx.store.q(
            "SELECT * FROM clips WHERE account_id=? AND status='planned' ORDER BY score DESC, created_at LIMIT ?",
            account.id, max(0, limit),
        )
        done = 0
        for row in rows:
            try:
                path = self.render_clip(account, dict(row))
                verdict = self.qa(account, dict(row), path) if self.ctx.settings.qa_enabled else None
                if verdict and not verdict.passed:
                    path = self._apply_fix(account, dict(row), verdict)
                if path is None:
                    self.ctx.store.x("UPDATE clips SET status='qa_failed', qa_json=? WHERE id=?",
                                     verdict.model_dump_json() if verdict else None, row["id"])
                    continue
                self.ctx.store.x("UPDATE clips SET status='rendered', render_path=?, qa_json=? WHERE id=?",
                                 str(path), verdict.model_dump_json() if verdict else None, row["id"])
                done += 1
            except Exception as e:  # noqa: BLE001
                self.ctx.store.x("UPDATE clips SET status='failed', error=? WHERE id=?", str(e)[:1000], row["id"])
                self.ctx.event(self.name, f"render {row['id']} failed: {e}", account.id, "warn")
        if rows:
            self.ctx.event(self.name, f"rendered {done}/{len(rows)} clips", account.id)
        return done

    # ----------------------------------------------------------------- render
    def style_for(self, account: Account, row: dict[str, Any]) -> EditStyle:
        _, pb = self.ctx.playbook(account)
        return pb.alt_edit_style if row.get("variant") == "alt" else pb.edit_style

    def render_clip(self, account: Account, row: dict[str, Any], style: EditStyle | None = None,
                    caption_shift: int = 0, size_scale: float = 1.0) -> Path:
        """Render one clip; layout details go to a JSON sidecar next to the video."""
        plan = ClipPlan.model_validate_json(row["plan_json"])
        style = style or self.style_for(account, row)
        src = self.ctx.store.one("SELECT * FROM sources WHERE id=? AND account_id=?", row["source_id"],
                                 account.id)
        if not src:
            raise RuntimeError(f"unknown source {row['source_id']}")
        src = dict(src)

        pieces: list[tuple[float, float]] = []  # source timeline
        cold = plan.cold_open_end - plan.cold_open_start
        if cold > 0.5:
            pieces.append((plan.cold_open_start, plan.cold_open_end))
        pieces.append((plan.start, plan.end))
        offset = cold if cold > 0.5 else 0.0
        duration = sum(b - a for a, b in pieces)

        media, file_offset = self.clip_media(src, row["id"], min(a for a, _ in pieces), max(b for _, b in pieces))
        file_pieces = [(a - file_offset, b - file_offset) for a, b in pieces]  # timeline of the file on disk

        top_h = int(min(max(style.split_cam_share, 0.35), 0.6) * 1920) // 2 * 2
        stack = default_stack(cam_share=min(max(style.split_cam_share, 0.18), 0.34)) if style.layout == "stack" else None
        seam = stack[2] if stack else top_h  # captions sit on the cam/content seam
        out_dir = self.ctx.path("renders", account.id)
        src_cfg = account.source_named(src["source_name"])
        cam_box = tuple(src_cfg.facecam_box) if src_cfg and src_cfg.facecam_box else None
        content_box = tuple(src_cfg.content_box) if src_cfg and src_cfg.content_box else None
        with heavy_job():
            info = probe(media)
            tr = load_source_transcript(self.ctx, src, account.language or None)
            reframes = [
                plan_reframe(media, info, a, b, detect_cuts(media, a, b), force=style.layout, split_top_h=top_h,
                             cam_box=cam_box, content_box=content_box, stack=stack)
                for a, b in file_pieces
            ]
            words = map_words(tr.words_between(min(a for a, _ in pieces), max(b for _, b in pieces)), pieces)
            words = add_sound_captions(words, [(offset + sc.at, sc.text) for sc in plan.sound_captions], duration)

            punch_times = [offset + t for t in plan.punch_in_times]
            if not punch_times and style.punch_in_every_seconds > 0:
                t = offset + style.punch_in_every_seconds
                while t < duration - 1:
                    punch_times.append(t)
                    t += style.punch_in_every_seconds * 2
            windows = [(t, min(t + 1.3, duration)) for t in punch_times]

            overlays, avoid = self._headline(row["id"], plan, style, reframes[-1], info, duration, out_dir)
            ass = write_ass(out_dir / f"{row['id']}.ass", build_ass(
                words, style, duration, layout_mode=reframes[-1].mode, watermark=account.watermark,
                caption_y_shift=caption_shift, size_scale=size_scale, split_top_h=seam, avoid=avoid,
            ))
            job = RenderJob(src=media, info=info, pieces=file_pieces, reframes=reframes, ass_path=ass,
                            out_path=out_dir / f"{row['id']}.mp4", style=style, punch_windows=windows,
                            overlays=overlays,
                            # slow push-in keeps the stack look moving between cuts (+~5% over 28 s)
                            drift=0.0018 if style.layout == "stack" else 0.0)
            render(job)
        job.out_path.with_suffix(".json").write_text(json.dumps({
            "layout": [r.mode for r in reframes],
            "face_coverage": [round(r.face_coverage, 2) for r in reframes],
            "variant": row.get("variant"),
            "style": style.model_dump(),
        }))
        return job.out_path

    @staticmethod
    def _headline(clip_id: str, plan: ClipPlan, style: EditStyle, reframe, info, duration: float, out_dir: Path
                  ) -> tuple[list[Overlay], tuple[int, int] | None]:
        """Headline PNG placed for the layout: on the seam (split), above the video band (blur/letterbox),
        or under the app's top bar (full-frame). Returns overlays + the band captions must avoid."""
        if not (style.hook_banner and plan.on_screen_hook.strip()):
            return [], None
        path, h = render_headline(plan.on_screen_hook, style.hook_banner_style, out_dir / f"{clip_id}_headline.png",
                                  quote=plan.quote_line, emoji=style.hook_banner_emoji)
        if reframe.mode == "stack" and reframe.stack:
            cam_y, _, seam, _ = reframe.stack
            if cam_y >= h + 174:
                y = cam_y - h - 24  # headline zone above the cam, below the app's top bar
            else:
                y = seam - h // 2  # cam at the very top: the headline straddles the cam/game seam
        elif reframe.mode == "split":
            # Sit just above the seam, overlapping it slightly: the top of the content panel (a tweet's
            # text, a chart's header) usually carries the context and should stay readable.
            y = reframe.top_h - h + 14
        elif reframe.mode == "blur_pad":
            band_h = int(1080 / max(info.aspect, 0.1))
            y = max(170, (1920 - band_h) // 2 - h - 30)
        else:
            y = 250
        end = duration if style.hook_banner_seconds <= 0 else min(duration, style.hook_banner_seconds)
        persistent = end >= duration - 0.05
        return [Overlay(path=path, y=y, start=0.0, end=end)], ((y, y + h) if persistent else None)

    def clip_media(self, src: dict[str, Any], clip_id: str, start: float, end: float) -> tuple[Path, float]:
        """(video file, where that file starts in the source timeline).

        Full video when we have it (short sources, local files); otherwise download
        just this clip's seconds of the VOD (with a little padding).
        """
        if src.get("media_path") and Path(src["media_path"]).exists():
            return Path(src["media_path"]), 0.0
        a, b = max(0.0, start - 2.0), end + 2.0
        path = dl.download_section(src["url"], source_dir(self.ctx, src["id"]) / "sections", a, b, name=clip_id)
        if src.get("audio_path") and Path(src["audio_path"]).exists():
            exact = refine_offset(path, Path(src["audio_path"]), a)
            if abs(exact - a) > 0.05:
                log.info("section for %s starts at %.2fs, not %.2fs; correcting", clip_id, exact, a)
            a = exact
        return path, a

    # --------------------------------------------------------------------- QA
    def qa(self, account: Account, row: dict[str, Any], path: Path) -> QAResult:
        plan = ClipPlan.model_validate_json(row["plan_json"])
        info = probe(path)
        d = info.duration
        times = [min(0.8, d / 4), d * 0.35, d * 0.7, max(0.0, d - 0.6)]
        frames = grab_frames(path, times, path.parent / f"{row['id']}_qa", width=360, prefix="qa")
        content: list[dict[str, Any]] = [text_block(
            f"Intended hook banner: {plan.on_screen_hook!r}\nTitle: {plan.title!r}\nLength: {d:.1f}s"
        )]
        for f in frames:
            content += [text_block(f"t={float(f.stem.split('_')[-1]):.1f}s"), image_block(f)]
        try:
            return self.ctx.llm.structured(
                agent="qa", account_id=account.id, system=QA_SYSTEM, content=content, schema=QAResult,
                effort=self.ctx.settings.llm.effort_qa, max_tokens=8000,
            )
        finally:
            for f in frames:
                f.unlink(missing_ok=True)

    def _apply_fix(self, account: Account, row: dict[str, Any], verdict: QAResult) -> Path | None:
        self.ctx.event(self.name, f"QA flagged {row['id']}: {verdict.issues} -> {verdict.fix}", account.id)
        style = self.style_for(account, row).model_copy(deep=True)
        if verdict.fix == "switch_to_blur_pad":
            style.layout = "blur_pad"
            return self.render_clip(account, row, style=style)
        if verdict.fix == "move_captions_up":
            return self.render_clip(account, row, caption_shift=-260)
        if verdict.fix == "move_captions_down":
            return self.render_clip(account, row, caption_shift=260)
        if verdict.fix == "shrink_captions":
            return self.render_clip(account, row, size_scale=0.8)
        if verdict.fix == "none":
            return Path(self.ctx.data / "renders" / account.id / f"{row['id']}.mp4")
        return None
