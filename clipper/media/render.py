"""Render a vertical 1080x1920 clip with ffmpeg.

Pipeline per clip: trim one or more pieces (an optional cold-open teaser and the
main segment) -> reframe each piece (face crop / blurred background / split / stack) ->
concat -> emphasis punch-ins (facecam panel only in two-panel layouts) -> headline + captions ->
optional progress bar -> loudness normalized to -14 LUFS (platform target).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from ..config import FONTS_DIR
from ..schemas import EditStyle
from .probe import MediaInfo, run
from .overlay import Overlay
from .reframe import ReframePlan

log = logging.getLogger(__name__)

OUT_W, OUT_H, FPS = 1080, 1920, 30


@dataclass
class RenderJob:
    src: Path
    info: MediaInfo
    pieces: list[tuple[float, float]]
    reframes: list[ReframePlan]
    ass_path: Path | None
    out_path: Path
    style: EditStyle
    punch_windows: list[tuple[float, float]] = field(default_factory=list)  # output timeline
    overlays: list[Overlay] = field(default_factory=list)                   # headline PNGs
    preset: str = "medium"
    crf: int = 20

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in self.pieces)


def _escape_filter_path(p: Path) -> str:
    s = str(p.resolve())
    return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'").replace(",", "\\,")


def _hex(c: str) -> str:
    c = (c or "#FFFFFF").lstrip("#")
    return f"0x{c.upper() if len(c) == 6 else 'FFFFFF'}"


def _piece_video_chain(i: int, info: MediaInfo, plan: ReframePlan, style: EditStyle) -> str:
    base = f"[{i}:v]setpts=PTS-STARTPTS"
    if plan.mode == "face_crop":
        crop_w = int(info.height * 9 / 16) // 2 * 2
        x = plan.x_expr(info.width, crop_w)
        return (
            f"{base},crop={crop_w}:{info.height // 2 * 2}:'{x}':0,"
            f"scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1,fps={FPS}[v{i}]"
        )
    if plan.mode == "split":
        (cx, cy, cw, ch), (gx, gy, gw, gh) = plan.split_boxes(info.width, info.height)
        return (
            f"{base},split=2[cam{i}][game{i}];"
            f"[cam{i}]crop={cw}:{ch}:{cx}:{cy},scale={OUT_W}:{plan.top_h}:flags=lanczos,setsar=1[camp{i}];"
            f"[game{i}]crop={gw}:{gh}:{gx}:{gy},scale={OUT_W}:{plan.bottom_h}:flags=lanczos,setsar=1[gamep{i}];"
            f"[camp{i}][gamep{i}]vstack=inputs=2,setsar=1,fps={FPS}[v{i}]"
        )
    if plan.mode == "stack":
        cam_y, cam_h, content_y, content_h = plan.stack
        (cx, cy, cw, ch), (gx, gy, gw, gh) = plan.stack_boxes(info.width, info.height)
        if cam_y == 0 and content_y == cam_h and content_y + content_h == OUT_H:  # panels fill the frame
            return (
                f"{base},split=2[cam{i}][game{i}];"
                f"[cam{i}]crop={cw}:{ch}:{cx}:{cy},scale={OUT_W}:{cam_h}:flags=lanczos,setsar=1[camp{i}];"
                f"[game{i}]crop={gw}:{gh}:{gx}:{gy},scale={OUT_W}:{content_h}:flags=lanczos,setsar=1[gamep{i}];"
                f"[camp{i}][gamep{i}]vstack=inputs=2,setsar=1,fps={FPS}[v{i}]"
            )
        return (
            f"{base},split=3[bg{i}][cam{i}][game{i}];"
            f"[bg{i}]crop={gw}:{gh}:{gx}:{gy},scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
            f"crop={OUT_W}:{OUT_H},boxblur=30:5,eq=brightness=-0.28:saturation=1.15[bgb{i}];"
            f"[cam{i}]crop={cw}:{ch}:{cx}:{cy},scale={OUT_W}:{cam_h}:flags=lanczos,setsar=1[camp{i}];"
            f"[game{i}]crop={gw}:{gh}:{gx}:{gy},scale={OUT_W}:{content_h}:flags=lanczos,setsar=1[gamep{i}];"
            f"[bgb{i}][camp{i}]overlay=0:{cam_y}[s1{i}];[s1{i}][gamep{i}]overlay=0:{content_y},"
            f"setsar=1,fps={FPS}[v{i}]"
        )
    if plan.mode == "native":
        return (
            f"{base},scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,fps={FPS}[v{i}]"
        )
    if style.pad_background == "black":  # letterbox: full frame centered on black (fan-page look)
        return (
            f"{base},scale={OUT_W}:-2:flags=lanczos,pad={OUT_W}:{OUT_H}:(ow-iw)/2:(oh-ih)/2:black,"
            f"setsar=1,fps={FPS}[v{i}]"
        )
    # blur_pad: full frame centered over a blurred, zoomed copy of itself
    return (
        f"{base},split=2[bg{i}][fg{i}];"
        f"[bg{i}]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{OUT_H},"
        f"boxblur=28:4,eq=brightness=-0.10:saturation=1.1[bgb{i}];"
        f"[fg{i}]scale={OUT_W}:-2:flags=lanczos[fgs{i}];"
        f"[bgb{i}][fgs{i}]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={FPS}[v{i}]"
    )


def _panel(r: ReframePlan) -> tuple[int, int] | None:
    """(y, height) of a two-panel layout's facecam panel; None for one-panel layouts."""
    if r.mode == "stack" and r.stack:
        return (r.stack[0], r.stack[1])
    if r.mode == "split":
        return (0, r.top_h)
    return None


def _punch_groups(job: "RenderJob") -> dict[tuple[int, int] | None, list[tuple[float, float]]]:
    """Punch windows grouped by what they zoom: the facecam panel of the piece they start in, or (None)
    the whole frame for one-panel pieces (a full-screen camera)."""
    starts, t = [], 0.0
    for a, b in job.pieces:
        starts.append(t)
        t += b - a
    groups: dict[tuple[int, int] | None, list[tuple[float, float]]] = {}
    for w in job.punch_windows:
        i = max((k for k, s in enumerate(starts) if s <= w[0] + 1e-6), default=0)
        end = starts[i + 1] if i + 1 < len(starts) else job.duration
        groups.setdefault(_panel(job.reframes[i]), []).append((w[0], min(w[1], end)))  # never zoom across a cut
    return groups


def build_command(job: RenderJob) -> list[str]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    for a, b in job.pieces:
        cmd += ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(job.src)]
    n = len(job.pieces)
    silent_base = n
    if not job.info.has_audio:
        for a, b in job.pieces:
            cmd += ["-f", "lavfi", "-t", f"{b - a:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    for ov in job.overlays:
        cmd += ["-loop", "1", "-t", f"{job.duration:.3f}", "-i", str(ov.path)]

    chains = []
    for i, plan in enumerate(job.reframes):
        chains.append(_piece_video_chain(i, job.info, plan, job.style))
        a_in = f"{i}:a" if job.info.has_audio else f"{silent_base + i}:a"
        chains.append(f"[{a_in}]asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo[a{i}]")
    if n > 1:
        chains.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vc][ac]")
    else:
        chains.append("[v0]null[vc]")
        chains.append("[a0]anull[ac]")

    v = "vc"
    zoom = job.style.punch_in_zoom
    if zoom and zoom > 1.001 and job.punch_windows:
        # Emphasis punch-ins: a held zoom during each window, no continuous motion (zoompan snaps to whole
        # pixels, so slow zooms wobble). In two-panel layouts only the facecam panel zooms; zooming the whole
        # frame would shift the cam/content seam under the headline and the layout would visibly jump.
        # A clip that cuts between layouts zooms the cam panel in its two-panel parts and the whole frame in
        # its full-camera parts: one pass per kind, each only active inside its own windows.
        for g, (panel, windows) in enumerate(_punch_groups(job).items()):
            cond = "+".join(f"between(in/{FPS},{a:.2f},{b:.2f})" for a, b in windows)
            zp = f"zoompan=z='if({cond},{zoom:.3f},1)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1"
            if panel:
                y, h = panel
                chains.append(f"[{v}]split=2[vbase{g}][vtop{g}];[vtop{g}]crop={OUT_W}:{h}:0:{y},{zp}:s={OUT_W}x{h}"
                              f":fps={FPS}[vtopz{g}];[vbase{g}][vtopz{g}]overlay=0:{y}[vz{g}]")
            else:
                chains.append(f"[{v}]{zp}:s={OUT_W}x{OUT_H}:fps={FPS}[vz{g}]")
            v = f"vz{g}"
    overlay_base = len(job.pieces) * (1 if job.info.has_audio else 2)
    for k, ov in enumerate(job.overlays):
        idx = overlay_base + k
        chains.append(
            f"[{v}][{idx}:v]overlay=x=(W-w)/2:y={ov.y}:enable='between(t,{ov.start:.2f},{ov.end:.2f})'[vo{k}]"
        )
        v = f"vo{k}"
    if job.ass_path:
        chains.append(
            f"[{v}]ass=filename='{_escape_filter_path(job.ass_path)}':fontsdir='{_escape_filter_path(FONTS_DIR)}'[vs]"
        )
        v = "vs"
    if job.style.progress_bar:
        dur = max(0.1, job.duration)
        chains.append(
            f"[{v}]drawbox=x=0:y={OUT_H - 14}:w='iw*t/{dur:.3f}':h=14:color={_hex(job.style.progress_bar_color)}@0.95"
            f":t=fill[vp]"
        )
        v = "vp"
    chains.append(f"[{v}]format=yuv420p[vout]")
    # Streams swing from mumbling to screaming: compress first so speech stays audible and screams don't
    # blow out, then normalize to the platforms' -14 LUFS.
    chains.append("[ac]acompressor=threshold=0.1:ratio=4:attack=5:release=200:makeup=2,"
                  "loudnorm=I=-14:TP=-1.5:LRA=9,aresample=48000[aout]")

    cmd += [
        "-filter_complex", ";".join(chains),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", job.preset, "-crf", str(job.crf), "-profile:v", "high",
        "-r", str(FPS), "-g", str(FPS * 2),
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
        "-movflags", "+faststart",
        "-t", f"{job.duration:.3f}",
        str(job.out_path),
    ]
    return cmd


def render(job: RenderJob) -> Path:
    job.out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(job)
    log.debug("ffmpeg: %s", " ".join(cmd))
    run(cmd, timeout=1800)
    return job.out_path
