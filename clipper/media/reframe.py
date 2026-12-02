"""Horizontal -> vertical reframing with face tracking.

Samples the clip at a few fps, finds the primary face with OpenCV's YuNet
detector, and produces piecewise-constant crop positions that change only at
shot cuts or when the speaker clearly moves. Constant crops within a shot look
like a human editor's reframe; continuous tracking looks jittery.

Falls back to a blurred-background layout when faces are rare (gameplay, screen
recordings, b-roll heavy footage).
"""

from __future__ import annotations

import logging
import statistics
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..config import MODELS_DIR
from .probe import MediaInfo

log = logging.getLogger(__name__)

YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

Mode = Literal["face_crop", "blur_pad", "native", "split", "stack"]

# Split layout (facecam on top, gameplay / chart below) on the 1080x1920 canvas. The top panel's
# height comes from EditStyle.split_cam_share (TJR's own clips use ~52%); this is the default.
SPLIT_TOP_H = 960
# A face narrower than this (fraction of frame width) that never moves is a facecam overlay.
FACECAM_MAX_WIDTH = 0.13


@dataclass
class CropSegment:
    t0: float  # seconds, relative to piece start
    t1: float
    cx: float  # normalized horizontal center of the crop window (0..1)


@dataclass
class ReframePlan:
    mode: Mode
    segments: list[CropSegment] = field(default_factory=list)
    face_coverage: float = 0.0
    cam_box: tuple[float, float, float, float] | None = None  # split: facecam crop (x, y, w, h), normalized
    content_cx: float = 0.5                                     # split: center of the content crop
    content_box: tuple[float, float, float, float] | None = None  # split: explicit content region (x, y, w, h)
    top_h: int = SPLIT_TOP_H                                    # split: facecam panel height on the canvas
    # stack: (cam_y, cam_h, content_y, content_h) on the 1080x1920 canvas. Full-width cam and content
    # panels stacked over a blurred background, leaving room above for the headline.
    stack: tuple[int, int, int, int] | None = None

    @property
    def bottom_h(self) -> int:
        return 1920 - self.top_h

    def stack_boxes(self, src_w: int, src_h: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        """Pixel crops for the stack layout's cam and content panels."""
        assert self.cam_box is not None and self.stack is not None
        _, cam_h, _, content_h = self.stack
        cam = self._fit(self.cam_box, src_w, src_h, 1080 / cam_h)
        if self.content_box is not None:
            return cam, self._fit(self.content_box, src_w, src_h, 1080 / content_h)
        # Default: the screen beside the facecam overlay, so the streamer isn't shown twice.
        x, _, w, _ = self.cam_box
        region = (x + w, 0.0, 1.0 - (x + w), 1.0) if x + w / 2 < 0.5 else (0.0, 0.0, x, 1.0)
        if region[2] < 0.4:  # cam isn't an overlay in a corner: use the whole frame
            region = (0.0, 0.0, 1.0, 1.0)
        return cam, self._fit(region, src_w, src_h, 1080 / content_h, inside=True)

    @staticmethod
    def _fit(box: tuple[float, float, float, float], src_w: int, src_h: int, aspect: float,
             inside: bool = False) -> tuple[int, int, int, int]:
        """Pixel crop around `box` (normalized) with exactly `aspect` (w/h), kept inside the frame.

        inside=False grows the box to the aspect (shows everything in it); inside=True shrinks it
        (never shows anything outside it, e.g. the facecam next to the game area)."""
        x, y, w, h = box[0] * src_w, box[1] * src_h, box[2] * src_w, box[3] * src_h
        cx, cy = x + w / 2, y + h / 2
        if (w / h > aspect) != inside:
            h = w / aspect
        else:
            w = h * aspect
        if w > src_w:
            w, h = src_w, src_w / aspect
        if h > src_h:
            h, w = src_h, src_h * aspect
        x0 = min(max(0.0, cx - w / 2), src_w - w)
        y0 = min(max(0.0, cy - h / 2), src_h - h)
        return int(x0) // 2 * 2, int(y0) // 2 * 2, int(w) // 2 * 2, int(h) // 2 * 2

    def split_boxes(self, src_w: int, src_h: int) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        """Pixel crops (x, y, w, h) for the top (cam) and bottom (content) panels."""
        assert self.cam_box is not None
        cam = self._fit(self.cam_box, src_w, src_h, 1080 / self.top_h)
        if self.content_box is not None:
            return cam, self._fit(self.content_box, src_w, src_h, 1080 / self.bottom_h)
        gw = min(src_w, int(src_h * 1080 / self.bottom_h)) // 2 * 2
        gx = int(max(0, min(src_w - gw, self.content_cx * src_w - gw / 2))) // 2 * 2
        return cam, (gx, 0, gw, src_h // 2 * 2)

    def x_expr(self, src_w: int, crop_w: int) -> str:
        """ffmpeg crop x expression (evaluated per frame, t = piece-local seconds)."""
        def px(cx: float) -> int:
            return int(max(0, min(src_w - crop_w, round(cx * src_w - crop_w / 2))))

        if not self.segments:
            return str(px(0.5))
        expr = str(px(self.segments[-1].cx))
        for seg in reversed(self.segments[:-1]):
            expr = f"if(lt(t,{seg.t1:.3f}),{px(seg.cx)},{expr})"
        return expr


_detector_lock = threading.Lock()


def _make_detector(w: int, h: int):
    import cv2

    return cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (w, h), score_threshold=0.7, nms_threshold=0.3, top_k=20)


Face = tuple[float, float, float, float, float]  # (cx, cy, w, h, score), normalized to the frame


def sample_faces(path: Path, start: float, end: float, fps: float = 4.0, det_width: int = 960,
                 thumbs: list | None = None) -> list[tuple[float, list[Face]]]:
    """Returns [(t_rel, [(cx, cy, w, h, score), ...]), ...] with coordinates normalized to the frame.

    det_width 960 keeps small facecam overlays (often ~70 px wide in a 1080p stream) detectable.
    If `thumbs` is a list, a 320-px-wide grayscale copy of each sampled frame is appended to it,
    used to tell a live face from a photo (see drop_static_faces).
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = max(1, int(round(src_fps / fps)))
    out: list[tuple[float, list[Face]]] = []
    detector = None
    idx = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            t_abs = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t_abs > end:
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                h, w = frame.shape[:2]
                scale = det_width / w
                small = cv2.resize(frame, (det_width, int(h * scale)))
                if detector is None:
                    detector = _make_detector(small.shape[1], small.shape[0])
                with _detector_lock:
                    _, faces = detector.detect(small)
                found: list[Face] = []
                if faces is not None:
                    sw, sh = small.shape[1], small.shape[0]
                    for f in faces:
                        x, y, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
                        found.append(((x + fw / 2) / sw, (y + fh / 2) / sh, fw / sw, fh / sh, score))
                out.append((max(0.0, t_abs - start), found))
                if thumbs is not None:
                    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    thumbs.append(cv2.resize(g, (320, int(320 * h / w))))
            idx += 1
    finally:
        cap.release()
    return out


def default_stack(cam_share: float = 0.26, content_share: float | None = None, top: int = 0
                  ) -> tuple[int, int, int, int]:
    """Stack geometry (cam_y, cam_h, content_y, content_h).

    Default: a short full-width cam at the very top and the game/screen filling the rest of the frame
    (the headline sits on the seam). With `top` > 0 and a `content_share`, both panels float over a
    blurred background with a headline zone above the cam."""
    cam_h = int(1920 * cam_share) // 2 * 2
    content_h = 1920 - top - cam_h if content_share is None else int(1920 * content_share) // 2 * 2
    return (top, cam_h, top + cam_h, content_h)


def drop_static_faces(samples: list[tuple[float, list[Face]]], thumbs: list, min_motion: float = 1.2,
                      radius: float = 0.04) -> list[tuple[float, list[Face]]]:
    """Remove faces that never move: photos in a tweet or thumbnail, posters, profile pictures.

    Detections are grouped by position. For each group, the mean pixel change inside its box between
    consecutive samples is measured; a live webcam always changes (motion, sensor noise), a still
    image doesn't. Groups below `min_motion` (0-255 scale) are dropped from every sample.
    """
    if len(thumbs) != len(samples) or len(samples) < 3:
        return samples
    groups: list[dict] = []
    for i, (_, faces) in enumerate(samples):
        for f in faces:
            g = next((g for g in groups if abs(g["cx"] - f[0]) < radius and abs(g["cy"] - f[1]) < radius), None)
            if g is None:
                g = {"cx": f[0], "cy": f[1], "faces": []}
                groups.append(g)
            g["faces"].append((i, f))
    th, tw = thumbs[0].shape[:2]
    static: list[dict] = []
    for g in groups:
        idxs = sorted({i for i, _ in g["faces"]})
        if len(idxs) < 3:
            continue
        cx, cy = np.median([f[0] for _, f in g["faces"]]), np.median([f[1] for _, f in g["faces"]])
        fw, fh = np.median([f[2] for _, f in g["faces"]]), np.median([f[3] for _, f in g["faces"]])
        x0, x1 = int(max(0, (cx - fw / 2) * tw)), int(min(tw, (cx + fw / 2) * tw)) + 1
        y0, y1 = int(max(0, (cy - fh / 2) * th)), int(min(th, (cy + fh / 2) * th)) + 1
        diffs = [float(np.mean(np.abs(thumbs[a][y0:y1, x0:x1].astype(np.int16)
                                      - thumbs[b][y0:y1, x0:x1].astype(np.int16))))
                 for a, b in zip(idxs, idxs[1:]) if b - a <= 2]
        if diffs and float(np.median(diffs)) < min_motion:
            static.append(g)
    if not static:
        return samples

    def is_static(f: Face) -> bool:
        return any(abs(g["cx"] - f[0]) < radius and abs(g["cy"] - f[1]) < radius for g in static)

    return [(t, [f for f in faces if not is_static(f)]) for t, faces in samples]


def _pick_track(samples, jump: float = 0.15) -> list[Face | None]:
    """Choose one face per sample, sticking with the current subject unless it disappears."""
    track: list[Face | None] = []
    current: float | None = None
    for _, faces in samples:
        if not faces:
            track.append(None)
            continue
        biggest = max(faces, key=lambda f: f[2] * f[4])
        if current is not None:
            near = [f for f in faces if abs(f[0] - current) < jump]
            if near:
                cand = max(near, key=lambda f: f[2] * f[4])
                # Switch only if another face is much more prominent (likely the new speaker shot).
                if biggest[2] > cand[2] * 1.6:
                    cand = biggest
            else:
                cand = biggest
        else:
            cand = biggest
        current = cand[0]
        track.append(cand)
    return track


def _facecam_box(faces: list[Face], src_aspect: float, top_h: int = SPLIT_TOP_H
                 ) -> tuple[float, float, float, float]:
    """Crop around a facecam overlay with the top panel's aspect, framed tight on the face (reactions sell)."""
    cx = float(np.median([f[0] for f in faces]))
    cy = float(np.median([f[1] for f in faces]))
    fw = float(np.median([f[2] for f in faces]))
    panel_aspect = 1080 / top_h
    w = min(1.0, fw * 2.8)                 # face plus a little shoulder
    h = min(1.0, w * src_aspect / panel_aspect)
    w = h * panel_aspect / src_aspect      # keep the exact panel aspect after clamping
    x = min(max(0.0, cx - w / 2), 1.0 - w)
    y = min(max(0.0, cy - h * 0.42), 1.0 - h)
    return (x, y, w, h)


def is_facecam(faces: list[Face]) -> bool:
    """Small face that stays put = a facecam overlay on top of gameplay / a chart / a screen."""
    if len(faces) < 4:
        return False
    widths = [f[2] for f in faces]
    return (float(np.median(widths)) < FACECAM_MAX_WIDTH
            and float(np.std([f[0] for f in faces])) < 0.03
            and float(np.std([f[1] for f in faces])) < 0.04)


def plan_reframe(path: Path, info: MediaInfo, start: float, end: float, cuts: list[float],
                 force: Literal["auto", "face_crop", "blur_pad", "split", "stack"] = "auto",
                 split_top_h: int = SPLIT_TOP_H,
                 cam_box: tuple[float, float, float, float] | None = None,
                 content_box: tuple[float, float, float, float] | None = None,
                 stack: tuple[int, int, int, int] | None = None) -> ReframePlan:
    """cam_box: a known facecam region (from the source's config) skips detection and splits on it.
    content_box: the region to show in the bottom panel (e.g. a tweet or chart the streamer is reacting to).
    stack: panel geometry for force="stack" (cam_y, cam_h, content_y, content_h)."""
    if info.is_vertical:
        return ReframePlan(mode="native")
    if force == "blur_pad":
        return ReframePlan(mode="blur_pad")
    if force == "stack":
        geo = stack or default_stack()
        box = cam_box
        if box is None:
            thumbs: list = []
            seen = [f for f in _pick_track(drop_static_faces(sample_faces(path, start, end, thumbs=thumbs), thumbs))
                    if f is not None]
            if not seen:
                return ReframePlan(mode="blur_pad")
            box = _facecam_box(seen, info.aspect, geo[1])
        return ReframePlan(mode="stack", face_coverage=1.0, cam_box=tuple(box),
                           content_box=tuple(content_box) if content_box else None, stack=geo)
    if cam_box is not None and force in ("auto", "split"):
        return ReframePlan(mode="split", face_coverage=1.0, cam_box=tuple(cam_box), top_h=split_top_h,
                           content_box=tuple(content_box) if content_box else None)
    crop_w = info.height * 9 / 16
    if crop_w >= info.width * 0.95:
        return ReframePlan(mode="native")

    thumbs: list = []
    samples = sample_faces(path, start, end, thumbs=thumbs)
    if not samples:
        return ReframePlan(mode="blur_pad")
    samples = drop_static_faces(samples, thumbs)
    picked = _pick_track(samples)
    seen = [f for f in picked if f is not None]
    coverage = len(seen) / len(picked)
    facecam = is_facecam(seen)
    if force == "split" or (force == "auto" and facecam and coverage >= 0.5):
        if not seen:
            return ReframePlan(mode="blur_pad", face_coverage=coverage)
        return ReframePlan(mode="split", face_coverage=coverage, cam_box=_facecam_box(seen, info.aspect, split_top_h),
                           top_h=split_top_h, content_box=tuple(content_box) if content_box else None)
    if force == "auto" and coverage < 0.5:
        return ReframePlan(mode="blur_pad", face_coverage=coverage)
    track = [f[0] if f is not None else None for f in picked]

    # Fill gaps with the last known position (or the next one at the start).
    filled: list[float] = []
    last = next((c for c in track if c is not None), 0.5)
    for c in track:
        last = c if c is not None else last
        filled.append(last)
    times = [t for t, _ in samples]
    duration = end - start

    # Boundaries: shot cuts + sustained subject moves.
    bounds = sorted({0.0, *[c for c in cuts if 0.2 < c < duration - 0.2]})
    segments: list[CropSegment] = []
    for i, b0 in enumerate(bounds):
        b1 = bounds[i + 1] if i + 1 < len(bounds) else duration
        vals = [cx for t, cx in zip(times, filled) if b0 <= t < b1]
        if not vals:
            vals = [filled[min(range(len(times)), key=lambda k: abs(times[k] - b0))]]
        segments.extend(_split_on_moves(b0, b1, [t for t in times if b0 <= t < b1] or [b0], vals))

    # Merge neighbours whose crop barely differs (prevents micro-jumps).
    merged: list[CropSegment] = []
    for s in segments:
        if merged and abs(merged[-1].cx - s.cx) < 0.03:
            prev = merged[-1]
            merged[-1] = CropSegment(prev.t0, s.t1, (prev.cx + s.cx) / 2)
        else:
            merged.append(s)
    return ReframePlan(mode="face_crop", segments=merged, face_coverage=coverage)


def _split_on_moves(t0: float, t1: float, times: list[float], vals: list[float],
                    move: float = 0.12, hold: float = 1.0) -> list[CropSegment]:
    """Within one shot, start a new crop segment when the subject moves > `move` for > `hold` seconds."""
    if len(vals) < 3:
        return [CropSegment(t0, t1, statistics.median(vals))]
    out: list[CropSegment] = []
    seg_start, seg_vals = t0, [vals[0]]
    anchor = vals[0]
    pending_since: float | None = None
    for t, v in zip(times[1:], vals[1:]):
        if abs(v - anchor) > move:
            pending_since = pending_since if pending_since is not None else t
            if t - pending_since >= hold:
                out.append(CropSegment(seg_start, pending_since, float(np.median(seg_vals))))
                seg_start, seg_vals, anchor, pending_since = pending_since, [v], v, None
                continue
        else:
            pending_since = None
        seg_vals.append(v)
    out.append(CropSegment(seg_start, t1, float(np.median(seg_vals))))
    return out
