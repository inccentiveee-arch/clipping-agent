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

Mode = Literal["face_crop", "blur_pad", "native"]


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


def sample_faces(path: Path, start: float, end: float, fps: float = 4.0, det_width: int = 640
                 ) -> list[tuple[float, list[tuple[float, float, float]]]]:
    """Returns [(t_rel, [(cx_norm, width_norm, score), ...]), ...]."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    step = max(1, int(round(src_fps / fps)))
    out: list[tuple[float, list[tuple[float, float, float]]]] = []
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
                found = []
                if faces is not None:
                    for f in faces:
                        x, y, fw, fh, score = float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])
                        found.append(((x + fw / 2) / small.shape[1], fw / small.shape[1], score))
                out.append((max(0.0, t_abs - start), found))
            idx += 1
    finally:
        cap.release()
    return out


def _pick_track(samples, jump: float = 0.15) -> list[float | None]:
    """Choose one face per sample, sticking with the current subject unless it disappears."""
    track: list[float | None] = []
    current: float | None = None
    for _, faces in samples:
        if not faces:
            track.append(None)
            continue
        biggest = max(faces, key=lambda f: f[1] * f[2])
        if current is not None:
            near = [f for f in faces if abs(f[0] - current) < jump]
            if near:
                cand = max(near, key=lambda f: f[1] * f[2])
                # Switch only if another face is much more prominent (likely the new speaker shot).
                if biggest[1] > cand[1] * 1.6:
                    cand = biggest
            else:
                cand = biggest
        else:
            cand = biggest
        current = cand[0]
        track.append(current)
    return track


def plan_reframe(path: Path, info: MediaInfo, start: float, end: float, cuts: list[float],
                 force: Literal["auto", "face_crop", "blur_pad"] = "auto") -> ReframePlan:
    if info.is_vertical:
        return ReframePlan(mode="native")
    if force == "blur_pad":
        return ReframePlan(mode="blur_pad")
    crop_w = info.height * 9 / 16
    if crop_w >= info.width * 0.95:
        return ReframePlan(mode="native")

    samples = sample_faces(path, start, end)
    if not samples:
        return ReframePlan(mode="blur_pad")
    track = _pick_track(samples)
    coverage = sum(1 for c in track if c is not None) / len(track)
    if force == "auto" and coverage < 0.5:
        return ReframePlan(mode="blur_pad", face_coverage=coverage)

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
