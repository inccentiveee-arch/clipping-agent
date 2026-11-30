"""ffprobe / ffmpeg helpers: media info, scene-cut detection, frame grabs."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


def run(cmd: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-25:])
        raise FFmpegError(f"{cmd[0]} failed ({proc.returncode}):\n{tail}")
    return proc


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_audio: bool

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0

    @property
    def is_vertical(self) -> bool:
        return self.aspect <= 0.7


def probe(path: Path) -> MediaInfo:
    out = run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]).stdout
    data = json.loads(out)
    v = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        raise FFmpegError(f"{path} has no video stream")
    has_audio = any(s.get("codec_type") == "audio" for s in data["streams"])
    num, _, den = (v.get("avg_frame_rate") or "30/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 30.0
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    duration = float(data["format"].get("duration") or v.get("duration") or 0)
    return MediaInfo(duration=duration, width=w, height=h, fps=fps or 30.0, has_audio=has_audio)


_PTS = re.compile(r"pts_time:([0-9.]+)")


def detect_cuts(path: Path, start: float = 0.0, end: float | None = None, threshold: float = 0.3) -> list[float]:
    """Hard-cut timestamps (seconds, relative to `start`) via ffmpeg scene scoring."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-t", f"{max(0.1, end - start):.3f}"]
    cmd += [
        "-i", str(path), "-an",
        "-vf", f"scale=320:-2,select='gt(scene,{threshold})',showinfo",
        "-f", "null", "-",
    ]
    proc = run(cmd)
    return [float(m.group(1)) for line in proc.stderr.splitlines() if "showinfo" in line
            for m in [_PTS.search(line)] if m]


def grab_frames(path: Path, times: list[float], out_dir: Path, width: int = 540, prefix: str = "f") -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, t in enumerate(times):
        p = out_dir / f"{prefix}{i:02d}_{t:07.2f}.jpg"
        run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
            "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(p),
        ])
        if p.exists():
            paths.append(p)
    return paths
