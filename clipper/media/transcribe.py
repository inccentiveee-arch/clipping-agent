"""Word-level transcription (faster-whisper), cached as JSON next to the media."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..config import WhisperSettings

log = logging.getLogger(__name__)


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    language: str
    words: list[Word] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)

    # -- serialization -------------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({"language": self.language, "words": [asdict(w) for w in self.words],
                           "segments": [asdict(s) for s in self.segments]})

    @classmethod
    def from_json(cls, s: str) -> "Transcript":
        d = json.loads(s)
        return cls(d["language"], [Word(**w) for w in d["words"]], [Segment(**g) for g in d["segments"]])

    # -- queries -------------------------------------------------------------
    def words_between(self, start: float, end: float) -> list[Word]:
        return [w for w in self.words if w.end > start and w.start < end]

    def text_between(self, start: float, end: float) -> str:
        return " ".join(w.text for w in self.words_between(start, end)).strip()

    def timestamped(self, start: float = 0.0, end: float | None = None, max_chars: int | None = None) -> str:
        """Lines of `[mm:ss.s] text` per segment, for prompting."""
        lines = []
        for s in self.segments:
            if s.end < start or (end is not None and s.start > end):
                continue
            lines.append(f"[{s.start:7.1f}-{s.end:7.1f}] {s.text.strip()}")
        out = "\n".join(lines)
        if max_chars and len(out) > max_chars:
            out = out[:max_chars] + "\n[... transcript truncated ...]"
        return out

    def first_word_time(self) -> float | None:
        return self.words[0].start if self.words else None

    def words_per_second(self, start: float = 0.0, end: float | None = None) -> float:
        ws = self.words_between(start, end if end is not None else 1e9)
        if len(ws) < 2:
            return 0.0
        span = ws[-1].end - ws[0].start
        return len(ws) / span if span > 0 else 0.0

    def longest_pause(self, start: float = 0.0, end: float | None = None) -> float:
        ws = self.words_between(start, end if end is not None else 1e9)
        return max((b.start - a.end for a, b in zip(ws, ws[1:])), default=0.0)

    def snap_start(self, t: float) -> float:
        """Move t to just before the start of the word it falls in (or the next word)."""
        for w in self.words:
            if w.end > t:
                return max(0.0, w.start - 0.08)
        return t

    def snap_end(self, t: float, tolerance: float = 1.5) -> float:
        """Prefer ending on sentence punctuation within `tolerance` seconds, else end of the word at t."""
        best = None
        for w in self.words:
            if w.end < t - tolerance:
                continue
            if w.start > t + tolerance:
                break
            if w.text.rstrip().endswith((".", "!", "?")):
                if best is None or abs(w.end - t) < abs(best - t):
                    best = w.end
        if best is not None:
            return best + 0.15
        for w in self.words:
            if w.start <= t <= w.end + 0.05:
                return w.end + 0.1
        return t


_model = None
_model_key: tuple | None = None
_model_lock = threading.Lock()


def _get_model(settings: WhisperSettings):
    global _model, _model_key
    key = (settings.model, settings.device, settings.compute_type)
    with _model_lock:
        if _model is None or _model_key != key:
            from faster_whisper import WhisperModel

            log.info("loading whisper model %s (%s/%s)", *key)
            _model = WhisperModel(settings.model, device=settings.device, compute_type=settings.compute_type)
            _model_key = key
        return _model


_transcribe_lock = threading.Lock()


def load_audio(path: Path, sr: int = 16000):
    """16 kHz mono float32 samples, decoded with ffmpeg.

    faster-whisper's own decoder goes through PyAV, and newer PyAV releases reject an argument
    faster-whisper passes (`metadata_errors`). ffmpeg is already required, so decode with it instead.
    """
    import subprocess

    import numpy as np

    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
         "-f", "f32le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"could not decode audio from {path}: {proc.stderr.decode(errors='ignore')[-300:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe(path: Path, settings: WhisperSettings, language: str | None = None,
               cache: Path | None = None) -> Transcript:
    cache = cache or Path(str(path) + ".words.json")
    if cache.exists():
        return Transcript.from_json(cache.read_text())
    model = _get_model(settings)
    audio = load_audio(path)
    with _transcribe_lock:  # one decode at a time; the model already uses all cores
        segments, info = model.transcribe(
            audio, language=language, word_timestamps=True, vad_filter=True, beam_size=5
        )
        segs: list[Segment] = []
        words: list[Word] = []
        for s in segments:
            segs.append(Segment(float(s.start), float(s.end), s.text.strip()))
            for w in s.words or []:
                t = w.word.strip()
                if t:
                    words.append(Word(float(w.start), float(w.end), t))
    tr = Transcript(language=info.language, words=words, segments=segs)
    cache.write_text(tr.to_json())
    return tr


def transcribe_windows(audio: Path, windows: list[tuple[float, float]], settings: WhisperSettings,
                       cache_dir: Path, language: str | None = None) -> Transcript:
    """Transcribe only [start, end] windows of a long recording; timestamps stay in the original timeline."""
    from .probe import run

    cache_dir.mkdir(parents=True, exist_ok=True)
    words: list[Word] = []
    segs: list[Segment] = []
    lang = language or "en"
    for a, b in sorted(windows):
        wav = cache_dir / f"w_{int(a)}_{int(b)}.wav"
        cache = cache_dir / f"w_{int(a)}_{int(b)}.json"
        if not cache.exists():
            run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{a:.2f}", "-t", f"{b - a:.2f}",
                 "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", str(wav)])
        tr = transcribe(wav, settings, language=language, cache=cache)
        wav.unlink(missing_ok=True)
        lang = tr.language
        words += [Word(w.start + a, w.end + a, w.text) for w in tr.words]
        segs += [Segment(s.start + a, s.end + a, s.text) for s in tr.segments]
    words.sort(key=lambda w: w.start)
    segs.sort(key=lambda s: s.start)
    return Transcript(language=lang, words=words, segments=segs)
