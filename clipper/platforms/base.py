"""Common interface for posting targets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class NotConfigured(RuntimeError):
    """Credentials for this page/platform aren't set up yet (run `clipper auth ...`)."""


class PermanentPostError(RuntimeError):
    """The platform rejected the post in a way retrying won't fix."""


@dataclass
class PostResult:
    remote_id: str
    url: str


@dataclass
class Stats:
    views: int | None = None
    likes: int | None = None
    comments: int | None = None
    shares: int | None = None
    avg_view_pct: float | None = None
    avg_watch_seconds: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PostRequest:
    video: Path
    title: str
    description: str
    hashtags: list[str]

    def caption(self, limit: int = 2200) -> str:
        tags = " ".join(h if h.startswith("#") else f"#{h}" for h in self.hashtags)
        text = f"{self.description.strip()}\n\n{tags}".strip()
        return text[:limit]


class PlatformClient(Protocol):
    platform: str

    def upload(self, req: PostRequest) -> PostResult: ...

    def stats(self, remote_ids: list[str]) -> dict[str, Stats]: ...
