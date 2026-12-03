"""Configuration: global settings plus one block per clipping page (account).

Everything lives in a single YAML file (config/config.yaml). Adding a page is
config-only: append another entry under `accounts:` and the whole team picks it up.
Secrets (API keys, OAuth tokens) never go in this file; see .env.example and
`clipper auth ...`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

# App root (holds assets/, config/, data/). Override with CLIPPER_HOME for non-editable installs.
REPO_ROOT = Path(os.environ.get("CLIPPER_HOME") or Path(__file__).resolve().parent.parent)
ASSETS_DIR = REPO_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
MODELS_DIR = ASSETS_DIR / "models"

Platform = Literal["youtube", "tiktok", "instagram"]


STREAM_KINDS = ("twitch", "kick", "youtube_streams")


class Source(BaseModel):
    """Long-form content you are authorized to clip (a streamer or creator you clip for)."""

    name: str
    url: str = Field(description="Channel URL (Twitch / Kick / YouTube), playlist or video URL, or a local folder")
    kind: Literal["twitch", "kick", "youtube_streams", "youtube_channel", "playlist", "video", "local_dir"] = (
        "youtube_channel"
    )
    authorization: str = Field(
        description="How you're allowed to clip this creator, e.g. 'Whop campaign: <name>' or 'direct agreement'"
    )
    max_age_days: int = 30
    min_minutes: float = 4.0
    # Campaign rules. required_in_caption strings are added to every caption that lacks them
    # (e.g. ["Lacy", "#LACY"]); campaign_rules is passed to the producer as instructions.
    required_in_caption: list[str] = Field(default_factory=list)
    campaign_rules: str = ""
    # Where the streamer's facecam overlay sits in their stream layout, as [x, y, w, h] fractions of the
    # frame (e.g. [0.06, 0.0, 0.2, 0.29] = top-left). Set once per streamer; skips face detection, which
    # can be fooled by faces in images on screen.
    facecam_box: list[float] | None = None
    # Optional: the part of the frame to show as the game/screen panel, same format. Default: the
    # screen beside the facecam overlay.
    content_box: list[float] | None = None

    @field_validator("facecam_box", "content_box")
    @classmethod
    def _box(cls, v: list[float] | None, info) -> list[float] | None:
        if v is not None:
            if len(v) != 4 or not all(0 <= x <= 1 for x in v) or v[2] <= 0 or v[3] <= 0:
                raise ValueError(f"{info.field_name} must be [x, y, w, h], each a fraction of the frame between 0 and 1")
        return v

    @property
    def is_stream(self) -> bool:
        return self.kind in STREAM_KINDS

    def listing_url(self) -> str:
        u = self.url.rstrip("/")
        if self.kind == "twitch" and "/videos" not in u:
            return f"{u}/videos?filter=archives&sort=time"
        if self.kind == "kick" and not u.endswith("/videos"):
            return f"{u}/videos"
        return self.url

    def buzz_url(self) -> str | None:
        """Where the community's own top clips of this streamer live (what viewers found clip-worthy)."""
        u = self.url.rstrip("/").removesuffix("/videos")
        if self.kind == "twitch":
            return f"{u}/clips?filter=clips&range=7d"
        if self.kind == "kick":
            return f"{u}/clips"
        return None

    @field_validator("authorization")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("every source needs an authorization note; only clip creators who allow it")
        return v


class PlatformTarget(BaseModel):
    platform: Platform
    enabled: bool = True
    # TikTok apps that haven't passed TikTok's audit can only post SELF_ONLY.
    tiktok_privacy_level: str = "PUBLIC_TO_EVERYONE"
    youtube_privacy: Literal["public", "unlisted", "private"] = "public"
    youtube_category_id: str = "22"


class Account(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    display_name: str
    niche: str
    audience: str = ""
    language: str = "en"
    timezone: str | None = None
    niche_keywords: list[str] = Field(default_factory=list)
    competitor_accounts: list[str] = Field(
        default_factory=list, description="Profile URLs of top clipping pages in this niche (TikTok/YouTube)"
    )
    sources: list[Source]
    platforms: list[PlatformTarget]
    posts_per_day: int = 2
    posting_windows: list[str] = Field(default_factory=lambda: ["11:30-13:30", "18:00-21:30"])
    always_hashtags: list[str] = Field(default_factory=list)
    watermark: str = ""
    min_clip_seconds: int = 15
    max_clip_seconds: int = 75
    # Starting edit style before the strategist has data: "irl_streamer" (Lacy-style),
    # "trading_split" (TJR-style) or "default". See docs/style-research.md.
    style_preset: Literal["default", "irl_streamer", "trading_split"] = "default"
    enabled: bool = True

    def source_named(self, name: str) -> Source | None:
        return next((s for s in self.sources if s.name == name), None)

    @field_validator("posting_windows")
    @classmethod
    def _windows(cls, v: list[str]) -> list[str]:
        for w in v:
            a, b = w.split("-")
            for t in (a, b):
                hh, mm = t.split(":")
                assert 0 <= int(hh) < 24 and 0 <= int(mm) < 60, f"bad time in window {w}"
        return v


class LLMSettings(BaseModel):
    model: str = "claude-opus-5-5"
    effort_analysis: str = "high"
    effort_strategy: str = "high"
    effort_production: str = "high"
    effort_qa: str = "low"
    daily_budget_usd: float = 20.0
    use_fallbacks: bool = True


class WhisperSettings(BaseModel):
    model: str = "small"
    device: str = "auto"
    compute_type: str = "int8"


class ScoutSettings(BaseModel):
    lookback_days: int = 7
    min_views: int = 50_000
    min_outlier: float = 2.0
    max_candidates: int = 40
    per_competitor_videos: int = 30
    analyze_per_day: int = 4
    max_duration_seconds: int = 180


class ProducerSettings(BaseModel):
    source_videos_per_day: int = 2
    plans_per_source: int = 8
    buffer_clips: int = 2
    max_transcript_chars: int = 400_000
    # Long VODs: only the loudest / most chat-active windows are transcribed and shown to Claude.
    long_source_minutes: float = 75
    hype_windows: int = 12
    window_before_seconds: int = 150
    window_after_seconds: int = 90
    # Twitch sources: windows come from the chat radar (chat speed vs normal, reaction floods, spammed lines,
    # community clips) instead of the loudness of the whole VOD; only those minutes are downloaded.
    chat_window_before_seconds: int = 100
    chat_window_after_seconds: int = 40
    chat_min_score: float = 1.0
    # While a page's Twitch streamer is live, check the recording VOD's chat this often (`clipper serve`
    # and `clipper watch`). Clips come out a few minutes behind the stream.
    live_poll_minutes: float = 5


class Settings(BaseModel):
    timezone: str = "America/New_York"
    data_dir: Path = Path("data")
    dry_run: bool = True
    daily_run_time: str = "05:30"
    max_parallel_accounts: int = 5
    max_heavy_jobs: int = 2
    keep_competitor_media: bool = False
    qa_enabled: bool = True
    llm: LLMSettings = Field(default_factory=LLMSettings)
    whisper: WhisperSettings = Field(default_factory=WhisperSettings)
    scout: ScoutSettings = Field(default_factory=ScoutSettings)
    producer: ProducerSettings = Field(default_factory=ProducerSettings)

    def resolved_data_dir(self) -> Path:
        p = self.data_dir if self.data_dir.is_absolute() else (REPO_ROOT / self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


class Config(BaseModel):
    settings: Settings = Field(default_factory=Settings)
    accounts: list[Account]

    @model_validator(mode="after")
    def _unique_ids(self) -> "Config":
        ids = [a.id for a in self.accounts]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate account ids: {sorted(dupes)}")
        return self

    def account(self, account_id: str) -> Account:
        for a in self.accounts:
            if a.id == account_id:
                return a
        raise KeyError(f"no account '{account_id}' in config (have: {[a.id for a in self.accounts]})")

    def active_accounts(self, only: list[str] | None = None) -> list[Account]:
        accts = [a for a in self.accounts if a.enabled]
        if only:
            accts = [a for a in accts if a.id in only]
        return accts

    def tz_for(self, account: Account) -> str:
        return account.timezone or self.settings.timezone


def default_config_path() -> Path:
    return Path(os.environ.get("CLIPPER_CONFIG", REPO_ROOT / "config" / "config.yaml"))


def load_config(path: Path | None = None) -> Config:
    path = path or default_config_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `clipper init` to create it from the example.")
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return Config.model_validate(raw)
