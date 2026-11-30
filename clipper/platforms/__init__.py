"""Posting targets. get_client() returns a ready client or raises NotConfigured."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import NotConfigured, PlatformClient

if TYPE_CHECKING:
    from ..config import Account, PlatformTarget
    from ..context import Ctx


def get_client(ctx: "Ctx", account: "Account", target: "PlatformTarget") -> PlatformClient:
    if target.platform == "youtube":
        from .youtube import YouTubeClient

        return YouTubeClient(ctx, account, target)
    if target.platform == "tiktok":
        from .tiktok import TikTokClient

        return TikTokClient(ctx, account, target)
    if target.platform == "instagram":
        from .instagram import InstagramClient

        return InstagramClient(ctx, account, target)
    raise NotConfigured(f"unknown platform {target.platform}")


__all__ = ["get_client", "NotConfigured"]
