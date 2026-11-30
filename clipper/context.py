"""Shared handles every agent gets: config, state, Claude, file locations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .config import Account, Config
from .llm import LLM
from .schemas import Playbook, preset_playbook, upgrade_playbook
from .store import Store

log = logging.getLogger(__name__)


@dataclass
class Ctx:
    config: Config
    store: Store
    llm: LLM
    data: Path

    @property
    def settings(self):
        return self.config.settings

    def path(self, *parts: str) -> Path:
        p = self.data.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def credentials_file(self, account_id: str, platform: str) -> Path:
        return self.path("credentials", account_id) / f"{platform}.json"

    def playbook(self, account: Account) -> tuple[int, Playbook]:
        latest = self.store.latest_playbook(account.id)
        if latest:
            version, data = latest
            return version, upgrade_playbook(data)
        pb = preset_playbook(account.style_preset, max(account.min_clip_seconds, 20),
                             min(account.max_clip_seconds, 60))
        version = self.store.save_playbook(account.id, pb.model_dump())
        return version, pb

    def event(self, agent: str, msg: str, account_id: str | None = None, level: str = "info") -> None:
        getattr(log, "warning" if level == "warn" else level, log.info)("[%s/%s] %s", account_id or "-", agent, msg)
        self.store.log(agent, msg, account_id, level)
