"""The team lead: runs every page's pipeline in parallel and keeps posting on time.

daily (once a day per page, all pages concurrently):
    scout -> analyst -> strategist -> producer -> editor -> publisher.schedule
serve (always on):
    every 30s  post anything due (all pages concurrently)
    hourly     pull metrics, top up any page whose queue is running low, re-schedule
    daily      kick off the daily pipeline at settings.daily_run_time
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from .agents.analyst import Analyst
from .agents.editor import Editor
from .agents.producer import Producer
from .agents.publisher import Publisher
from .agents.scout import Scout
from .agents.strategist import Strategist
from .agents.tracker import Tracker
from .concurrency import configure_heavy_jobs, run_per_account
from .config import Account, Config
from .context import Ctx
from .llm import LLM, BudgetExceeded, ClaudeLLM
from .store import Store

log = logging.getLogger(__name__)


class Team:
    def __init__(self, config: Config, store: Store | None = None, llm: LLM | None = None):
        data = config.settings.resolved_data_dir()
        store = store or Store(data / "clipper.db")
        llm = llm or ClaudeLLM(config.settings.llm, store)
        configure_heavy_jobs(config.settings.max_heavy_jobs)
        self.ctx = Ctx(config=config, store=store, llm=llm, data=data)
        self._daily_lock = threading.Lock()
        self._acct_locks: dict[str, threading.Lock] = {}
        self._acct_guard = threading.Lock()

    def _acct_lock(self, account_id: str) -> threading.Lock:
        """One pipeline run per page at a time (daily and hourly top-up never overlap)."""
        with self._acct_guard:
            return self._acct_locks.setdefault(account_id, threading.Lock())

    # ------------------------------------------------------------- helpers
    def _step(self, account: Account, name: str, fn: Callable[[], Any], summary: dict) -> Any:
        try:
            res = fn()
            summary[name] = res
            return res
        except BudgetExceeded as e:
            summary[name] = "budget"
            self.ctx.event("lead", f"{name} skipped: {e}", account.id, "warn")
        except Exception as e:  # noqa: BLE001 - keep the rest of the pipeline going
            summary[name] = f"error: {e}"
            self.ctx.event("lead", f"{name} crashed: {e}", account.id, "error")
            log.exception("[%s] %s", account.id, name)
        return None

    def _targets(self, account: Account) -> tuple[int, int]:
        """(clips we want queued, clips currently planned-but-unrendered)."""
        want = account.posts_per_day * 2 + self.ctx.settings.producer.buffer_clips
        planned = self.ctx.store.one(
            "SELECT COUNT(*) n FROM clips WHERE account_id=? AND status='planned'", account.id)["n"]
        return want, int(planned)

    # --------------------------------------------------------------- daily
    def daily_for(self, account: Account) -> dict:
        with self._acct_lock(account.id):
            return self._daily_for(account)

    def _daily_for(self, account: Account) -> dict:
        s: dict[str, Any] = {}
        self._step(account, "scout", lambda: Scout(self.ctx).run(account), s)
        self._step(account, "analyze", lambda: Analyst(self.ctx).run(account), s)
        self._step(account, "strategize", lambda: Strategist(self.ctx).run(account), s)
        self._produce_render_schedule(account, s)
        self.ctx.event("lead", f"daily run: {json.dumps(s, default=str)}", account.id)
        return s

    def _produce_render_schedule(self, account: Account, s: dict) -> None:
        pub = Publisher(self.ctx)
        want, planned = self._targets(account)
        queued = pub.queue_depth(account)
        need_plans = want - queued - planned
        if need_plans > 0:
            self._step(account, "ingest", lambda: Producer(self.ctx).ingest_sources(account), s)
            self._step(account, "produce", lambda: Producer(self.ctx).run(account, need_plans), s)
        need_renders = want - pub.queue_depth(account)
        if need_renders > 0:
            self._step(account, "render", lambda: Editor(self.ctx).run(account, need_renders), s)
        self._step(account, "schedule", lambda: pub.schedule(account), s)

    def daily(self, only: list[str] | None = None) -> dict:
        if not self._daily_lock.acquire(blocking=False):
            log.info("daily run already in progress")
            return {}
        try:
            accounts = self.ctx.config.active_accounts(only)
            return run_per_account(accounts, self.daily_for, self.ctx.settings.max_parallel_accounts, "daily")
        finally:
            self._daily_lock.release()

    def topup_for(self, account: Account) -> dict:
        """Cheap refill (no scouting): used hourly when a page's queue runs low."""
        lock = self._acct_lock(account.id)
        if not lock.acquire(blocking=False):
            return {}
        try:
            s: dict[str, Any] = {}
            self._produce_render_schedule(account, s)
            return s
        finally:
            lock.release()

    # ---------------------------------------------------------------- live
    def live_for(self, account: Account) -> dict:
        """One pass of live clipping for a page: if its Twitch streamer is live, plan clips from what chat just
        reacted to, render them and put them in the posting queue (approval rules apply as usual)."""
        lock = self._acct_lock(account.id)
        if not lock.acquire(blocking=False):
            return {}
        try:
            s: dict[str, Any] = {}
            planned = self._step(account, "live", lambda: Producer(self.ctx).live_tick(account), s)
            if planned:
                self._step(account, "render", lambda: Editor(self.ctx).run(account, planned), s)
                self._step(account, "schedule", lambda: Publisher(self.ctx).schedule(account), s)
            return s
        finally:
            lock.release()

    def live(self, only: list[str] | None = None) -> dict:
        accounts = [a for a in self.ctx.config.active_accounts(only) if any(s.kind == "twitch" for s in a.sources)]
        return run_per_account(accounts, self.live_for, self.ctx.settings.max_parallel_accounts, "live")

    # --------------------------------------------------------------- serve
    def _state_path(self):
        return self.ctx.data / "serve_state.json"

    def _load_state(self) -> dict:
        try:
            return json.loads(self._state_path().read_text())
        except (OSError, ValueError):
            return {}

    def _save_state(self, st: dict) -> None:
        self._state_path().write_text(json.dumps(st))

    def _daily_due(self, st: dict) -> bool:
        tz = ZoneInfo(self.ctx.settings.timezone)
        now = datetime.now(tz)
        hh, mm = (int(x) for x in self.ctx.settings.daily_run_time.split(":"))
        today = now.date().isoformat()
        return st.get("last_daily") != today and (now.hour, now.minute) >= (hh, mm)

    def _bg(self, name: str, fn: Callable[[], Any]) -> None:
        threading.Thread(target=fn, name=name, daemon=True).start()

    def _topup_bg(self, account: Account) -> None:
        if self._acct_lock(account.id).locked():
            return
        self._bg(f"topup-{account.id}", lambda: self.topup_for(account))

    def serve(self, tick_seconds: int = 30) -> None:
        pub, tracker = Publisher(self.ctx), Tracker(self.ctx)
        st = self._load_state()
        last_hourly = 0.0
        last_live = 0.0
        mode = "DRY RUN (exporting to data/exports)" if self.ctx.settings.dry_run else "LIVE posting"
        self.ctx.event("lead", f"serve started for {[a.id for a in self.ctx.config.active_accounts()]}: {mode}")
        while True:
            try:
                if self._daily_due(st) and not self._daily_lock.locked():
                    st["last_daily"] = datetime.now(ZoneInfo(self.ctx.settings.timezone)).date().isoformat()
                    self._save_state(st)
                    self._bg("daily", self.daily)

                pub.post_due()

                if time.time() - last_live > self.ctx.settings.producer.live_poll_minutes * 60:
                    last_live = time.time()
                    for a in self.ctx.config.active_accounts():
                        if any(src.kind == "twitch" for src in a.sources) and not self._acct_lock(a.id).locked():
                            self._bg(f"live-{a.id}", lambda a=a: self.live_for(a))

                if time.time() - last_hourly > 3600:
                    last_hourly = time.time()
                    self._bg("tracker", tracker.run)
                    for a in self.ctx.config.active_accounts():
                        if pub.queue_depth(a) < a.posts_per_day:
                            self._topup_bg(a)
                        else:
                            pub.schedule(a)
            except Exception:  # noqa: BLE001 - the loop must survive anything
                log.exception("serve loop error")
            time.sleep(tick_seconds)
