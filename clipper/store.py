"""SQLite state shared by all agents and all pages.

One database, every row tagged with account_id, so pages run in parallel without
stepping on each other. Each thread gets its own connection (WAL mode).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS scouted (
    id TEXT NOT NULL,                 -- platform:video_id
    account_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    url TEXT NOT NULL,
    channel TEXT,
    title TEXT,
    description TEXT,
    published_at TEXT,
    duration REAL,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    channel_median_views REAL,
    channel_followers INTEGER,
    outlier REAL,
    score REAL,
    status TEXT NOT NULL DEFAULT 'new',   -- new | analyzed | failed | skipped
    error TEXT,
    scouted_at TEXT NOT NULL,
    PRIMARY KEY (id, account_id)
);
CREATE TABLE IF NOT EXISTS breakdowns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    breakdown_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS playbooks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    playbook_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT,
    duration REAL,
    published_at TEXT,
    status TEXT NOT NULL DEFAULT 'new',   -- new | planned | exhausted | failed
    media_path TEXT,          -- full video (short sources / local files)
    audio_path TEXT,          -- audio only (long VODs)
    windows_json TEXT,        -- hype windows already shown to the producer
    error TEXT,
    added_at TEXT NOT NULL,
    PRIMARY KEY (id, account_id)
);
CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    plan_json TEXT NOT NULL,
    playbook_version INTEGER,
    variant TEXT NOT NULL DEFAULT 'main',  -- main | alt (A/B edit style)
    score REAL,
    status TEXT NOT NULL DEFAULT 'planned', -- planned | rendered | qa_failed | scheduled | posted | failed
    render_path TEXT,
    qa_json TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    scheduled_for TEXT NOT NULL,       -- UTC ISO
    status TEXT NOT NULL DEFAULT 'scheduled', -- scheduled | posting | posted | exported | failed
    remote_id TEXT,
    remote_url TEXT,
    posted_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL,
    captured_at TEXT NOT NULL,
    hours_since_post REAL NOT NULL,
    views INTEGER,
    likes INTEGER,
    comments INTEGER,
    shares INTEGER,
    avg_view_pct REAL,       -- retention, where the platform exposes it
    avg_watch_seconds REAL,
    extra_json TEXT
);
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    account_id TEXT,
    agent TEXT NOT NULL,
    model TEXT NOT NULL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cache_read_tokens INTEGER,
    cache_write_tokens INTEGER,
    cost_usd REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    account_id TEXT,
    agent TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_posts_due ON posts(status, scheduled_for);
CREATE INDEX IF NOT EXISTS idx_clips_acct ON clips(account_id, status);
CREATE INDEX IF NOT EXISTS idx_scouted_acct ON scouted(account_id, status);
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None = None) -> str:
    return (dt or utcnow()).astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_iso(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        with self._write_lock:
            self._conn().executescript(SCHEMA)  # executescript manages its own transaction
            self._migrate()

    # Columns added after the first release; ALTER them into older databases.
    _MIGRATIONS = {"sources": {"audio_path": "TEXT", "windows_json": "TEXT"}}

    def _migrate(self) -> None:
        c = self._conn()
        for table, cols in self._MIGRATIONS.items():
            have = {r["name"] for r in c.execute(f"PRAGMA table_info({table})")}
            for col, typ in cols.items():
                if col not in have:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")

    # -- connection handling -------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            c = self._conn()
            c.execute("BEGIN IMMEDIATE")
            try:
                yield c
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise

    def q(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        return list(self._conn().execute(sql, args))

    def one(self, sql: str, *args: Any) -> sqlite3.Row | None:
        rows = self.q(sql, *args)
        return rows[0] if rows else None

    def x(self, sql: str, *args: Any) -> int:
        """Execute a write; returns the number of rows changed."""
        with self.tx() as c:
            return c.execute(sql, args).rowcount

    def insert(self, sql: str, *args: Any) -> int:
        """Execute an INSERT; returns the new row id."""
        with self.tx() as c:
            return int(c.execute(sql, args).lastrowid or 0)

    # -- events --------------------------------------------------------------
    def log(self, agent: str, message: str, account_id: str | None = None, level: str = "info") -> None:
        self.x(
            "INSERT INTO events(at, account_id, agent, level, message) VALUES (?,?,?,?,?)",
            iso(), account_id, agent, level, message[:4000],
        )

    # -- scouted -------------------------------------------------------------
    def upsert_scouted(self, account_id: str, v: dict[str, Any]) -> bool:
        """Insert or refresh stats. Returns True if the video is new for this account."""
        existing = self.one("SELECT status FROM scouted WHERE id=? AND account_id=?", v["id"], account_id)
        if existing:
            self.x(
                "UPDATE scouted SET views=?, likes=?, comments=?, outlier=?, score=? WHERE id=? AND account_id=?",
                v.get("views"), v.get("likes"), v.get("comments"), v.get("outlier"), v.get("score"),
                v["id"], account_id,
            )
            return False
        self.x(
            """INSERT INTO scouted(id, account_id, platform, url, channel, title, description, published_at,
               duration, views, likes, comments, channel_median_views, channel_followers, outlier, score, scouted_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            v["id"], account_id, v["platform"], v["url"], v.get("channel"), v.get("title"),
            (v.get("description") or "")[:2000], v.get("published_at"), v.get("duration"), v.get("views"),
            v.get("likes"), v.get("comments"), v.get("channel_median_views"), v.get("channel_followers"),
            v.get("outlier"), v.get("score"), iso(),
        )
        return True

    # -- playbooks -----------------------------------------------------------
    def latest_playbook(self, account_id: str) -> tuple[int, dict] | None:
        r = self.one(
            "SELECT version, playbook_json FROM playbooks WHERE account_id=? ORDER BY version DESC LIMIT 1",
            account_id,
        )
        return (r["version"], json.loads(r["playbook_json"])) if r else None

    def save_playbook(self, account_id: str, playbook: dict) -> int:
        prev = self.latest_playbook(account_id)
        version = (prev[0] + 1) if prev else 1
        self.x(
            "INSERT INTO playbooks(account_id, version, created_at, playbook_json) VALUES (?,?,?,?)",
            account_id, version, iso(), json.dumps(playbook),
        )
        return version

    # -- llm usage -----------------------------------------------------------
    def record_usage(self, *, account_id: str | None, agent: str, model: str, usage: dict, cost: float) -> None:
        self.x(
            """INSERT INTO llm_usage(at, account_id, agent, model, input_tokens, output_tokens,
               cache_read_tokens, cache_write_tokens, cost_usd) VALUES (?,?,?,?,?,?,?,?,?)""",
            iso(), account_id, agent, model, usage.get("input_tokens", 0), usage.get("output_tokens", 0),
            usage.get("cache_read_input_tokens", 0), usage.get("cache_creation_input_tokens", 0), cost,
        )

    def spend_since(self, since: datetime) -> float:
        r = self.one("SELECT COALESCE(SUM(cost_usd), 0) AS s FROM llm_usage WHERE at >= ?", iso(since))
        return float(r["s"]) if r else 0.0
