from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "gpupie" / "ledger.db"


def dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def iso_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path).expanduser()
    env_path = os.environ.get("GPUPIE_DB")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_DB_PATH


class Database:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self, busy_timeout_ms: int = 30000) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)};")
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
        except BaseException:
            conn.close()
            raise
        return conn

    @contextmanager
    def transaction(
        self, *, immediate: bool = False, busy_timeout_ms: int = 30000
    ) -> Iterator[sqlite3.Connection]:
        conn = self._connect(busy_timeout_ms)
        try:
            conn.execute("BEGIN IMMEDIATE;" if immediate else "BEGIN;")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pools (
                    name TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    unit TEXT NOT NULL,
                    granted REAL NOT NULL,
                    used_metered REAL NOT NULL DEFAULT 0.0,
                    used_reconciled REAL,
                    resets_at TEXT,
                    rollover_days INTEGER NOT NULL DEFAULT 0,
                    safety_cap_ratio REAL NOT NULL DEFAULT 0.9,
                    cash_equiv_rate REAL NOT NULL DEFAULT 0.0,
                    is_cash INTEGER NOT NULL DEFAULT 0,
                    est_demand_per_day REAL NOT NULL DEFAULT 0.0,
                    shadow_k REAL NOT NULL DEFAULT 2.0,
                    min_reserved_vram_gb INTEGER NOT NULL DEFAULT 0,
                    exhausted_until TEXT,
                    extra_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL,
                    spec_json TEXT NOT NULL,
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS attempts (
                    job_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    pool TEXT NOT NULL,
                    state TEXT NOT NULL,
                    exit_code INTEGER,
                    failure TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    elapsed_sec REAL NOT NULL DEFAULT 0.0,
                    cost_units REAL NOT NULL DEFAULT 0.0,
                    log_tail TEXT NOT NULL DEFAULT '',
                    gpu_util_avg REAL,
                    vram_peak_gb REAL,
                    cpu_util_avg REAL,
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (job_id, attempt)
                );

                CREATE INDEX IF NOT EXISTS attempts_provider_sku ON attempts (provider, sku);

                CREATE TABLE IF NOT EXISTS usage_events (
                    event_id TEXT PRIMARY KEY,
                    pool TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    job_id TEXT,
                    attempt INTEGER,
                    units REAL NOT NULL,
                    unit TEXT NOT NULL,
                    source TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    extra_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS cooldowns (
                    provider TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    until TEXT NOT NULL,
                    failures INTEGER NOT NULL DEFAULT 1,
                    reason TEXT NOT NULL DEFAULT '',
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (provider, sku)
                );

                CREATE TABLE IF NOT EXISTS active_slots (
                    provider TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    handle_id TEXT NOT NULL,
                    acquired_at TEXT NOT NULL,
                    pid INTEGER,
                    heartbeat_at TEXT,
                    PRIMARY KEY (provider, job_id, attempt)
                );

                CREATE TABLE IF NOT EXISTS circuit_breakers (
                    provider TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    tripped_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sweeps (
                    sweep_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    succeeded INTEGER NOT NULL,
                    failed INTEGER NOT NULL,
                    spec_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS warm_leases (
                    lease_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    sku TEXT NOT NULL,
                    env_hash TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS warm_leases_provider_sku ON warm_leases (provider, sku);
            """
            )
            conn.execute("BEGIN IMMEDIATE;")
            try:
                self.migrate_schema(conn)
                conn.execute("COMMIT;")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def migrate_schema(self, conn: sqlite3.Connection) -> None:
        migrations: dict[str, list[tuple[str, str]]] = {
            "active_slots": [
                ("pid", "INTEGER"),
                ("heartbeat_at", "TEXT"),
            ],
            "attempts": [
                ("gpu_util_avg", "REAL"),
                ("vram_peak_gb", "REAL"),
                ("cpu_util_avg", "REAL"),
            ],
        }
        for table, columns in migrations.items():
            existing = {
                row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_type in columns:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")
