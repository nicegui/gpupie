from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml

from gpupie.models import (
    AttemptRecord,
    AttemptState,
    Cooldown,
    FailureClass,
    JobSpec,
    JobState,
    Pool,
    QuotaState,
    RunResult,
    SlotState,
    UsageEvent,
    utc_now,
)

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "gpupie" / "ledger.db"


def _dt_to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _iso_to_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_pid_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path).expanduser()
    env_path = os.environ.get("GPUPIE_DB")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_DB_PATH


class Ledger:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.slot_overrides: dict[str, int] = {}
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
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
                """
            )
            self._migrate_schema(conn)

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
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
                row["name"]
                for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_type in columns:
                if col_name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}")

    def _row_to_pool(self, row: sqlite3.Row) -> Pool:
        return Pool(
            name=row["name"],
            provider=row["provider"],
            unit=row["unit"],
            granted=row["granted"],
            used_metered=row["used_metered"],
            used_reconciled=row["used_reconciled"],
            resets_at=_iso_to_dt(row["resets_at"]),
            rollover_days=row["rollover_days"],
            safety_cap_ratio=row["safety_cap_ratio"],
            cash_equiv_rate=row["cash_equiv_rate"],
            is_cash=bool(row["is_cash"]),
            est_demand_per_day=row["est_demand_per_day"],
            shadow_k=row["shadow_k"],
            min_reserved_vram_gb=row["min_reserved_vram_gb"],
            exhausted_until=_iso_to_dt(row["exhausted_until"]),
            extra=json.loads(row["extra_json"] or "{}"),
        )

    def upsert_pool(self, pool: Pool, preserve_usage: bool = False) -> None:
        with self._connection() as conn:
            if preserve_usage:
                existing = conn.execute(
                    "SELECT used_metered, used_reconciled, exhausted_until FROM pools WHERE name = ?",
                    (pool.name,),
                ).fetchone()
                if existing is not None:
                    pool = pool.model_copy(
                        update={
                            "used_metered": existing["used_metered"],
                            "used_reconciled": existing["used_reconciled"],
                            "exhausted_until": _iso_to_dt(existing["exhausted_until"]),
                        }
                    )
            conn.execute(
                """
                INSERT INTO pools (
                    name, provider, unit, granted, used_metered, used_reconciled,
                    resets_at, rollover_days, safety_cap_ratio, cash_equiv_rate,
                    is_cash, est_demand_per_day, shadow_k, min_reserved_vram_gb,
                    exhausted_until, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    provider = excluded.provider,
                    unit = excluded.unit,
                    granted = excluded.granted,
                    used_metered = excluded.used_metered,
                    used_reconciled = excluded.used_reconciled,
                    resets_at = excluded.resets_at,
                    rollover_days = excluded.rollover_days,
                    safety_cap_ratio = excluded.safety_cap_ratio,
                    cash_equiv_rate = excluded.cash_equiv_rate,
                    is_cash = excluded.is_cash,
                    est_demand_per_day = excluded.est_demand_per_day,
                    shadow_k = excluded.shadow_k,
                    min_reserved_vram_gb = excluded.min_reserved_vram_gb,
                    exhausted_until = excluded.exhausted_until,
                    extra_json = excluded.extra_json
                """,
                (
                    pool.name,
                    pool.provider,
                    pool.unit,
                    pool.granted,
                    pool.used_metered,
                    pool.used_reconciled,
                    _dt_to_iso(pool.resets_at),
                    pool.rollover_days,
                    pool.safety_cap_ratio,
                    pool.cash_equiv_rate,
                    int(pool.is_cash),
                    pool.est_demand_per_day,
                    pool.shadow_k,
                    pool.min_reserved_vram_gb,
                    _dt_to_iso(pool.exhausted_until),
                    json.dumps(pool.extra),
                ),
            )

    def load_pools_yaml(self, yaml_path: str | Path, preserve_usage: bool = True) -> list[Pool]:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and isinstance(raw.get("slots"), dict):
            parsed_slots: dict[str, int] = {}
            for provider_name, limit_val in raw["slots"].items():
                if limit_val is None or isinstance(limit_val, bool):
                    continue
                parsed_slots[str(provider_name)] = int(limit_val)
            self.slot_overrides = parsed_slots
        items = raw.get("pools", []) if isinstance(raw, dict) else raw
        loaded: list[Pool] = []
        for item in items:
            pool = Pool.model_validate(item)
            self.upsert_pool(pool, preserve_usage=preserve_usage)
            loaded.append(pool)
        return loaded

    def get_pool(self, name: str) -> Pool | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM pools WHERE name = ?", (name,)).fetchone()
            return self._row_to_pool(row) if row is not None else None

    def list_pools(self) -> list[Pool]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM pools ORDER BY name").fetchall()
            return [self._row_to_pool(row) for row in rows]

    def record_usage(self, event: UsageEvent) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO usage_events (
                    event_id, pool, provider, sku, job_id, attempt,
                    units, unit, source, recorded_at, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.pool,
                    event.provider,
                    event.sku,
                    event.job_id,
                    event.attempt,
                    event.units,
                    event.unit,
                    event.source,
                    _dt_to_iso(event.recorded_at),
                    json.dumps(event.extra),
                ),
            )
            if event.source == "metered":
                conn.execute(
                    "UPDATE pools SET used_metered = used_metered + ? WHERE name = ?",
                    (event.units, event.pool),
                )
            else:
                conn.execute(
                    "UPDATE pools SET used_reconciled = ? WHERE name = ?",
                    (event.units, event.pool),
                )

    def mark_pool_exhausted(self, pool_name: str, until: datetime) -> None:
        with self._connection() as conn:
            conn.execute(
                "UPDATE pools SET exhausted_until = ? WHERE name = ?",
                (_dt_to_iso(until), pool_name),
            )

    def record_cooldown(
        self,
        provider: str,
        sku: str,
        reason: str = "",
        now: datetime | None = None,
        base_sec: int = 15,
        max_sec: int = 3600,
    ) -> Cooldown:
        ts = now or utc_now()
        with self._connection() as conn:
            existing = conn.execute(
                "SELECT failures FROM cooldowns WHERE provider = ? AND sku = ?",
                (provider, sku),
            ).fetchone()
            failures = (existing["failures"] + 1) if existing is not None else 1
            delay_sec = min(max_sec, base_sec * (2 ** (failures - 1)))
            until = ts + timedelta(seconds=delay_sec)
            conn.execute(
                """
                INSERT INTO cooldowns (provider, sku, until, failures, reason, extra_json)
                VALUES (?, ?, ?, ?, ?, '{}')
                ON CONFLICT(provider, sku) DO UPDATE SET
                    until = excluded.until,
                    failures = excluded.failures,
                    reason = excluded.reason
                """,
                (provider, sku, _dt_to_iso(until), failures, reason),
            )
        return Cooldown(
            provider=provider,
            sku=sku,
            until=until,
            failures=failures,
            reason=reason,
        )

    def clear_cooldown(self, provider: str, sku: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM cooldowns WHERE provider = ? AND sku = ?",
                (provider, sku),
            )

    def trip_circuit_breaker(self, provider: str, reason: str, now: datetime | None = None) -> None:
        ts = now or utc_now()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO circuit_breakers (provider, reason, tripped_at)
                VALUES (?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    reason = excluded.reason,
                    tripped_at = excluded.tripped_at
                """,
                (provider, reason, _dt_to_iso(ts)),
            )

    def clear_circuit_breaker(self, provider: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM circuit_breakers WHERE provider = ?", (provider,))

    def acquire_slot(
        self,
        provider: str,
        job_id: str,
        attempt: int,
        handle_id: str,
        limit: int,
    ) -> bool:
        if limit <= 0:
            return False
        now_iso = _dt_to_iso(utc_now())
        pid = os.getpid()
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = conn.execute(
                    "SELECT 1 FROM active_slots WHERE provider = ? AND job_id = ? AND attempt = ?",
                    (provider, job_id, attempt),
                ).fetchone()
                if existing is not None:
                    conn.execute(
                        """
                        UPDATE active_slots
                        SET handle_id = ?, acquired_at = ?, pid = ?, heartbeat_at = ?
                        WHERE provider = ? AND job_id = ? AND attempt = ?
                        """,
                        (handle_id, now_iso, pid, now_iso, provider, job_id, attempt),
                    )
                    conn.execute("COMMIT;")
                    return True
                count_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM active_slots WHERE provider = ?",
                    (provider,),
                ).fetchone()
                if count_row["cnt"] >= limit:
                    conn.execute("ROLLBACK;")
                    return False
                conn.execute(
                    """
                    INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (provider, job_id, attempt, handle_id, now_iso, pid, now_iso),
                )
                conn.execute("COMMIT;")
                return True
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def heartbeat_slot(
        self,
        provider: str,
        job_id: str,
        attempt: int,
        now: datetime | None = None,
    ) -> None:
        now_iso = _dt_to_iso(now or utc_now())
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE active_slots
                SET heartbeat_at = ?
                WHERE provider = ? AND job_id = ? AND attempt = ?
                """,
                (now_iso, provider, job_id, attempt),
            )

    def reap_stale_slots(
        self,
        pending_timeout_sec: int = 300,
        heartbeat_timeout_sec: int = 600,
        check_pid: bool = True,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        ts = now or utc_now()
        ts_iso = _dt_to_iso(ts)
        reaped: list[dict[str, Any]] = []
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = conn.execute("SELECT * FROM active_slots").fetchall()
                for row in rows:
                    reason: str | None = None
                    pid_val = row["pid"]
                    acquired_dt = _iso_to_dt(row["acquired_at"])
                    heartbeat_dt = _iso_to_dt(row["heartbeat_at"]) or acquired_dt
                    handle_id = str(row["handle_id"] or "")

                    if check_pid and pid_val is not None and int(pid_val) > 0 and _is_pid_dead(int(pid_val)):
                        reason = "dead_pid"
                    elif (
                        handle_id.startswith("pending-")
                        and acquired_dt is not None
                        and (ts - acquired_dt).total_seconds() > pending_timeout_sec
                    ):
                        reason = "pending_timeout"
                    elif (
                        heartbeat_dt is not None
                        and (ts - heartbeat_dt).total_seconds() > heartbeat_timeout_sec
                    ):
                        reason = "heartbeat_timeout"

                    if reason is None:
                        continue

                    conn.execute(
                        "DELETE FROM active_slots WHERE provider = ? AND job_id = ? AND attempt = ?",
                        (row["provider"], row["job_id"], row["attempt"]),
                    )
                    job_row = conn.execute(
                        "SELECT state FROM jobs WHERE job_id = ?",
                        (row["job_id"],),
                    ).fetchone()
                    if job_row is not None and job_row["state"] == JobState.RUNNING.value:
                        fail_result = RunResult(
                            job_id=row["job_id"],
                            status="failed",
                            failure=FailureClass.INFRA_TRANSIENT,
                            log_tail="stale slot reaped",
                            extra={"error": "stale slot reaped", "reap_reason": reason},
                        )
                        conn.execute(
                            """
                            UPDATE jobs
                            SET state = ?, result_json = COALESCE(result_json, ?), updated_at = ?
                            WHERE job_id = ? AND state = ?
                            """,
                            (
                                JobState.FAILED.value,
                                fail_result.model_dump_json(),
                                ts_iso,
                                row["job_id"],
                                JobState.RUNNING.value,
                            ),
                        )
                    reaped.append(
                        {
                            "provider": row["provider"],
                            "job_id": row["job_id"],
                            "attempt": row["attempt"],
                            "handle_id": handle_id,
                            "pid": pid_val,
                            "acquired_at": row["acquired_at"],
                            "heartbeat_at": row["heartbeat_at"],
                            "reason": reason,
                        }
                    )
                conn.execute("COMMIT;")
                return reaped
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def release_slot(self, provider: str, job_id: str, attempt: int) -> None:
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM active_slots WHERE provider = ? AND job_id = ? AND attempt = ?",
                (provider, job_id, attempt),
            )

    def get_quota_state(
        self,
        slot_limits: dict[str, int] | None = None,
        now: datetime | None = None,
    ) -> QuotaState:
        ts = now or utc_now()
        limits = slot_limits or {}
        with self._connection() as conn:
            pool_rows = conn.execute("SELECT * FROM pools ORDER BY name").fetchall()
            pools = {row["name"]: self._row_to_pool(row) for row in pool_rows}

            slot_rows = conn.execute(
                "SELECT provider, COUNT(*) AS cnt FROM active_slots GROUP BY provider"
            ).fetchall()
            active_counts = {row["provider"]: int(row["cnt"]) for row in slot_rows}

            providers = set(limits.keys()) | set(active_counts.keys()) | {p.provider for p in pools.values()}
            slots = {
                provider: SlotState(
                    provider=provider,
                    active=active_counts.get(provider, 0),
                    limit=limits.get(provider, 1),
                )
                for provider in providers
            }

            cd_rows = conn.execute("SELECT * FROM cooldowns").fetchall()
            cooldowns: dict[tuple[str, str], Cooldown] = {}
            for row in cd_rows:
                until = _iso_to_dt(row["until"])
                if until is not None and until > ts:
                    cooldowns[(row["provider"], row["sku"])] = Cooldown(
                        provider=row["provider"],
                        sku=row["sku"],
                        until=until,
                        failures=row["failures"],
                        reason=row["reason"],
                        extra=json.loads(row["extra_json"] or "{}"),
                    )

            cb_rows = conn.execute("SELECT provider FROM circuit_breakers").fetchall()
            circuit_broken = {row["provider"] for row in cb_rows}

        return QuotaState(
            pools=pools,
            slots=slots,
            cooldowns=cooldowns,
            circuit_broken=circuit_broken,
        )

    def create_job(self, spec: JobSpec, state: JobState = JobState.QUEUED) -> None:
        ts = _dt_to_iso(utc_now())
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, state, spec_json, result_json, created_at, updated_at)
                VALUES (?, ?, ?, NULL, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    state = excluded.state,
                    spec_json = excluded.spec_json,
                    updated_at = excluded.updated_at
                """,
                (spec.job_id, state.value, spec.model_dump_json(), ts, ts),
            )

    def update_job(
        self,
        job_id: str,
        state: JobState,
        result: RunResult | None = None,
    ) -> None:
        ts = _dt_to_iso(utc_now())
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET state = ?, result_json = COALESCE(?, result_json), updated_at = ?
                WHERE job_id = ?
                """,
                (
                    state.value,
                    result.model_dump_json() if result is not None else None,
                    ts,
                    job_id,
                ),
            )

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return {
                "job_id": row["job_id"],
                "state": JobState(row["state"]),
                "spec": JobSpec.model_validate_json(row["spec_json"]),
                "result": RunResult.model_validate_json(row["result_json"]) if row["result_json"] else None,
                "created_at": _iso_to_dt(row["created_at"]),
                "updated_at": _iso_to_dt(row["updated_at"]),
            }

    def list_queued_jobs(self, limit: int = 20) -> list[JobSpec]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT spec_json FROM jobs WHERE state = ? ORDER BY created_at ASC LIMIT ?",
                (JobState.QUEUED.value, limit),
            ).fetchall()
            return [JobSpec.model_validate_json(row["spec_json"]) for row in rows]

    def claim_queued_job(self, job_id: str) -> bool:
        ts_iso = _dt_to_iso(utc_now())
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout=30000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cursor = conn.execute(
                    """
                    UPDATE jobs
                    SET state = ?, updated_at = ?
                    WHERE job_id = ? AND state = ?
                    """,
                    (JobState.RUNNING.value, ts_iso, job_id, JobState.QUEUED.value),
                )
                claimed = cursor.rowcount == 1
                conn.execute("COMMIT;")
                return claimed
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

    def _row_to_attempt(self, row: sqlite3.Row) -> AttemptRecord:
        return AttemptRecord(
            job_id=row["job_id"],
            attempt=row["attempt"],
            provider=row["provider"],
            sku=row["sku"],
            pool=row["pool"],
            state=AttemptState(row["state"]),
            exit_code=row["exit_code"],
            failure=FailureClass(row["failure"]) if row["failure"] else None,
            started_at=_iso_to_dt(row["started_at"]) or utc_now(),
            finished_at=_iso_to_dt(row["finished_at"]),
            elapsed_sec=row["elapsed_sec"],
            cost_units=row["cost_units"],
            log_tail=row["log_tail"],
            gpu_util_avg=row["gpu_util_avg"],
            vram_peak_gb=row["vram_peak_gb"],
            cpu_util_avg=row["cpu_util_avg"],
            extra=json.loads(row["extra_json"] or "{}"),
        )

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            if not rows:
                return []
            job_ids = [row["job_id"] for row in rows]
            placeholders = ",".join("?" for _ in job_ids)
            attempt_rows = conn.execute(
                f"SELECT * FROM attempts WHERE job_id IN ({placeholders}) ORDER BY attempt ASC",
                job_ids,
            ).fetchall()
            attempts_by_job: dict[str, list[AttemptRecord]] = {jid: [] for jid in job_ids}
            for arow in attempt_rows:
                attempts_by_job[arow["job_id"]].append(self._row_to_attempt(arow))
            return [
                {
                    "job_id": row["job_id"],
                    "state": JobState(row["state"]),
                    "spec": JobSpec.model_validate_json(row["spec_json"]),
                    "result": RunResult.model_validate_json(row["result_json"]) if row["result_json"] else None,
                    "attempts": attempts_by_job.get(row["job_id"], []),
                    "created_at": _iso_to_dt(row["created_at"]),
                    "updated_at": _iso_to_dt(row["updated_at"]),
                }
                for row in rows
            ]

    def record_attempt(self, record: AttemptRecord) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO attempts (
                    job_id, attempt, provider, sku, pool, state, exit_code,
                    failure, started_at, finished_at, elapsed_sec, cost_units,
                    log_tail, gpu_util_avg, vram_peak_gb, cpu_util_avg, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id, attempt) DO UPDATE SET
                    state = excluded.state,
                    exit_code = excluded.exit_code,
                    failure = excluded.failure,
                    finished_at = excluded.finished_at,
                    elapsed_sec = excluded.elapsed_sec,
                    cost_units = excluded.cost_units,
                    log_tail = excluded.log_tail,
                    gpu_util_avg = excluded.gpu_util_avg,
                    vram_peak_gb = excluded.vram_peak_gb,
                    cpu_util_avg = excluded.cpu_util_avg,
                    extra_json = excluded.extra_json
                """,
                (
                    record.job_id,
                    record.attempt,
                    record.provider,
                    record.sku,
                    record.pool,
                    record.state.value,
                    record.exit_code,
                    record.failure.value if record.failure is not None else None,
                    _dt_to_iso(record.started_at),
                    _dt_to_iso(record.finished_at),
                    record.elapsed_sec,
                    record.cost_units,
                    record.log_tail,
                    record.gpu_util_avg,
                    record.vram_peak_gb,
                    record.cpu_util_avg,
                    json.dumps(record.extra),
                ),
            )

    def get_attempts(self, job_id: str) -> list[AttemptRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE job_id = ? ORDER BY attempt ASC",
                (job_id,),
            ).fetchall()
            return [self._row_to_attempt(row) for row in rows]

    def list_attempts(self, job_id: str | None = None, limit: int = 100) -> list[AttemptRecord]:
        with self._connection() as conn:
            if job_id is not None:
                rows = conn.execute(
                    "SELECT * FROM attempts WHERE job_id = ? ORDER BY attempt ASC LIMIT ?",
                    (job_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM attempts ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_attempt(row) for row in rows]

    def query_workload_telemetry_history(
        self,
        workload_sig: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        from gpupie.telemetry_advisor import compute_workload_signature

        scan_limit = max(200, limit * 10)
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    a.provider,
                    a.sku,
                    a.elapsed_sec,
                    a.gpu_util_avg,
                    a.vram_peak_gb,
                    a.cpu_util_avg,
                    j.spec_json
                FROM attempts a
                JOIN jobs j ON j.job_id = a.job_id
                WHERE a.state = ?
                ORDER BY COALESCE(a.finished_at, a.started_at) DESC
                LIMIT ?
                """,
                (AttemptState.SUCCEEDED.value, scan_limit),
            ).fetchall()

        matches: list[dict[str, Any]] = []
        for row in rows:
            try:
                job_spec = JobSpec.model_validate_json(row["spec_json"])
            except Exception:
                continue
            if compute_workload_signature(job_spec) != workload_sig:
                continue
            matches.append(
                {
                    "provider": row["provider"],
                    "sku": row["sku"],
                    "elapsed_sec": row["elapsed_sec"],
                    "gpu_util_avg": row["gpu_util_avg"],
                    "vram_peak_gb": row["vram_peak_gb"],
                    "cpu_util_avg": row["cpu_util_avg"],
                }
            )
            if len(matches) >= limit:
                break
        return matches

    def list_usage_events(self, job_id: str | None = None) -> list[UsageEvent]:
        with self._connection() as conn:
            if job_id is not None:
                rows = conn.execute(
                    "SELECT * FROM usage_events WHERE job_id = ? ORDER BY recorded_at ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM usage_events ORDER BY recorded_at ASC"
                ).fetchall()
            return [
                UsageEvent(
                    event_id=row["event_id"],
                    pool=row["pool"],
                    provider=row["provider"],
                    sku=row["sku"],
                    job_id=row["job_id"],
                    attempt=row["attempt"],
                    units=row["units"],
                    unit=row["unit"],
                    source=row["source"],
                    recorded_at=_iso_to_dt(row["recorded_at"]) or utc_now(),
                    extra=json.loads(row["extra_json"] or "{}"),
                )
                for row in rows
            ]

    def _row_to_sweep(self, row: sqlite3.Row) -> dict[str, Any]:
        spec_payload: Any = None
        if row["spec_json"]:
            try:
                spec_payload = json.loads(row["spec_json"])
            except json.JSONDecodeError:
                spec_payload = None
        result_payload: Any = None
        if row["result_json"]:
            try:
                result_payload = json.loads(row["result_json"])
            except json.JSONDecodeError:
                result_payload = None
        return {
            "sweep_id": row["sweep_id"],
            "name": row["name"],
            "status": row["status"],
            "total": int(row["total"]),
            "succeeded": int(row["succeeded"]),
            "failed": int(row["failed"]),
            "spec": spec_payload,
            "result": result_payload,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def upsert_sweep(
        self,
        sweep_id: str,
        name: str,
        status: str,
        total: int,
        succeeded: int,
        failed: int,
        spec_json: str,
        result_json: str,
    ) -> None:
        ts = _dt_to_iso(utc_now()) or ""
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO sweeps (
                    sweep_id, name, status, total, succeeded, failed,
                    spec_json, result_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sweep_id) DO UPDATE SET
                    name = excluded.name,
                    status = excluded.status,
                    total = excluded.total,
                    succeeded = excluded.succeeded,
                    failed = excluded.failed,
                    spec_json = excluded.spec_json,
                    result_json = excluded.result_json,
                    updated_at = excluded.updated_at
                """,
                (
                    sweep_id,
                    name,
                    status,
                    int(total),
                    int(succeeded),
                    int(failed),
                    spec_json,
                    result_json,
                    ts,
                    ts,
                ),
            )

    def get_sweep(self, sweep_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM sweeps WHERE sweep_id = ?",
                (sweep_id,),
            ).fetchone()
            return self._row_to_sweep(row) if row is not None else None

    def list_sweeps(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sweeps ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [self._row_to_sweep(row) for row in rows]
