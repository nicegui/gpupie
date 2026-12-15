from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from gpupie.models import FailureClass, JobState, RunResult, utc_now
from gpupie.storage.db import Database, dt_to_iso, iso_to_dt


def is_pid_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


class SlotStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def acquire_slot(
        self,
        provider: str,
        job_id: str,
        attempt: int,
        handle_id: str,
        limit: int,
        *,
        require_existing: bool = False,
    ) -> bool:
        if limit <= 0:
            return False
        now_iso = dt_to_iso(utc_now())
        pid = os.getpid()
        with self.db.transaction(immediate=True) as conn:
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
                return True
            if require_existing:
                return False
            count_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM active_slots WHERE provider = ?",
                (provider,),
            ).fetchone()
            if count_row["cnt"] >= limit:
                return False
            conn.execute(
                """
                INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (provider, job_id, attempt, handle_id, now_iso, pid, now_iso),
            )
            return True

    def heartbeat_slot(
        self,
        provider: str,
        job_id: str,
        attempt: int,
        now: datetime | None = None,
        handle_id: str | None = None,
    ) -> None:
        now_iso = dt_to_iso(now or utc_now())
        with self.db.transaction() as conn:
            if handle_id is not None:
                conn.execute(
                    """
                    UPDATE active_slots
                    SET heartbeat_at = ?, handle_id = ?
                    WHERE provider = ? AND job_id = ? AND attempt = ?
                    """,
                    (now_iso, handle_id, provider, job_id, attempt),
                )
            else:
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
        pending_timeout_sec: int = 900,
        heartbeat_timeout_sec: int = 600,
        check_pid: bool = True,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        ts = now or utc_now()
        ts_iso = dt_to_iso(ts)
        reaped: list[dict[str, Any]] = []
        with self.db.transaction(immediate=True) as conn:
            rows = conn.execute("SELECT * FROM active_slots").fetchall()
            for row in rows:
                reason: str | None = None
                pid_val = row["pid"]
                acquired_dt = iso_to_dt(row["acquired_at"])
                heartbeat_dt = iso_to_dt(row["heartbeat_at"]) or acquired_dt
                handle_id = str(row["handle_id"] or "")

                if (
                    check_pid
                    and pid_val is not None
                    and int(pid_val) > 0
                    and is_pid_dead(int(pid_val))
                ):
                    reason = "dead_pid"
                elif (
                    handle_id.startswith("pending-")
                    and acquired_dt is not None
                    and (ts - acquired_dt).total_seconds() > pending_timeout_sec
                ):
                    reason = "pending_timeout"
                elif (
                    not handle_id.startswith("pending-")
                    and heartbeat_dt is not None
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
                        SET state = ?, result_json = ?, updated_at = ?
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
            return reaped

    def release_slot(self, provider: str, job_id: str, attempt: int) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM active_slots WHERE provider = ? AND job_id = ? AND attempt = ?",
                (provider, job_id, attempt),
            )
