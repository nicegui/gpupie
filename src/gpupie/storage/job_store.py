from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Callable

from gpupie.models import (
    AttemptRecord,
    AttemptState,
    FailureClass,
    JobSpec,
    JobState,
    RunResult,
    utc_now,
)
from gpupie.storage.db import Database, dt_to_iso, iso_to_dt


def row_to_attempt(row: sqlite3.Row) -> AttemptRecord:
    return AttemptRecord(
        job_id=row["job_id"],
        attempt=row["attempt"],
        provider=row["provider"],
        sku=row["sku"],
        pool=row["pool"],
        state=AttemptState(row["state"]),
        exit_code=row["exit_code"],
        failure=FailureClass(row["failure"]) if row["failure"] else None,
        started_at=iso_to_dt(row["started_at"]) or utc_now(),
        finished_at=iso_to_dt(row["finished_at"]),
        elapsed_sec=row["elapsed_sec"],
        cost_units=row["cost_units"],
        log_tail=row["log_tail"],
        gpu_util_avg=row["gpu_util_avg"],
        vram_peak_gb=row["vram_peak_gb"],
        cpu_util_avg=row["cpu_util_avg"],
        extra=json.loads(row["extra_json"] or "{}"),
    )


def row_to_sweep(row: sqlite3.Row) -> dict[str, Any]:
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


class JobStore:
    def __init__(
        self,
        db: Database,
        on_non_user_failure: Callable[[str, str, datetime | None], Any] | None = None,
    ) -> None:
        self.db = db
        self.on_non_user_failure = on_non_user_failure

    def create_job(self, spec: JobSpec, state: JobState = JobState.QUEUED) -> None:
        ts = dt_to_iso(utc_now())
        with self.db.transaction() as conn:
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
        *,
        expected_states: Sequence[JobState] | None = None,
    ) -> bool:
        query = """
            UPDATE jobs SET state = ?, result_json = COALESCE(?, result_json), updated_at = ?
            WHERE job_id = ?
        """
        params = [state.value, result.model_dump_json() if result is not None else None,
                  dt_to_iso(utc_now()), job_id]
        if expected_states is not None:
            if not expected_states:
                return False
            placeholders = ", ".join("?" for _ in expected_states)
            query += f" AND state IN ({placeholders})"
            params.extend(expected.value for expected in expected_states)
        with self.db.transaction() as conn:
            return conn.execute(query, params).rowcount > 0

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            return {
                "job_id": row["job_id"],
                "state": JobState(row["state"]),
                "spec": JobSpec.model_validate_json(row["spec_json"]),
                "result": RunResult.model_validate_json(row["result_json"])
                if row["result_json"]
                else None,
                "created_at": iso_to_dt(row["created_at"]),
                "updated_at": iso_to_dt(row["updated_at"]),
            }

    def list_queued_jobs(self, limit: int = 20) -> list[JobSpec]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT spec_json FROM jobs WHERE state = ? ORDER BY created_at ASC LIMIT ?",
                (JobState.QUEUED.value, limit),
            ).fetchall()
            return [JobSpec.model_validate_json(row["spec_json"]) for row in rows]

    def claim_queued_job(self, job_id: str) -> bool:
        ts_iso = dt_to_iso(utc_now())
        with self.db.transaction(immediate=True) as conn:
            cursor = conn.execute(
                "UPDATE jobs SET state = ?, updated_at = ? WHERE job_id = ? AND state = ?",
                (JobState.RUNNING.value, ts_iso, job_id, JobState.QUEUED.value),
            )
            return cursor.rowcount == 1

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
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
                attempts_by_job[arow["job_id"]].append(row_to_attempt(arow))
            return [
                {
                    "job_id": row["job_id"],
                    "state": JobState(row["state"]),
                    "spec": JobSpec.model_validate_json(row["spec_json"]),
                    "result": RunResult.model_validate_json(row["result_json"])
                    if row["result_json"]
                    else None,
                    "attempts": attempts_by_job.get(row["job_id"], []),
                    "created_at": iso_to_dt(row["created_at"]),
                    "updated_at": iso_to_dt(row["updated_at"]),
                }
                for row in rows
            ]

    def record_attempt(self, record: AttemptRecord) -> None:
        with self.db.transaction() as conn:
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
                    dt_to_iso(record.started_at),
                    dt_to_iso(record.finished_at),
                    record.elapsed_sec,
                    record.cost_units,
                    record.log_tail,
                    record.gpu_util_avg,
                    record.vram_peak_gb,
                    record.cpu_util_avg,
                    json.dumps(record.extra),
                ),
            )

        if (
            self.on_non_user_failure is not None
            and record.state == AttemptState.FAILED
            and record.failure != FailureClass.USER_ERROR
        ):
            self.on_non_user_failure(record.provider, record.sku, record.finished_at)

    def get_attempts(self, job_id: str) -> list[AttemptRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM attempts WHERE job_id = ? ORDER BY attempt ASC",
                (job_id,),
            ).fetchall()
            return [row_to_attempt(row) for row in rows]

    def list_attempts(self, job_id: str | None = None, limit: int = 100) -> list[AttemptRecord]:
        with self.db.transaction() as conn:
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
            return [row_to_attempt(row) for row in rows]

    def query_workload_telemetry_history(
        self,
        workload_sig: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        from gpupie.telemetry_advisor import compute_workload_signature

        scan_limit = max(200, limit * 10)
        with self.db.transaction() as conn:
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
        ts = dt_to_iso(utc_now()) or ""
        with self.db.transaction() as conn:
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
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM sweeps WHERE sweep_id = ?",
                (sweep_id,),
            ).fetchone()
            return row_to_sweep(row) if row is not None else None

    def list_sweeps(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM sweeps ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [row_to_sweep(row) for row in rows]
