from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from gpupie.models import (
    AttemptRecord,
    Cooldown,
    JobSpec,
    JobState,
    Pool,
    QuotaState,
    RunResult,
    SpendSummary,
    UsageEvent,
)
from gpupie.storage import (
    DEFAULT_DB_PATH,
    PROVIDER_COOLDOWN_SKU,
    Database,
    JobStore,
    QuotaStore,
    SlotStore,
    SpendStore,
    parse_time_window,
    resolve_db_path,
)
from gpupie.storage.db import dt_to_iso as _dt_to_iso, iso_to_dt as _iso_to_dt
from gpupie.storage.job_store import row_to_attempt, row_to_sweep
from gpupie.storage.quota_store import row_to_pool
from gpupie.storage.slot_store import is_pid_dead as _is_pid_dead
from gpupie.storage.spend import (
    combine_billing_sources as _combine_billing_sources,
    is_actual_billing_event as _is_actual_billing_event,
    is_snapshot_reconcile as _is_snapshot_reconcile,
)


class Ledger:
    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db = Database(db_path)
        self.db_path = self.db.db_path
        self.slot_overrides: dict[str, int] = {}
        self.quota = QuotaStore(self.db)
        self.slots = SlotStore(self.db)
        self.jobs = JobStore(self.db, on_non_user_failure=self._on_non_user_failure)
        self.spend = SpendStore(self.db)

    def _on_non_user_failure(
        self, provider: str, sku: str, now: datetime | None
    ) -> Cooldown | None:
        return self.maybe_trip_rolling_cooldown(provider, sku, now=now)

    def _connection(self) -> Iterator[sqlite3.Connection]:
        return self.db.transaction()

    def _init_schema(self) -> None:
        self.db.init_schema()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        self.db.migrate_schema(conn)

    def _row_to_pool(self, row: sqlite3.Row) -> Pool:
        return row_to_pool(row)

    def _row_to_attempt(self, row: sqlite3.Row) -> AttemptRecord:
        return row_to_attempt(row)

    def _row_to_sweep(self, row: sqlite3.Row) -> dict[str, Any]:
        return row_to_sweep(row)

    def upsert_pool(self, pool: Pool, preserve_usage: bool = False) -> None:
        return self.quota.upsert_pool(pool, preserve_usage)

    def load_pools_yaml(self, yaml_path: str | Path, preserve_usage: bool = True) -> list[Pool]:
        loaded, slots = self.quota.load_pools_yaml(yaml_path, preserve_usage=preserve_usage)
        if slots is not None:
            self.slot_overrides = slots
        return loaded

    def get_pool(self, name: str) -> Pool | None:
        return self.quota.get_pool(name)

    def list_pools(self) -> list[Pool]:
        return self.quota.list_pools()

    def mark_pool_exhausted(self, pool_name: str, until: datetime) -> None:
        return self.quota.mark_pool_exhausted(pool_name, until)

    def record_cooldown(
        self,
        provider: str,
        sku: str,
        reason: str = "",
        now: datetime | None = None,
        base_sec: int = 15,
        max_sec: int = 3600,
    ) -> Cooldown:
        return self.quota.record_cooldown(provider, sku, reason, now, base_sec, max_sec)

    def record_provider_transient(
        self,
        provider: str,
        now: datetime | None = None,
        window_sec: int = 120,
        threshold: int = 2,
        cooldown_sec: int = 120,
    ) -> Cooldown | None:
        return self.quota.record_provider_transient(
            provider, now, window_sec, threshold, cooldown_sec
        )

    def maybe_trip_rolling_cooldown(
        self,
        provider: str,
        sku: str,
        now: datetime | None = None,
        window_minutes: int = 60,
        min_attempts: int = 5,
        fail_rate_threshold: float = 0.8,
        cooldown_minutes: int = 30,
    ) -> Cooldown | None:
        return self.quota.maybe_trip_rolling_cooldown(
            provider,
            sku,
            now,
            window_minutes,
            min_attempts,
            fail_rate_threshold,
            cooldown_minutes,
        )

    def clear_cooldown(self, provider: str, sku: str) -> None:
        return self.quota.clear_cooldown(provider, sku)

    def trip_circuit_breaker(self, provider: str, reason: str, now: datetime | None = None) -> None:
        return self.quota.trip_circuit_breaker(provider, reason, now)

    def clear_circuit_breaker(self, provider: str) -> None:
        return self.quota.clear_circuit_breaker(provider)

    def get_quota_state(
        self, slot_limits: dict[str, int] | None = None, now: datetime | None = None
    ) -> QuotaState:
        return self.quota.get_quota_state(slot_limits, now)

    def acquire_slot(
        self, provider: str, job_id: str, attempt: int, handle_id: str, limit: int,
        *, require_existing: bool = False,
    ) -> bool:
        return self.slots.acquire_slot(provider, job_id, attempt, handle_id, limit, require_existing=require_existing)

    def heartbeat_slot(
        self,
        provider: str,
        job_id: str,
        attempt: int,
        now: datetime | None = None,
        handle_id: str | None = None,
    ) -> None:
        return self.slots.heartbeat_slot(provider, job_id, attempt, now, handle_id)

    def reap_stale_slots(
        self,
        pending_timeout_sec: int = 300,
        heartbeat_timeout_sec: int = 600,
        check_pid: bool = True,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        return self.slots.reap_stale_slots(
            pending_timeout_sec, heartbeat_timeout_sec, check_pid, now
        )

    def release_slot(self, provider: str, job_id: str, attempt: int) -> None:
        return self.slots.release_slot(provider, job_id, attempt)

    def create_job(self, spec: JobSpec, state: JobState = JobState.QUEUED) -> None:
        return self.jobs.create_job(spec, state)

    def update_job(
        self, job_id: str, state: JobState, result: RunResult | None = None,
        *, expected_states: Sequence[JobState] | None = None,
    ) -> bool:
        return self.jobs.update_job(job_id, state, result, expected_states=expected_states)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get_job(job_id)

    def list_queued_jobs(self, limit: int = 20) -> list[JobSpec]:
        return self.jobs.list_queued_jobs(limit)

    def claim_queued_job(self, job_id: str) -> bool:
        return self.jobs.claim_queued_job(job_id)

    def list_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.jobs.list_jobs(limit)

    def record_attempt(self, record: AttemptRecord) -> None:
        return self.jobs.record_attempt(record)

    def get_attempts(self, job_id: str) -> list[AttemptRecord]:
        return self.jobs.get_attempts(job_id)

    def list_attempts(self, job_id: str | None = None, limit: int = 100) -> list[AttemptRecord]:
        return self.jobs.list_attempts(job_id, limit)

    def query_workload_telemetry_history(
        self, workload_sig: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        return self.jobs.query_workload_telemetry_history(workload_sig, limit)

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
        return self.jobs.upsert_sweep(
            sweep_id,
            name,
            status,
            total,
            succeeded,
            failed,
            spec_json,
            result_json,
        )

    def get_sweep(self, sweep_id: str) -> dict[str, Any] | None:
        return self.jobs.get_sweep(sweep_id)

    def list_sweeps(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.jobs.list_sweeps(limit)

    def record_usage(self, event: UsageEvent) -> None:
        return self.spend.record_usage(event)

    def list_usage_events(self, job_id: str | None = None) -> list[UsageEvent]:
        return self.spend.list_usage_events(job_id)

    def summarize_spend(
        self,
        *,
        provider: str | None = None,
        providers: Sequence[str] | None = None,
        pool: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        now: datetime | None = None,
    ) -> SpendSummary:
        return self.spend.summarize_spend(
            provider=provider, providers=providers, pool=pool, since=since, until=until, now=now
        )
