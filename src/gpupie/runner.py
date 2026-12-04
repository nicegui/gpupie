from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord,
    AttemptState,
    FailureClass,
    Handle,
    JobSpec,
    JobState,
    RoutingPlan,
    RunResult,
    UsageEvent,
    utc_now,
)
from gpupie.router import Router

DEFAULT_OUTPUTS_ROOT = Path.home() / ".local" / "share" / "gpupie" / "outputs"


class JobRunner:
    def __init__(
        self,
        router: Router,
        ledger: Ledger,
        outputs_root: str | Path | None = None,
        poll_interval_sec: float = 0.05,
        max_attempts: int = 8,
    ) -> None:
        self.router = router
        self.ledger = ledger
        self.outputs_root = Path(outputs_root).expanduser() if outputs_root else DEFAULT_OUTPUTS_ROOT
        self.outputs_root.mkdir(parents=True, exist_ok=True)
        self.poll_interval_sec = poll_interval_sec
        self.max_attempts = max_attempts
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_handles: dict[str, tuple[str, Handle]] = {}
        self._threads: dict[str, threading.Thread] = {}

    def submit_async(self, spec: JobSpec) -> tuple[str, RoutingPlan]:
        plan = self.router.explain(spec)
        self.ledger.create_job(spec, state=JobState.QUEUED)
        cancel_event = threading.Event()
        with self._lock:
            self._cancel_events[spec.job_id] = cancel_event

        thread = threading.Thread(
            target=self.run,
            args=(spec,),
            daemon=True,
            name=f"gpupie-job-{spec.job_id}",
        )
        with self._lock:
            self._threads[spec.job_id] = thread
        thread.start()
        return spec.job_id, plan

    def wait(self, job_id: str, max_sec: float = 120.0) -> dict[str, Any]:
        capped = max(0.0, min(float(max_sec), 120.0))
        deadline = time.monotonic() + capped
        while True:
            job = self.ledger.get_job(job_id)
            if job is None:
                return {"job_id": job_id, "found": False}
            if job["state"] in (JobState.OK, JobState.FAILED, JobState.CANCELLED):
                return self.status_payload(job_id)
            if time.monotonic() >= deadline:
                return self.status_payload(job_id)
            time.sleep(min(0.1, self.poll_interval_sec))

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            active = self._active_handles.get(job_id)

        if active is not None:
            provider_name, handle = active
            provider = self.router.get_provider(provider_name)
            if provider is not None:
                provider.cancel(handle)

        job = self.ledger.get_job(job_id)
        if job is None:
            return False
        if job["state"] in (JobState.QUEUED, JobState.RUNNING):
            self.ledger.update_job(
                job_id,
                JobState.CANCELLED,
                result=RunResult(
                    job_id=job_id,
                    status="cancelled",
                    attempts=self.ledger.get_attempts(job_id),
                ),
            )
            return True
        return False

    def status_payload(self, job_id: str) -> dict[str, Any]:
        job = self.ledger.get_job(job_id)
        if job is None:
            return {"job_id": job_id, "found": False}
        attempts = self.ledger.get_attempts(job_id)
        result: RunResult | None = job["result"]
        return {
            "job_id": job_id,
            "found": True,
            "state": job["state"].value,
            "attempts": [a.model_dump(mode="json") for a in attempts],
            "result": result.model_dump(mode="json") if result is not None else None,
            "created_at": job["created_at"].isoformat() if job["created_at"] else None,
            "updated_at": job["updated_at"].isoformat() if job["updated_at"] else None,
        }

    def logs(self, job_id: str, tail: int = 200) -> str:
        with self._lock:
            active = self._active_handles.get(job_id)
        if active is not None:
            provider_name, handle = active
            provider = self.router.get_provider(provider_name)
            if provider is not None:
                return provider.logs(handle, tail=tail)

        attempts = self.ledger.get_attempts(job_id)
        if not attempts:
            return ""
        lines = attempts[-1].log_tail.splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def artifacts(self, job_id: str) -> dict[str, Any]:
        job = self.ledger.get_job(job_id)
        if job is None:
            return {"job_id": job_id, "found": False, "committed": False, "artifacts": []}
        result: RunResult | None = job["result"]
        if result is None or not result.outputs_uri:
            return {"job_id": job_id, "found": True, "committed": False, "outputs_uri": None, "artifacts": []}
        marker = Path(result.outputs_uri) / "COMMITTED"
        return {
            "job_id": job_id,
            "found": True,
            "committed": marker.exists(),
            "outputs_uri": result.outputs_uri,
            "artifacts": result.artifacts,
        }

    def run(self, spec: JobSpec, now: datetime | None = None) -> RunResult:
        self.ledger.create_job(spec, state=JobState.RUNNING)
        with self._lock:
            cancel_event = self._cancel_events.setdefault(spec.job_id, threading.Event())

        attempts: list[AttemptRecord] = []
        metered: dict[str, float] = {}
        excluded_skus: set[tuple[str, str]] = set()
        transient_counts: dict[tuple[str, str], int] = {}
        oom_retried = False
        min_vram_floor = spec.resources.min_vram_gb
        last_failure: FailureClass | None = None
        last_log_tail = ""

        for attempt_num in range(1, self.max_attempts + 1):
            if cancel_event.is_set():
                return self._finalize_cancelled(spec.job_id, attempts, metered, last_log_tail)

            effective_spec = spec.model_copy(
                update={
                    "resources": spec.resources.model_copy(update={"min_vram_gb": min_vram_floor}),
                    "extra": {**spec.extra, "_attempt": attempt_num},
                }
            )
            plan = self.router.explain(effective_spec, now=now)
            quotes = [q for q in plan.quotes if (q.provider, q.sku) not in excluded_skus]
            if not quotes:
                failure = last_failure or FailureClass.CAPACITY
                result = RunResult(
                    job_id=spec.job_id,
                    status="failed",
                    failure=failure,
                    attempts=attempts,
                    metered=metered,
                    log_tail=last_log_tail,
                    extra={"rejects": [r.model_dump(mode="json") for r in plan.rejects]},
                )
                self.ledger.update_job(spec.job_id, JobState.FAILED, result=result)
                return result

            quote = quotes[0]
            provider = self.router.get_provider(quote.provider)
            if provider is None:
                excluded_skus.add((quote.provider, quote.sku))
                continue

            caps = provider.capabilities()
            sku_spec = next((s for s in caps.skus if s.sku == quote.sku), None)
            acquired = self.ledger.acquire_slot(
                provider=quote.provider,
                job_id=spec.job_id,
                attempt=attempt_num,
                handle_id=f"pending-{spec.job_id}-{attempt_num}",
                limit=caps.max_slots,
            )
            if not acquired:
                excluded_skus.add((quote.provider, quote.sku))
                continue

            attempt_spec = effective_spec.model_copy(
                update={"extra": {**effective_spec.extra, "_sku": quote.sku, "_pool": quote.pool}}
            )
            started_at = now or utc_now()
            handle: Handle | None = None

            try:
                handle = provider.launch(attempt_spec)
                with self._lock:
                    self._active_handles[spec.job_id] = (quote.provider, handle)

                status = provider.poll(handle)
                while status.state in (AttemptState.PENDING, AttemptState.RUNNING):
                    if cancel_event.is_set():
                        provider.cancel(handle)
                        return self._finalize_cancelled(spec.job_id, attempts, metered, provider.logs(handle, tail=200))
                    time.sleep(self.poll_interval_sec)
                    status = provider.poll(handle)

                log_tail = provider.logs(handle, tail=200)
                last_log_tail = log_tail

                setup_sec = sku_spec.setup_sec if sku_spec is not None else 0
                units_per_hour = sku_spec.units_per_hour if sku_spec is not None else 0.0
                cost_units = ((status.elapsed_sec + setup_sec) / 3600.0) * units_per_hour
                pool = self.ledger.get_pool(quote.pool)
                if pool is not None and pool.unit != "none" and cost_units > 0:
                    self.ledger.record_usage(
                        UsageEvent(
                            pool=pool.name,
                            provider=quote.provider,
                            sku=quote.sku,
                            job_id=spec.job_id,
                            attempt=attempt_num,
                            units=cost_units,
                            unit=pool.unit,
                            source="metered",
                            recorded_at=now or utc_now(),
                        )
                    )
                    metered[pool.name] = metered.get(pool.name, 0.0) + cost_units

                if (
                    status.state == AttemptState.SUCCEEDED
                    and status.exit_code in (None, 0)
                    and not status.provider_signal
                ):
                    dest_dir = Path(
                        spec.outputs_dest or (self.outputs_root / spec.job_id / f"attempt-{attempt_num}")
                    ).expanduser()
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    artifacts = provider.fetch_outputs(handle, str(dest_dir))
                    committed_payload = {
                        "job_id": spec.job_id,
                        "attempt": attempt_num,
                        "provider": quote.provider,
                        "sku": quote.sku,
                        "committed_at": utc_now().isoformat(),
                        "artifacts": artifacts,
                    }
                    (dest_dir / "COMMITTED").write_text(
                        json.dumps(committed_payload, indent=2),
                        encoding="utf-8",
                    )

                    record = AttemptRecord(
                        job_id=spec.job_id,
                        attempt=attempt_num,
                        provider=quote.provider,
                        sku=quote.sku,
                        pool=quote.pool,
                        state=AttemptState.SUCCEEDED,
                        exit_code=0,
                        failure=None,
                        started_at=started_at,
                        finished_at=now or utc_now(),
                        elapsed_sec=status.elapsed_sec,
                        cost_units=cost_units,
                        log_tail=log_tail,
                    )
                    self.ledger.record_attempt(record)
                    attempts.append(record)

                    result = RunResult(
                        job_id=spec.job_id,
                        status="ok",
                        failure=None,
                        attempts=attempts,
                        outputs_uri=str(dest_dir),
                        artifacts=artifacts,
                        metered=metered,
                        log_tail=log_tail,
                    )
                    self.ledger.update_job(spec.job_id, JobState.OK, result=result)
                    return result

                failure = classify_failure(status.exit_code, log_tail, status.provider_signal) or FailureClass.USER_ERROR
                last_failure = failure
                record = AttemptRecord(
                    job_id=spec.job_id,
                    attempt=attempt_num,
                    provider=quote.provider,
                    sku=quote.sku,
                    pool=quote.pool,
                    state=AttemptState.FAILED,
                    exit_code=status.exit_code,
                    failure=failure,
                    started_at=started_at,
                    finished_at=now or utc_now(),
                    elapsed_sec=status.elapsed_sec,
                    cost_units=cost_units,
                    log_tail=log_tail,
                )
                self.ledger.record_attempt(record)
                attempts.append(record)

                if self._handle_failure(
                    failure=failure,
                    quote_provider=quote.provider,
                    quote_sku=quote.sku,
                    quote_pool=quote.pool,
                    quote_vram=quote.vram_gb,
                    now=now,
                    excluded_skus=excluded_skus,
                    transient_counts=transient_counts,
                ):
                    if failure == FailureClass.OOM:
                        if oom_retried:
                            break
                        oom_retried = True
                        min_vram_floor = max(min_vram_floor, quote.vram_gb + 1)
                    continue
                break
            except Exception as exc:
                signal = getattr(exc, "provider_signal", None) or str(exc)
                failure = classify_failure(None, str(exc), provider_signal=signal) or FailureClass.INFRA_TRANSIENT
                last_failure = failure
                last_log_tail = str(exc)
                record = AttemptRecord(
                    job_id=spec.job_id,
                    attempt=attempt_num,
                    provider=quote.provider,
                    sku=quote.sku,
                    pool=quote.pool,
                    state=AttemptState.FAILED,
                    exit_code=None,
                    failure=failure,
                    started_at=started_at,
                    finished_at=now or utc_now(),
                    elapsed_sec=0.0,
                    cost_units=0.0,
                    log_tail=last_log_tail,
                )
                self.ledger.record_attempt(record)
                attempts.append(record)
                if not self._handle_failure(
                    failure=failure,
                    quote_provider=quote.provider,
                    quote_sku=quote.sku,
                    quote_pool=quote.pool,
                    quote_vram=quote.vram_gb,
                    now=now,
                    excluded_skus=excluded_skus,
                    transient_counts=transient_counts,
                ):
                    break
            finally:
                self.ledger.release_slot(quote.provider, spec.job_id, attempt_num)
                with self._lock:
                    self._active_handles.pop(spec.job_id, None)

        result = RunResult(
            job_id=spec.job_id,
            status="failed",
            failure=last_failure,
            attempts=attempts,
            metered=metered,
            log_tail=last_log_tail,
        )
        self.ledger.update_job(spec.job_id, JobState.FAILED, result=result)
        return result

    def _handle_failure(
        self,
        failure: FailureClass,
        quote_provider: str,
        quote_sku: str,
        quote_pool: str,
        quote_vram: int,
        now: datetime | None,
        excluded_skus: set[tuple[str, str]],
        transient_counts: dict[tuple[str, str], int],
    ) -> bool:
        ts = now or utc_now()
        if failure == FailureClass.USER_ERROR:
            return False
        if failure == FailureClass.OOM:
            return True
        if failure == FailureClass.CAPACITY:
            self.ledger.record_cooldown(quote_provider, quote_sku, reason="CAPACITY", now=ts)
            return True
        if failure == FailureClass.INFRA_TRANSIENT:
            key = (quote_provider, quote_sku)
            transient_counts[key] = transient_counts.get(key, 0) + 1
            if transient_counts[key] >= 2:
                self.ledger.record_cooldown(quote_provider, quote_sku, reason="INFRA_TRANSIENT", now=ts)
                excluded_skus.add(key)
            return True
        if failure == FailureClass.QUOTA_EXHAUSTED:
            pool = self.ledger.get_pool(quote_pool)
            until = pool.resets_at if (pool is not None and pool.resets_at and pool.resets_at > ts) else ts + timedelta(hours=24)
            self.ledger.mark_pool_exhausted(quote_pool, until)
            return True
        if failure == FailureClass.AUTH:
            self.ledger.trip_circuit_breaker(quote_provider, reason="AUTH", now=ts)
            return True
        if failure in (FailureClass.PREEMPTED, FailureClass.DEADLINE):
            excluded_skus.add((quote_provider, quote_sku))
            return True
        return False

    def _finalize_cancelled(
        self,
        job_id: str,
        attempts: list[AttemptRecord],
        metered: dict[str, float],
        log_tail: str,
    ) -> RunResult:
        result = RunResult(
            job_id=job_id,
            status="cancelled",
            failure=None,
            attempts=attempts,
            metered=metered,
            log_tail=log_tail,
        )
        self.ledger.update_job(job_id, JobState.CANCELLED, result=result)
        return result
