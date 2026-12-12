from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from gpupie.bootstrap import build_bootstrap_wrapper_cmd, parse_bootstrap_config
from gpupie.checkpoint import CheckpointConfig, build_checkpoint_wrapper_cmd, parse_checkpoint_config
from gpupie.failure_policy import FailurePolicy
from gpupie.lease_pool import LeasePool
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord, AttemptState, AttemptStatus, FailureClass, Handle, JobSpec, JobState,
    Lease, Provider, Quote, ReapableSlotProvider, RoutingPlan, RunResult, UsageEvent, get_provider_type, utc_now,
)
from gpupie.router import Router
from gpupie.scheduler import QueueScheduler
from gpupie.telemetry_advisor import WebhookNotifier, check_low_pool_alerts
DEFAULT_OUTPUTS_ROOT = Path.home() / ".local" / "share" / "gpupie" / "outputs"
DEFAULT_HEARTBEAT_INTERVAL_SEC = 30.0
ALERT_DEDUP_WINDOW_SEC = 6 * 3600

def _extract_telemetry(status: AttemptStatus) -> dict[str, float | None]:
    raw = status.telemetry or {}
    return {key: float(raw[key]) if raw.get(key) is not None else None
            for key in ("gpu_util_avg", "vram_peak_gb", "cpu_util_avg")}


@dataclass
class RunProgress:
    attempts: list[AttemptRecord] = field(default_factory=list)
    metered: dict[str, float] = field(default_factory=dict)
    excluded_skus: set[tuple[str, str]] = field(default_factory=set)
    transient_counts: dict[tuple[str, str], int] = field(default_factory=dict)
    oom_retried: bool = False
    min_vram_floor: int = 0
    last_failure: FailureClass | None = None
    last_log_tail: str = ""


class JobRunner:
    def __init__(
        self, router: Router, ledger: Ledger, outputs_root: str | Path | None = None,
        poll_interval_sec: float = 0.05, max_attempts: int = 8, default_lease_ttl_sec: int = 1800,
        notifier: WebhookNotifier | None = None, transient_backoff_sec: float = 2.0,
    ) -> None:
        self.router = router
        self.ledger = ledger
        self.outputs_root = Path(outputs_root).expanduser() if outputs_root else DEFAULT_OUTPUTS_ROOT
        self.outputs_root.mkdir(parents=True, exist_ok=True)
        self.poll_interval_sec = poll_interval_sec
        self.max_attempts = max_attempts
        self.default_lease_ttl_sec = default_lease_ttl_sec
        self.notifier = notifier if notifier is not None else WebhookNotifier()
        self.transient_backoff_sec = max(0.0, float(transient_backoff_sec))
        self._lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_handles: dict[str, tuple[str, Handle]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self.lease_pool = LeasePool(default_lease_ttl_sec, self._lock, db=self.ledger.db)
        self._warm_leases = self.lease_pool._warm_leases
        self._register_persisted_leases()
        self._alert_sent_at: dict[str, datetime] = {}

    def _register_persisted_leases(self) -> None:
        for lease in self.lease_pool.warm_leases(utc_now()):
            provider = self.router.get_provider(lease.provider)
            if provider is None:
                continue
            register_fn = getattr(provider, "register_lease", None)
            if callable(register_fn):
                try:
                    register_fn(lease)
                except Exception as exc:
                    print(
                        f"[gpupie:lease] register_lease failed for {lease.provider} {lease.lease_id}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
    def _notify_dedup(
        self, key: str, event: str, text: str, data: dict[str, Any] | None = None,
        *, window_sec: float = ALERT_DEDUP_WINDOW_SEC, now: datetime | None = None,
    ) -> bool:
        ts = now or utc_now()
        with self._lock:
            last_sent = self._alert_sent_at.get(key)
            if last_sent is not None and (ts - last_sent).total_seconds() < window_sec:
                return False
        sent = self.notifier.notify(event, text, data)
        if sent:
            with self._lock:
                self._alert_sent_at[key] = ts
        return sent
    def _notify_idle_gpu(self, spec: JobSpec, telemetry_advice: dict[str, Any], now: datetime | None = None) -> bool:
        workload_sig = str(telemetry_advice.get("workload_sig") or spec.job_id)
        raw_warnings = telemetry_advice.get("warnings")
        detail = "; ".join(str(item) for item in raw_warnings) if isinstance(raw_warnings, list) and raw_warnings else "low GPU utilization detected"
        text = f"[gpupie] idle GPU detected for workload={workload_sig} (job={spec.job_id}): {detail}"
        return self._notify_dedup(f"idle_gpu:{workload_sig}", "idle_gpu", text,
                                  data={"job_id": spec.job_id, **telemetry_advice}, now=now)
    def _notify_completion(self, spec: JobSpec, result: RunResult) -> bool:
        if spec.extra.get("notify") is not True and os.environ.get("GPUPIE_NOTIFY_ALL") != "1":
            return False
        last = result.attempts[-1] if result.attempts else None
        provider = last.provider if last is not None else "none"
        sku = last.sku if last is not None else "none"
        elapsed_sec = sum(attempt.elapsed_sec for attempt in result.attempts)
        cost_units = sum(attempt.cost_units for attempt in result.attempts)
        gpu_util_avg = last.gpu_util_avg if last is not None else None
        gpu_str = f"{gpu_util_avg:.1f}%" if gpu_util_avg is not None else "n/a"
        parts = [
            f"[gpupie] job {result.job_id} {result.status}", f"{provider}/{sku}",
            f"elapsed={elapsed_sec:.1f}s", f"cost={cost_units:.4f}", f"gpu_util_avg={gpu_str}",
        ]
        if result.failure is not None:
            parts.append(f"failure={result.failure.value}")
        return self.notifier.notify("job_completed", " | ".join(parts), data={
            "job_id": result.job_id, "status": result.status, "provider": provider, "sku": sku,
            "elapsed_sec": elapsed_sec, "cost_units": cost_units, "metered": dict(result.metered),
            "gpu_util_avg": gpu_util_avg, "failure": result.failure.value if result.failure is not None else None,
        })
    def warm_leases(self, now: datetime | None = None) -> list[Lease]:
        return self.lease_pool.warm_leases(now or utc_now())
    def submit_async(self, spec: JobSpec, *, create_job: bool = True) -> tuple[str, RoutingPlan]:
        plan = self.router.explain(spec)
        if create_job:
            self.ledger.create_job(spec, state=JobState.QUEUED)
        cancel_event = threading.Event()
        with self._lock:
            self._cancel_events[spec.job_id] = cancel_event
        thread = threading.Thread(target=self.run, args=(spec,), daemon=True, name=f"gpupie-job-{spec.job_id}")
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
        job = self.ledger.get_job(job_id)
        if job is None or job["state"] not in (JobState.QUEUED, JobState.RUNNING):
            return False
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
            return self.ledger.update_job(job_id, JobState.CANCELLED, result=RunResult(
                job_id=job_id, status="cancelled", attempts=self.ledger.get_attempts(job_id)),
                expected_states=(JobState.QUEUED, JobState.RUNNING))
        return False
    def status_payload(self, job_id: str) -> dict[str, Any]:
        job = self.ledger.get_job(job_id)
        if job is None:
            return {"job_id": job_id, "found": False}
        attempts = self.ledger.get_attempts(job_id)
        result: RunResult | None = job["result"]
        return {
            "job_id": job_id, "found": True, "state": job["state"].value,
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
        return {"job_id": job_id, "found": True, "committed": marker.exists(),
                "outputs_uri": result.outputs_uri, "artifacts": result.artifacts}
    def reap_stale_slots(
        self, pending_timeout_sec: int = 300, heartbeat_timeout_sec: int = 600,
        check_pid: bool = True, now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            reaped = self.ledger.reap_stale_slots(pending_timeout_sec=pending_timeout_sec,
                                                  heartbeat_timeout_sec=heartbeat_timeout_sec, check_pid=check_pid, now=now)
            local_handles = []
            for slot in reaped:
                active = self._active_handles.get(slot["job_id"])
                if active and active[0] == slot["provider"] and active[1].attempt == slot["attempt"]:
                    local_handles.append(self._active_handles.pop(slot["job_id"]))
        for provider_name, handle in local_handles:
            provider = self.router.get_provider(provider_name)
            if provider is not None:
                self._cancel_and_discard(provider, handle, None)
        for slot in reaped:
            provider_name = str(slot.get("provider") or "")
            provider = self.router.get_provider(provider_name)
            if isinstance(provider, ReapableSlotProvider):
                try:
                    stopped = bool(provider.stop_reaped_slot(slot))
                except Exception as exc:
                    stopped = False
                    print(f"[gpupie:reap] stop_reaped_slot failed for {provider_name} {slot.get('job_id')}: {exc}",
                          file=sys.stderr, flush=True)
                if stopped:
                    slot["remote_stopped"] = True
        return reaped
    def run(self, spec: JobSpec, now: datetime | None = None) -> RunResult:
        self.ledger.create_job(spec, state=JobState.RUNNING)
        self.reap_stale_slots()
        with self._lock:
            cancel_event = self._cancel_events.setdefault(spec.job_id, threading.Event())
        checkpoint = parse_checkpoint_config(spec)
        progress = RunProgress(min_vram_floor=spec.resources.min_vram_gb)
        policy = FailurePolicy()
        for attempt_num in range(1, self.max_attempts + 1):
            if cancel_event.is_set():
                return self._finalize_cancelled(spec.job_id, progress.attempts, progress.metered, progress.last_log_tail)
            effective_spec = spec.model_copy(update={
                "resources": spec.resources.model_copy(update={"min_vram_gb": progress.min_vram_floor}),
                "extra": {**spec.extra, "_attempt": attempt_num},
                **({"checkpointable": True} if checkpoint is not None else {}),
            })
            quote, rejects = self._select_quote(spec, effective_spec, progress.excluded_skus, now)
            if quote is None:
                return self._finish_failed(spec, progress, progress.last_failure or FailureClass.CAPACITY, rejects)
            provider = self.router.get_provider(quote.provider)
            if provider is None:
                progress.excluded_skus.add((quote.provider, quote.sku))
                continue
            caps = provider.capabilities()
            slot_limit = self.router.slot_limits().get(quote.provider, caps.max_slots)
            if not self.ledger.acquire_slot(quote.provider, spec.job_id, attempt_num,
                                            f"pending-{spec.job_id}-{attempt_num}", slot_limit):
                progress.excluded_skus.add((quote.provider, quote.sku))
                continue
            attempt_spec = self._prepare_attempt_spec(effective_spec, quote, checkpoint)
            outcome = self._execute_attempt(spec, attempt_spec, quote, provider, caps, slot_limit,
                                            attempt_num, progress, cancel_event, now)
            if isinstance(outcome, RunResult):
                return outcome
            job = self.ledger.get_job(spec.job_id)
            if job and job["state"] in (JobState.FAILED, JobState.CANCELLED):
                return self._terminal_result(job)
            if not self._handle_attempt_failure(policy, outcome, quote, progress, now):
                break
            delay = policy.transient_backoff_delay(self.transient_backoff_sec, outcome, attempt_num,
                                                   self.max_attempts, uniform_fn=random.uniform)
            if delay is not None and cancel_event.wait(timeout=delay):
                return self._finalize_cancelled(spec.job_id, progress.attempts, progress.metered, progress.last_log_tail)
        return self._finish_failed(spec, progress, progress.last_failure)
    def _select_quote(
        self, spec: JobSpec, effective_spec: JobSpec, excluded_skus: set[tuple[str, str]], now: datetime | None
    ) -> tuple[Quote | None, list[dict[str, Any]]]:
        plan = self.router.explain(effective_spec, now=now)
        advice = plan.extra.get("telemetry_advice")
        if isinstance(advice, dict) and advice.get("idle_gpu_detected") is True:
            self._notify_idle_gpu(spec, advice, now=now)
        quote = next((q for q in plan.quotes if (q.provider, q.sku) not in excluded_skus), None)
        return quote, [reject.model_dump(mode="json") for reject in plan.rejects]
    def _prepare_attempt_spec(self, effective_spec: JobSpec, quote: Quote, checkpoint: CheckpointConfig | None) -> JobSpec:
        extra = {**effective_spec.extra, "_sku": quote.sku, "_pool": quote.pool}
        update: dict[str, Any] = {"extra": extra}
        entry = list(effective_spec.entry)
        if checkpoint is not None:
            existing_env = extra.get("env")
            merged_env = dict(existing_env) if isinstance(existing_env, dict) else {}
            merged_env["MAGPIE_CKPT_REMOTE"] = checkpoint.remote_uri
            extra["env"] = merged_env
            update["checkpointable"] = True
            entry = build_checkpoint_wrapper_cmd(entry, checkpoint)
        provider = self.router.get_provider(quote.provider)
        bootstrap = parse_bootstrap_config(effective_spec, provider_name=get_provider_type(provider) or quote.provider)
        if bootstrap is not None:
            entry = build_bootstrap_wrapper_cmd(entry, bootstrap)
        if checkpoint is not None or bootstrap is not None:
            update["entry"] = entry
        return effective_spec.model_copy(update=update)
    def _poll_until_terminal(
        self, provider: Provider, handle: Handle, quote: Quote, spec: JobSpec, attempt_num: int,
        cancel_event: threading.Event,
    ) -> AttemptStatus | None:
        recorded_handle_id = handle.remote_id
        last_heartbeat = time.monotonic()
        status = provider.poll(handle)
        while status.state in (AttemptState.PENDING, AttemptState.RUNNING):
            handle_id = status.remote_handle_id or (status.extra.get("app_id") if isinstance(status.extra, dict) else None)
            if isinstance(handle_id, str) and handle_id.strip() and handle_id.strip() != recorded_handle_id:
                recorded_handle_id = handle_id.strip()
                self.ledger.heartbeat_slot(quote.provider, spec.job_id, attempt_num, handle_id=recorded_handle_id)
                last_heartbeat = time.monotonic()
            if cancel_event.is_set():
                provider.cancel(handle)
                return None
            if time.monotonic() - last_heartbeat >= DEFAULT_HEARTBEAT_INTERVAL_SEC:
                self.ledger.heartbeat_slot(quote.provider, spec.job_id, attempt_num)
                last_heartbeat = time.monotonic()
            time.sleep(self.poll_interval_sec)
            status = provider.poll(handle)
        return status
    def _record_metered_usage(
        self, spec: JobSpec, quote: Quote, attempt_num: int, status: AttemptStatus,
        units_per_hour: float, setup_sec: int, progress: RunProgress, now: datetime | None,
    ) -> float:
        cost_units = ((status.elapsed_sec + setup_sec) / 3600.0) * units_per_hour
        pool = self.ledger.get_pool(quote.pool)
        if pool is not None and pool.unit != "none" and cost_units > 0:
            self.ledger.record_usage(UsageEvent(
                pool=pool.name, provider=quote.provider, sku=quote.sku, job_id=spec.job_id,
                attempt=attempt_num, units=cost_units, unit=pool.unit, source="metered", recorded_at=now or utc_now(),
            ))
            progress.metered[pool.name] = progress.metered.get(pool.name, 0.0) + cost_units
        return cost_units
    def _record_attempt(
        self, spec: JobSpec, quote: Quote, attempt_num: int, started_at: datetime,
        progress: RunProgress, status: AttemptStatus | None, failure: FailureClass | None,
        cost_units: float, log_tail: str, now: datetime | None,
    ) -> None:
        telemetry = _extract_telemetry(status) if status is not None else {}
        record = AttemptRecord(
            job_id=spec.job_id, attempt=attempt_num, provider=quote.provider, sku=quote.sku,
            pool=quote.pool, state=AttemptState.FAILED if failure else AttemptState.SUCCEEDED,
            exit_code=status.exit_code if failure and status is not None else (0 if not failure else None),
            failure=failure, started_at=started_at, finished_at=now or utc_now(),
            elapsed_sec=status.elapsed_sec if status is not None else 0.0,
            cost_units=cost_units, log_tail=log_tail,
            gpu_util_avg=telemetry.get("gpu_util_avg"), vram_peak_gb=telemetry.get("vram_peak_gb"),
            cpu_util_avg=telemetry.get("cpu_util_avg"),
        )
        self.ledger.record_attempt(record)
        progress.attempts.append(record)
    @staticmethod
    def _terminal_result(job: dict[str, Any]) -> RunResult:
        result = job["result"]
        if result is not None and result.status == job["state"].value:
            return result
        return RunResult(job_id=job["job_id"], status=job["state"].value)

    def _commit_success(
        self, spec: JobSpec, quote: Quote, provider: Provider, handle: Handle, attempt_num: int,
        started_at: datetime, status: AttemptStatus, cost_units: float, progress: RunProgress, now: datetime | None,
    ) -> RunResult:
        dest_dir = Path(spec.outputs_dest or (self.outputs_root / spec.job_id / f"attempt-{attempt_num}")).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        artifacts = provider.fetch_outputs(handle, str(dest_dir))
        (dest_dir / "COMMITTED").write_text(json.dumps({
            "job_id": spec.job_id, "attempt": attempt_num, "provider": quote.provider,
            "sku": quote.sku, "committed_at": utc_now().isoformat(), "artifacts": artifacts,
        }, indent=2), encoding="utf-8")
        finished_at = now or utc_now()
        reusable = self.lease_pool.extract_reusable(provider, handle, spec, finished_at)
        self._record_attempt(spec, quote, attempt_num, started_at, progress, status, None,
                             cost_units, progress.last_log_tail, now)
        result = RunResult(
            job_id=spec.job_id, status="ok", attempts=progress.attempts, outputs_uri=str(dest_dir),
            artifacts=artifacts, metered=progress.metered, log_tail=progress.last_log_tail,
        )
        with self._lock:
            updated = self.ledger.update_job(spec.job_id, JobState.OK, result=result,
                                            expected_states=(JobState.RUNNING, JobState.QUEUED, JobState.PENDING))
            active = self._active_handles.pop(spec.job_id, None)
        if not updated:
            if active is not None:
                self._cancel_and_discard(provider, handle, reusable)
            job = self.ledger.get_job(spec.job_id)
            if job is None:
                raise RuntimeError(f"Job {spec.job_id} disappeared during completion")
            return self._terminal_result(job)
        if reusable is not None:
            self.lease_pool.return_lease(provider, reusable, finished_at)
        self._notify_completion(spec, result)
        return result
    def _execute_attempt(
        self, spec: JobSpec, attempt_spec: JobSpec, quote: Quote, provider: Provider, caps: Any,
        slot_limit: int, attempt_num: int, progress: RunProgress, cancel_event: threading.Event,
        now: datetime | None,
    ) -> RunResult | FailureClass:
        started_at = now or utc_now()
        handle: Handle | None = None
        borrowed = self.lease_pool.borrow(quote.provider, quote.sku, spec.env.env_hash, started_at)
        try:
            handle = provider.launch(attempt_spec, lease=borrowed)
            with self._lock:
                confirmed = self.ledger.acquire_slot(quote.provider, spec.job_id, attempt_num, handle.remote_id,
                                                     slot_limit, require_existing=True)
                if confirmed:
                    self._active_handles[spec.job_id] = (quote.provider, handle)
            if not confirmed:
                self._cancel_and_discard(provider, handle, borrowed)
                progress.last_failure = FailureClass.INFRA_TRANSIENT
                progress.last_log_tail = "slot lost before launch confirmation"
                self._record_attempt(spec, quote, attempt_num, started_at, progress, None, progress.last_failure,
                                     0.0, progress.last_log_tail, now)
                return progress.last_failure
            status = self._poll_until_terminal(provider, handle, quote, spec, attempt_num, cancel_event)
            if status is None:
                self.lease_pool.discard(provider, borrowed, handle)
                return self._finalize_cancelled(spec.job_id, progress.attempts, progress.metered, provider.logs(handle, tail=200))
            progress.last_log_tail = provider.logs(handle, tail=200)
            sku_spec = next((sku for sku in caps.skus if sku.sku == quote.sku), None)
            cost = self._record_metered_usage(spec, quote, attempt_num, status,
                sku_spec.units_per_hour if sku_spec is not None else 0.0,
                sku_spec.setup_sec if sku_spec is not None else 0, progress, now)
            if status.state == AttemptState.SUCCEEDED and status.exit_code in (None, 0) and not status.provider_signal:
                return self._commit_success(spec, quote, provider, handle, attempt_num, started_at, status, cost, progress, now)
            self._cancel_and_discard(provider, handle, borrowed)
            failure = FailurePolicy().classify_attempt(status, progress.last_log_tail)
            progress.last_failure = failure
            self._record_attempt(spec, quote, attempt_num, started_at, progress, status, failure, cost,
                                 progress.last_log_tail, now)
            return failure
        except Exception as exc:
            self._cancel_and_discard(provider, handle, borrowed)
            failure = FailurePolicy().classify_exception(exc)
            progress.last_failure = failure
            progress.last_log_tail = str(exc)
            self._record_attempt(spec, quote, attempt_num, started_at, progress, None, failure, 0.0, str(exc), now)
            return failure
        finally:
            self.ledger.release_slot(quote.provider, spec.job_id, attempt_num)
            with self._lock:
                self._active_handles.pop(spec.job_id, None)
    def _cancel_and_discard(self, provider: Provider, handle: Handle | None, lease: Lease | None) -> None:
        if handle is not None:
            try:
                provider.cancel(handle)
            except Exception:
                pass
        self.lease_pool.discard(provider, lease, handle)
    def _handle_attempt_failure(
        self, policy: FailurePolicy, failure: FailureClass, quote: Quote,
        progress: RunProgress, now: datetime | None,
    ) -> bool:
        if not self._handle_failure(failure, quote.provider, quote.sku, quote.pool, quote.vram_gb,
                                    now, progress.excluded_skus, progress.transient_counts):
            return False
        if failure == FailureClass.OOM:
            should_continue, progress.oom_retried, progress.min_vram_floor = policy.next_oom_state(
                progress.oom_retried, progress.min_vram_floor, quote.vram_gb
            )
            return should_continue
        return True
    def _handle_failure(
        self, failure: FailureClass, quote_provider: str, quote_sku: str, quote_pool: str,
        quote_vram: int, now: datetime | None, excluded_skus: set[tuple[str, str]],
        transient_counts: dict[tuple[str, str], int],
    ) -> bool:
        return FailurePolicy().handle_failure(self.ledger, failure, quote_provider, quote_sku, quote_pool,
                                               now, excluded_skus, transient_counts)
    def _finish_failed(
        self, spec: JobSpec, progress: RunProgress, failure: FailureClass | None,
        rejects: list[dict[str, Any]] | None = None,
    ) -> RunResult:
        result = RunResult(
            job_id=spec.job_id, status="failed", failure=failure, attempts=progress.attempts,
            metered=progress.metered, log_tail=progress.last_log_tail,
            extra={"rejects": rejects} if rejects is not None else {},
        )
        self.ledger.update_job(spec.job_id, JobState.FAILED, result=result)
        self._notify_completion(spec, result)
        return result
    def _finalize_cancelled(
        self, job_id: str, attempts: list[AttemptRecord], metered: dict[str, float], log_tail: str,
    ) -> RunResult:
        result = RunResult(job_id=job_id, status="cancelled", attempts=attempts, metered=metered, log_tail=log_tail)
        self.ledger.update_job(job_id, JobState.CANCELLED, result=result)
        return result
