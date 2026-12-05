from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from gpupie.bootstrap import build_bootstrap_wrapper_cmd, parse_bootstrap_config
from gpupie.checkpoint import build_checkpoint_wrapper_cmd, parse_checkpoint_config
from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    JobState,
    Lease,
    Provider,
    RoutingPlan,
    RunResult,
    UsageEvent,
    utc_now,
)
from gpupie.router import Router
from gpupie.telemetry_advisor import WebhookNotifier, check_low_pool_alerts

DEFAULT_OUTPUTS_ROOT = Path.home() / ".local" / "share" / "gpupie" / "outputs"
DEFAULT_HEARTBEAT_INTERVAL_SEC = 30.0
ALERT_DEDUP_WINDOW_SEC = 6 * 3600


def _extract_telemetry(status: AttemptStatus) -> dict[str, float | None]:
    raw = status.telemetry or {}
    out: dict[str, float | None] = {}
    for key in ("gpu_util_avg", "vram_peak_gb", "cpu_util_avg"):
        val = raw.get(key)
        out[key] = float(val) if val is not None else None
    return out


class JobRunner:
    def __init__(
        self,
        router: Router,
        ledger: Ledger,
        outputs_root: str | Path | None = None,
        poll_interval_sec: float = 0.05,
        max_attempts: int = 8,
        default_lease_ttl_sec: int = 1800,
        notifier: WebhookNotifier | None = None,
        transient_backoff_sec: float = 2.0,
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
        self._warm_leases: dict[tuple[str, str], list[Lease]] = {}
        self._alert_sent_at: dict[str, datetime] = {}

    def _notify_dedup(
        self,
        key: str,
        event: str,
        text: str,
        data: dict[str, Any] | None = None,
        *,
        window_sec: float = ALERT_DEDUP_WINDOW_SEC,
        now: datetime | None = None,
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

    def _notify_idle_gpu(
        self,
        spec: JobSpec,
        telemetry_advice: dict[str, Any],
        now: datetime | None = None,
    ) -> bool:
        workload_sig = str(telemetry_advice.get("workload_sig") or spec.job_id)
        raw_warnings = telemetry_advice.get("warnings")
        detail = (
            "; ".join(str(item) for item in raw_warnings)
            if isinstance(raw_warnings, list) and raw_warnings
            else "low GPU utilization detected"
        )
        text = f"[gpupie] idle GPU detected for workload={workload_sig} (job={spec.job_id}): {detail}"
        return self._notify_dedup(
            f"idle_gpu:{workload_sig}",
            "idle_gpu",
            text,
            data={"job_id": spec.job_id, **telemetry_advice},
            now=now,
        )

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
            f"[gpupie] job {result.job_id} {result.status}",
            f"{provider}/{sku}",
            f"elapsed={elapsed_sec:.1f}s",
            f"cost={cost_units:.4f}",
            f"gpu_util_avg={gpu_str}",
        ]
        if result.failure is not None:
            parts.append(f"failure={result.failure.value}")
        return self.notifier.notify(
            "job_completed",
            " | ".join(parts),
            data={
                "job_id": result.job_id,
                "status": result.status,
                "provider": provider,
                "sku": sku,
                "elapsed_sec": elapsed_sec,
                "cost_units": cost_units,
                "metered": dict(result.metered),
                "gpu_util_avg": gpu_util_avg,
                "failure": result.failure.value if result.failure is not None else None,
            },
        )

    def warm_leases(self, now: datetime | None = None) -> list[Lease]:
        ts = now or utc_now()
        result: list[Lease] = []
        with self._lock:
            for key in list(self._warm_leases.keys()):
                live = [lease for lease in self._warm_leases[key] if lease.expires_at > ts]
                if live:
                    self._warm_leases[key] = live
                    result.extend(live)
                else:
                    self._warm_leases.pop(key, None)
        return result

    def _borrow_lease(
        self,
        provider_name: str,
        sku_name: str,
        env_hash: str,
        now: datetime,
    ) -> Lease | None:
        key = (provider_name, sku_name)
        with self._lock:
            bucket = self._warm_leases.get(key)
            if not bucket:
                return None
            live = [lease for lease in bucket if lease.expires_at > now]
            selected: Lease | None = None
            remaining: list[Lease] = []
            for lease in live:
                if selected is None and (
                    not lease.env_hash or not env_hash or lease.env_hash == env_hash
                ):
                    selected = lease
                else:
                    remaining.append(lease)
            if remaining:
                self._warm_leases[key] = remaining
            else:
                self._warm_leases.pop(key, None)
            return selected

    def _return_lease(self, provider: Provider, lease: Lease, now: datetime) -> None:
        if lease.expires_at <= now:
            return
        key = (lease.provider, lease.sku)
        with self._lock:
            bucket = [
                item
                for item in self._warm_leases.get(key, [])
                if item.expires_at > now and item.lease_id != lease.lease_id
            ]
            bucket.append(lease)
            self._warm_leases[key] = bucket
        register_fn = getattr(provider, "register_lease", None)
        if callable(register_fn):
            try:
                register_fn(lease)
            except Exception:
                pass

    def _discard_lease(self, provider: Provider, lease: Lease | None, handle: Handle | None = None) -> None:
        release_fn = getattr(provider, "release_lease", None)
        if not callable(release_fn):
            return
        candidates: list[str] = []
        if lease is not None:
            candidates.append(lease.lease_id)
            rt_name = str(lease.extra.get("runtime_name") or "").strip()
            if rt_name and rt_name not in candidates:
                candidates.append(rt_name)
        if handle is not None:
            h_rt = str(handle.extra.get("runtime_name") or "").strip()
            if h_rt and h_rt not in candidates:
                candidates.append(h_rt)
            h_lid = str(handle.extra.get("lease_id") or "").strip()
            if h_lid and h_lid not in candidates:
                candidates.append(h_lid)
        for identifier in candidates:
            try:
                release_fn(identifier)
            except Exception:
                pass

    def _extract_reusable_lease(
        self,
        provider: Provider,
        handle: Handle,
        spec: JobSpec,
        now: datetime,
    ) -> Lease | None:
        if handle.extra.get("lease_reusable") is False:
            return None

        raw_lease = handle.extra.get("lease")
        if isinstance(raw_lease, Lease):
            return raw_lease if raw_lease.expires_at > now else None
        if isinstance(raw_lease, dict):
            parsed = Lease.model_validate(raw_lease)
            return parsed if parsed.expires_at > now else None

        build_fn = getattr(provider, "build_lease", None)
        if callable(build_fn):
            built = build_fn(handle, spec)
            if isinstance(built, Lease) and built.expires_at > now:
                return built
            return None

        runtime_name = str(handle.extra.get("runtime_name") or "").strip()
        if runtime_name:
            session_name = str(handle.extra.get("session_name") or "").strip()
            extra: dict[str, Any] = {"runtime_name": runtime_name}
            if session_name:
                extra["session_name"] = session_name
            return Lease(
                lease_id=str(handle.extra.get("lease_id") or runtime_name),
                provider=handle.provider,
                sku=handle.sku,
                env_hash=spec.env.env_hash,
                expires_at=now + timedelta(seconds=self.default_lease_ttl_sec),
                extra=extra,
            )
        return None

    def submit_async(self, spec: JobSpec, *, create_job: bool = True) -> tuple[str, RoutingPlan]:
        plan = self.router.explain(spec)
        if create_job:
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
        job = self.ledger.get_job(job_id)
        if job is None:
            return False
        if job["state"] not in (JobState.QUEUED, JobState.RUNNING):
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

    def reap_stale_slots(
        self,
        pending_timeout_sec: int = 300,
        heartbeat_timeout_sec: int = 600,
        check_pid: bool = True,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        reaped = self.ledger.reap_stale_slots(
            pending_timeout_sec=pending_timeout_sec,
            heartbeat_timeout_sec=heartbeat_timeout_sec,
            check_pid=check_pid,
            now=now,
        )
        for slot in reaped:
            provider_name = str(slot.get("provider") or "")
            provider = self.router.get_provider(provider_name)
            stop_fn = getattr(provider, "stop_reaped_slot", None)
            if callable(stop_fn):
                try:
                    stopped = bool(stop_fn(slot))
                except Exception as exc:
                    stopped = False
                    print(
                        f"[gpupie:reap] stop_reaped_slot failed for {provider_name} {slot.get('job_id')}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                if stopped:
                    slot["remote_stopped"] = True
        return reaped

    def run(self, spec: JobSpec, now: datetime | None = None) -> RunResult:
        self.ledger.create_job(spec, state=JobState.RUNNING)
        self.reap_stale_slots()
        with self._lock:
            cancel_event = self._cancel_events.setdefault(spec.job_id, threading.Event())

        ckpt_cfg = parse_checkpoint_config(spec)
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

            effective_update: dict[str, Any] = {
                "resources": spec.resources.model_copy(update={"min_vram_gb": min_vram_floor}),
                "extra": {**spec.extra, "_attempt": attempt_num},
            }
            if ckpt_cfg is not None:
                effective_update["checkpointable"] = True
            effective_spec = spec.model_copy(update=effective_update)
            plan = self.router.explain(effective_spec, now=now)
            telemetry_advice = plan.extra.get("telemetry_advice")
            if isinstance(telemetry_advice, dict) and telemetry_advice.get("idle_gpu_detected") is True:
                self._notify_idle_gpu(spec, telemetry_advice, now=now)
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
                self._notify_completion(spec, result)
                return result

            quote = quotes[0]
            provider = self.router.get_provider(quote.provider)
            if provider is None:
                excluded_skus.add((quote.provider, quote.sku))
                continue

            caps = provider.capabilities()
            sku_spec = next((s for s in caps.skus if s.sku == quote.sku), None)
            slot_limit = self.router.slot_limits().get(quote.provider, caps.max_slots)
            acquired = self.ledger.acquire_slot(
                provider=quote.provider,
                job_id=spec.job_id,
                attempt=attempt_num,
                handle_id=f"pending-{spec.job_id}-{attempt_num}",
                limit=slot_limit,
            )
            if not acquired:
                excluded_skus.add((quote.provider, quote.sku))
                continue

            attempt_extra: dict[str, Any] = {**effective_spec.extra, "_sku": quote.sku, "_pool": quote.pool}
            attempt_update: dict[str, Any] = {"extra": attempt_extra}
            entry_cmd = list(effective_spec.entry)
            if ckpt_cfg is not None:
                existing_env = attempt_extra.get("env")
                merged_env = dict(existing_env) if isinstance(existing_env, dict) else {}
                merged_env["MAGPIE_CKPT_REMOTE"] = ckpt_cfg.remote_uri
                attempt_extra["env"] = merged_env
                attempt_update["checkpointable"] = True
                entry_cmd = build_checkpoint_wrapper_cmd(entry_cmd, ckpt_cfg)
            bootstrap_cfg = parse_bootstrap_config(effective_spec, provider_name=quote.provider)
            if bootstrap_cfg is not None:
                entry_cmd = build_bootstrap_wrapper_cmd(entry_cmd, bootstrap_cfg)
            if ckpt_cfg is not None or bootstrap_cfg is not None:
                attempt_update["entry"] = entry_cmd
            attempt_spec = effective_spec.model_copy(update=attempt_update)
            started_at = now or utc_now()
            handle: Handle | None = None
            borrowed_lease = self._borrow_lease(
                quote.provider,
                quote.sku,
                spec.env.env_hash,
                started_at,
            )
            slot_released = False

            def _release_slot_once() -> None:
                nonlocal slot_released
                if not slot_released:
                    self.ledger.release_slot(quote.provider, spec.job_id, attempt_num)
                    slot_released = True

            try:
                handle = provider.launch(attempt_spec, lease=borrowed_lease)
                self.ledger.acquire_slot(
                    provider=quote.provider,
                    job_id=spec.job_id,
                    attempt=attempt_num,
                    handle_id=handle.remote_id,
                    limit=slot_limit,
                )
                with self._lock:
                    self._active_handles[spec.job_id] = (quote.provider, handle)

                recorded_handle_id = handle.remote_id
                last_heartbeat = time.monotonic()
                status = provider.poll(handle)
                while status.state in (AttemptState.PENDING, AttemptState.RUNNING):
                    status_app_id = status.extra.get("app_id") if isinstance(status.extra, dict) else None
                    if (
                        isinstance(status_app_id, str)
                        and status_app_id.strip()
                        and status_app_id.strip() != recorded_handle_id
                    ):
                        recorded_handle_id = status_app_id.strip()
                        self.ledger.heartbeat_slot(
                            quote.provider,
                            spec.job_id,
                            attempt_num,
                            handle_id=recorded_handle_id,
                        )
                        last_heartbeat = time.monotonic()
                    if cancel_event.is_set():
                        provider.cancel(handle)
                        self._discard_lease(provider, borrowed_lease, handle)
                        return self._finalize_cancelled(spec.job_id, attempts, metered, provider.logs(handle, tail=200))
                    if time.monotonic() - last_heartbeat >= DEFAULT_HEARTBEAT_INTERVAL_SEC:
                        self.ledger.heartbeat_slot(quote.provider, spec.job_id, attempt_num)
                        last_heartbeat = time.monotonic()
                    time.sleep(self.poll_interval_sec)
                    status = provider.poll(handle)

                log_tail = provider.logs(handle, tail=200)
                last_log_tail = log_tail
                telemetry = _extract_telemetry(status)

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
                    _release_slot_once()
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

                    finished_at = now or utc_now()
                    reusable_lease = self._extract_reusable_lease(provider, handle, spec, finished_at)
                    with self._lock:
                        self._active_handles.pop(spec.job_id, None)
                    if reusable_lease is not None:
                        self._return_lease(provider, reusable_lease, finished_at)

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
                        finished_at=finished_at,
                        elapsed_sec=status.elapsed_sec,
                        cost_units=cost_units,
                        log_tail=log_tail,
                        gpu_util_avg=telemetry["gpu_util_avg"],
                        vram_peak_gb=telemetry["vram_peak_gb"],
                        cpu_util_avg=telemetry["cpu_util_avg"],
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
                    self._notify_completion(spec, result)
                    return result

                if handle is not None:
                    try:
                        provider.cancel(handle)
                    except Exception:
                        pass
                self._discard_lease(provider, borrowed_lease, handle)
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
                    gpu_util_avg=telemetry["gpu_util_avg"],
                    vram_peak_gb=telemetry["vram_peak_gb"],
                    cpu_util_avg=telemetry["cpu_util_avg"],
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
                if failure == FailureClass.OOM:
                    if oom_retried:
                        break
                    oom_retried = True
                    min_vram_floor = max(min_vram_floor, quote.vram_gb + 1)
            except Exception as exc:
                if handle is not None:
                    try:
                        provider.cancel(handle)
                    except Exception:
                        pass
                self._discard_lease(provider, borrowed_lease, handle)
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
                _release_slot_once()
                with self._lock:
                    self._active_handles.pop(spec.job_id, None)

            if (
                failure == FailureClass.INFRA_TRANSIENT
                and attempt_num < self.max_attempts
                and self.transient_backoff_sec > 0
            ):
                delay = self.transient_backoff_sec * random.uniform(0.8, 1.2)
                cancel_event.wait(timeout=delay)
                if cancel_event.is_set():
                    return self._finalize_cancelled(spec.job_id, attempts, metered, last_log_tail)

        result = RunResult(
            job_id=spec.job_id,
            status="failed",
            failure=last_failure,
            attempts=attempts,
            metered=metered,
            log_tail=last_log_tail,
        )
        self.ledger.update_job(spec.job_id, JobState.FAILED, result=result)
        self._notify_completion(spec, result)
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
            self.ledger.record_provider_transient(quote_provider, now=ts)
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


class QueueScheduler:
    def __init__(
        self,
        runner: JobRunner,
        *,
        poll_interval_sec: float = 5.0,
        reap_interval_sec: float = 60.0,
        reconcile_interval_sec: float = 300.0,
        max_dispatch_per_tick: int = 20,
    ) -> None:
        self.runner = runner
        self.poll_interval_sec = poll_interval_sec
        self.reap_interval_sec = reap_interval_sec
        self.reconcile_interval_sec = reconcile_interval_sec
        self.max_dispatch_per_tick = max_dispatch_per_tick
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def tick_once(
        self,
        reap_providers: bool = False,
        reconcile_usage: bool = False,
    ) -> dict[str, Any]:
        reaped_slots = self.runner.reap_stale_slots()
        reaped_orphans: dict[str, list[str]] = {}
        reconciled: dict[str, int] = {}
        dispatched: list[str] = []
        errors: dict[str, str] = {}

        if reap_providers:
            for provider in self.runner.router.providers:
                try:
                    reaped_orphans[provider.name] = list(provider.reap_orphans())
                except Exception as exc:
                    reaped_orphans[provider.name] = []
                    errors[f"reap:{provider.name}"] = str(exc)

        if reconcile_usage:
            for provider in self.runner.router.providers:
                try:
                    events = list(provider.reconcile_usage())
                    recorded = 0
                    for event in events:
                        try:
                            self.runner.ledger.record_usage(event)
                            recorded += 1
                        except Exception:
                            pass
                    reconciled[provider.name] = recorded
                except Exception as exc:
                    reconciled[provider.name] = 0
                    errors[f"reconcile:{provider.name}"] = str(exc)

            for alert in check_low_pool_alerts(self.runner.ledger.list_pools()):
                pool_name = str(alert["pool"])
                pct = float(alert["remaining_ratio"]) * 100.0
                text = (
                    f"[gpupie] low pool quota pool={pool_name} ({alert['provider']}): "
                    f"{alert['remaining']}/{alert['effective_granted']} {alert['unit']} ({pct:.1f}% remaining)"
                )
                self.runner._notify_dedup(
                    f"low_pool:{pool_name}",
                    "low_pool_quota",
                    text,
                    data=alert,
                )

        queued_specs = self.runner.ledger.list_queued_jobs(limit=self.max_dispatch_per_tick)
        for spec in queued_specs:
            try:
                plan = self.runner.router.explain(spec)
                if plan.selected is None:
                    continue
                if self.runner.ledger.claim_queued_job(spec.job_id):
                    self.runner.submit_async(spec, create_job=False)
                    dispatched.append(spec.job_id)
            except Exception as exc:
                errors[f"dispatch:{spec.job_id}"] = str(exc)

        return {
            "reaped_slots": reaped_slots,
            "reaped_orphans": reaped_orphans,
            "reconciled": reconciled,
            "dispatched": dispatched,
            "errors": errors,
        }

    def _loop(self) -> None:
        last_reap = time.monotonic()
        last_reconcile = time.monotonic()
        while not self._stop_event.is_set():
            now_mono = time.monotonic()
            do_reap = (now_mono - last_reap) >= self.reap_interval_sec
            do_reconcile = (now_mono - last_reconcile) >= self.reconcile_interval_sec
            try:
                self.tick_once(reap_providers=do_reap, reconcile_usage=do_reconcile)
            except Exception:
                pass
            if do_reap:
                last_reap = now_mono
            if do_reconcile:
                last_reconcile = now_mono
            self._stop_event.wait(self.poll_interval_sec)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="gpupie-queue-scheduler",
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            thread = self._thread
            self._stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            if self._thread is thread:
                self._thread = None
