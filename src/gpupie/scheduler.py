from __future__ import annotations

import inspect
import threading
import time
from typing import TYPE_CHECKING, Any

from gpupie.telemetry_advisor import check_low_pool_alerts

if TYPE_CHECKING:
    from gpupie.runner import JobRunner


def reap_provider_orphans(provider: Any, *, slot_active: bool) -> list[str] | None:
    if slot_active:
        return None
    if getattr(provider, "provider_type", None) == "colab":
        params = inspect.signature(provider.reap_orphans).parameters
        if "force_untracked" in params:
            return list(provider.reap_orphans(force_untracked=True))
    return list(provider.reap_orphans())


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
            active_slots = self.runner.ledger.get_quota_state().slots
            for provider in self.runner.router.providers:
                slot = active_slots.get(provider.name)
                slot_active = slot is not None and slot.active > 0
                if slot_active:
                    reaped_orphans[provider.name] = []
                    continue
                try:
                    reaped = reap_provider_orphans(provider, slot_active=slot_active)
                    reaped_orphans[provider.name] = reaped if reaped is not None else []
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
