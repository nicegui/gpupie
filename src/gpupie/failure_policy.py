from __future__ import annotations

import random
from collections.abc import Callable
from datetime import datetime, timedelta

from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import AttemptStatus, FailureClass, utc_now


class FailurePolicy:
    def classify_attempt(self, status: AttemptStatus, log_tail: str) -> FailureClass:
        return classify_failure(status.exit_code, log_tail, status.provider_signal) or FailureClass.USER_ERROR

    def classify_exception(self, exc: Exception) -> FailureClass:
        signal = getattr(exc, "provider_signal", None) or str(exc)
        return classify_failure(None, str(exc), provider_signal=signal) or FailureClass.INFRA_TRANSIENT

    def handle_failure(
        self,
        ledger: Ledger,
        failure: FailureClass,
        quote_provider: str,
        quote_sku: str,
        quote_pool: str,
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
            ledger.record_cooldown(quote_provider, quote_sku, reason="CAPACITY", now=ts)
            return True
        if failure == FailureClass.INFRA_TRANSIENT:
            key = (quote_provider, quote_sku)
            transient_counts[key] = transient_counts.get(key, 0) + 1
            if transient_counts[key] >= 2:
                ledger.record_cooldown(quote_provider, quote_sku, reason="INFRA_TRANSIENT", now=ts)
                excluded_skus.add(key)
            ledger.record_provider_transient(quote_provider, now=ts)
            return True
        if failure == FailureClass.QUOTA_EXHAUSTED:
            pool = ledger.get_pool(quote_pool)
            until = pool.resets_at if (pool is not None and pool.resets_at and pool.resets_at > ts) else ts + timedelta(hours=24)
            ledger.mark_pool_exhausted(quote_pool, until)
            return True
        if failure == FailureClass.AUTH:
            ledger.trip_circuit_breaker(quote_provider, reason="AUTH", now=ts)
            return True
        if failure in (FailureClass.PREEMPTED, FailureClass.DEADLINE):
            excluded_skus.add((quote_provider, quote_sku))
            return True
        return False

    def next_oom_state(self, oom_retried: bool, min_vram_floor: int, quote_vram: int) -> tuple[bool, bool, int]:
        if oom_retried:
            return False, oom_retried, min_vram_floor
        return True, True, max(min_vram_floor, quote_vram + 1)

    def transient_backoff_delay(
        self, transient_backoff_sec: float, failure: FailureClass, attempt_num: int, max_attempts: int,
        uniform_fn: Callable[[float, float], float] = random.uniform,
    ) -> float | None:
        if failure == FailureClass.INFRA_TRANSIENT and attempt_num < max_attempts and transient_backoff_sec > 0:
            return transient_backoff_sec * uniform_fn(0.8, 1.2)
        return None
