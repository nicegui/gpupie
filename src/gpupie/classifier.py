from __future__ import annotations

import re

from gpupie.models import FailureClass

_OOM_PATTERNS = (
    re.compile(r"cuda\s+out\s+of\s+memory", re.IGNORECASE),
    re.compile(r"torch\.cuda\.outofmemoryerror", re.IGNORECASE),
    re.compile(r"outofmemoryerror", re.IGNORECASE),
    re.compile(r"cublas_status_alloc_failed", re.IGNORECASE),
    re.compile(r"cudaerror_out_of_memory", re.IGNORECASE),
    re.compile(r"hip\s+out\s+of\s+memory", re.IGNORECASE),
    re.compile(r"mps\s+backend\s+out\s+of\s+memory", re.IGNORECASE),
    re.compile(r"resourceexhaustederror.*oom", re.IGNORECASE),
)

_AUTH_SIGNALS = ("auth", "401", "403", "unauthorized", "forbidden", "token_expired", "invalid_grant")
_QUOTA_SIGNALS = ("quota", "quota_exhausted", "billing", "insufficient_credits", "limit_exceeded")
_CAPACITY_SIGNALS = ("capacity", "no_gpu", "unavailable", "stockout", "queue_timeout", "resource_exhausted")
_PREEMPT_SIGNALS = ("preempt", "evict", "spot_interrupt", "reclaimed", "runtime_recycled")
_DEADLINE_SIGNALS = ("deadline", "timeout", "timed_out", "max_runtime")
_TRANSIENT_SIGNALS = ("transient", "500", "502", "503", "504", "rpc_timeout", "connection_reset", "network")


def _matches_any(signal: str, needles: tuple[str, ...]) -> bool:
    return any(needle in signal for needle in needles)


def classify_failure(
    exit_code: int | None,
    log_tail: str,
    provider_signal: str | None = None,
) -> FailureClass | None:
    if exit_code == 0 and not provider_signal:
        return None

    signal = (provider_signal or "").strip().lower()

    if signal:
        if _matches_any(signal, _AUTH_SIGNALS):
            return FailureClass.AUTH
        if _matches_any(signal, _QUOTA_SIGNALS):
            return FailureClass.QUOTA_EXHAUSTED
        if _matches_any(signal, _CAPACITY_SIGNALS):
            return FailureClass.CAPACITY
        if _matches_any(signal, _TRANSIENT_SIGNALS):
            return FailureClass.INFRA_TRANSIENT
        if _matches_any(signal, _DEADLINE_SIGNALS):
            return FailureClass.DEADLINE
        if _matches_any(signal, _PREEMPT_SIGNALS):
            return FailureClass.PREEMPTED

    if exit_code == 75:
        return FailureClass.PREEMPTED

    for pattern in _OOM_PATTERNS:
        if pattern.search(log_tail or ""):
            return FailureClass.OOM

    if exit_code in (137, 143) and signal and _matches_any(signal, _PREEMPT_SIGNALS):
        return FailureClass.PREEMPTED

    if exit_code is None:
        return FailureClass.INFRA_TRANSIENT

    if exit_code == 0:
        return None

    return FailureClass.USER_ERROR
