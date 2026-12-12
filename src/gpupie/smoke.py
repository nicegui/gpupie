from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from gpupie.classifier import classify_failure
from gpupie.models import FailureClass, JobSpec, Provider, get_provider_type, utc_now
from gpupie.runtime import Runtime


class SmokeResult(BaseModel):
    provider: str
    ok: bool
    mode: Literal["probe", "live"]
    latency_ms: float
    detail: str
    failure: FailureClass | None = None
    checked_at: datetime = Field(default_factory=utc_now)
    extra: dict[str, Any] = Field(default_factory=dict)


def _classify_exception(exc: Exception) -> FailureClass:
    direct = getattr(exc, "failure_class", None)
    if isinstance(direct, FailureClass):
        return direct
    signal = getattr(exc, "provider_signal", None) or str(exc)
    return classify_failure(None, str(exc), provider_signal=str(signal)) or FailureClass.INFRA_TRANSIENT


def _trip_circuit_breaker(runtime: Runtime, provider_name: str, reason: str) -> None:
    ledger = runtime.ledger
    if hasattr(ledger, "trip_circuit_breaker"):
        ledger.trip_circuit_breaker(provider_name, reason)
    elif hasattr(ledger, "set_circuit_breaker"):
        ledger.set_circuit_breaker(provider_name, reason)


def _provider_skus(provider: Provider) -> list[str]:
    try:
        caps = provider.capabilities()
        skus = [sku.sku for sku in caps.skus]
        return skus or ["default"]
    except Exception:
        return ["default"]


def _record_provider_cooldown(
    runtime: Runtime,
    provider: Provider,
    reason: str,
    skus: list[str] | None = None,
) -> list[str]:
    targets = skus if skus else _provider_skus(provider)
    for sku in targets:
        runtime.ledger.record_cooldown(provider.name, sku, reason=reason)
    return targets


def _probe_provider(runtime: Runtime, provider: Provider) -> SmokeResult:
    started = time.perf_counter()
    try:
        if get_provider_type(provider) == "local":
            proc = subprocess.run(
                [sys.executable, "-c", "print('ok')"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            if proc.returncode != 0 or "ok" not in proc.stdout:
                detail = (proc.stderr or proc.stdout or f"exit_code={proc.returncode}").strip()
                failure = FailureClass.INFRA_TRANSIENT
                _record_provider_cooldown(runtime, provider, reason=f"smoke_probe:{detail}")
                return SmokeResult(
                    provider=provider.name,
                    ok=False,
                    mode="probe",
                    latency_ms=elapsed_ms,
                    detail=detail,
                    failure=failure,
                    checked_at=utc_now(),
                    extra={"returncode": proc.returncode},
                )
            caps = provider.capabilities()
            events = provider.reconcile_usage()
            return SmokeResult(
                provider=provider.name,
                ok=True,
                mode="probe",
                latency_ms=elapsed_ms,
                detail="local python probe ok",
                failure=None,
                checked_at=utc_now(),
                extra={"skus": [s.sku for s in caps.skus], "usage_events": len(events)},
            )

        caps = provider.capabilities()
        events = provider.reconcile_usage()
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return SmokeResult(
            provider=provider.name,
            ok=True,
            mode="probe",
            latency_ms=elapsed_ms,
            detail=f"probe ok ({len(caps.skus)} skus, {len(events)} usage events)",
            failure=None,
            checked_at=utc_now(),
            extra={"skus": [s.sku for s in caps.skus], "usage_events": len(events)},
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        failure = _classify_exception(exc)
        detail = str(exc) or failure.value
        extra: dict[str, Any] = {}
        if failure == FailureClass.AUTH:
            _trip_circuit_breaker(runtime, provider.name, f"smoke_probe:{detail}")
            extra["circuit_broken"] = True
        elif failure in (FailureClass.CAPACITY, FailureClass.INFRA_TRANSIENT):
            cooled = _record_provider_cooldown(runtime, provider, reason=f"smoke_probe:{failure.value}:{detail}")
            extra["cooldown_skus"] = cooled
        return SmokeResult(
            provider=provider.name,
            ok=False,
            mode="probe",
            latency_ms=elapsed_ms,
            detail=detail,
            failure=failure,
            checked_at=utc_now(),
            extra=extra,
        )


def _live_smoke_provider(runtime: Runtime, provider: Provider) -> SmokeResult:
    started = time.perf_counter()
    try:
        caps = provider.capabilities()
        family = get_provider_type(provider)
        has_gpu = family != "local" and any(s.gpu != "none" or s.vram_gb > 0 for s in caps.skus)
        entry = (
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
            if has_gpu
            else ["echo", "gpupie-smoke-ok"]
        )
        spec = JobSpec(
            kind="smoke",
            entry=entry,
            est_minutes=1,
            max_minutes=3,
            allow=[provider.name],
            deny=[p.name for p in runtime.providers if p.name not in (provider.name, family)],
            max_cash_usd=0.0,
        )
        run_result = runtime.runner.run(spec)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if run_result.status == "ok":
            return SmokeResult(
                provider=provider.name,
                ok=True,
                mode="live",
                latency_ms=elapsed_ms,
                detail=run_result.log_tail.strip() or "live smoke ok",
                failure=None,
                checked_at=utc_now(),
                extra={"job_id": run_result.job_id, "attempts": len(run_result.attempts)},
            )

        failure = run_result.failure or FailureClass.INFRA_TRANSIENT
        detail = run_result.log_tail.strip() or f"live smoke failed: {failure.value}"
        extra: dict[str, Any] = {"job_id": run_result.job_id, "attempts": len(run_result.attempts)}
        if failure == FailureClass.AUTH:
            _trip_circuit_breaker(runtime, provider.name, f"smoke_live:{detail}")
            extra["circuit_broken"] = True
        elif failure in (FailureClass.CAPACITY, FailureClass.INFRA_TRANSIENT):
            attempt_skus = sorted({a.sku for a in run_result.attempts if a.provider == provider.name})
            cooled = _record_provider_cooldown(
                runtime,
                provider,
                reason=f"smoke_live:{failure.value}:{detail}",
                skus=attempt_skus or None,
            )
            extra["cooldown_skus"] = cooled
        return SmokeResult(
            provider=provider.name,
            ok=False,
            mode="live",
            latency_ms=elapsed_ms,
            detail=detail,
            failure=failure,
            checked_at=utc_now(),
            extra=extra,
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        failure = _classify_exception(exc)
        detail = str(exc) or failure.value
        extra = {}
        if failure == FailureClass.AUTH:
            _trip_circuit_breaker(runtime, provider.name, f"smoke_live:{detail}")
            extra["circuit_broken"] = True
        elif failure in (FailureClass.CAPACITY, FailureClass.INFRA_TRANSIENT):
            cooled = _record_provider_cooldown(runtime, provider, reason=f"smoke_live:{failure.value}:{detail}")
            extra["cooldown_skus"] = cooled
        return SmokeResult(
            provider=provider.name,
            ok=False,
            mode="live",
            latency_ms=elapsed_ms,
            detail=detail,
            failure=failure,
            checked_at=utc_now(),
            extra=extra,
        )


def run_provider_smoke(
    runtime: Runtime,
    provider_names: list[str] | None = None,
    *,
    live: bool = False,
) -> list[SmokeResult]:
    by_name = {provider.name: provider for provider in runtime.providers}
    mode: Literal["probe", "live"] = "live" if live else "probe"
    names = list(by_name) if provider_names is None else list(dict.fromkeys(
        name for token in provider_names for name in runtime.router.resolve_provider_names(token) or [token]
    ))

    results: list[SmokeResult] = []
    for name in names:
        provider = by_name.get(name)
        if provider is None:
            results.append(
                SmokeResult(
                    provider=name,
                    ok=False,
                    mode=mode,
                    latency_ms=0.0,
                    detail=f"provider not registered: {name}",
                    failure=FailureClass.USER_ERROR,
                    checked_at=utc_now(),
                )
            )
            continue
        if live:
            results.append(_live_smoke_provider(runtime, provider))
        else:
            results.append(_probe_provider(runtime, provider))
    return results
