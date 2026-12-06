from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

from gpupie.ledger import PROVIDER_COOLDOWN_SKU
from gpupie.models import JobSpec, Pool, Provider, QuotaState, Quote, Reject, RejectReason, SkuSpec, utc_now

_URGENCY_ALPHA = {"batch": 0.0001, "interactive": 0.001}
_GPU_COMPATIBILITY: dict[str, frozenset[str]] = {
    "a10": frozenset({"a10", "a10g"}),
    "a10g": frozenset({"a10g", "a10"}),
    "a100-40": frozenset({"a100-40", "a100-80"}),
}
_REJECT_PRIORITY = {reason: index for index, reason in enumerate((
    RejectReason.DISALLOWED, RejectReason.POOL_EMPTY, RejectReason.RUNTIME_LIMIT,
    RejectReason.CASH_CAP, RejectReason.COOLDOWN, RejectReason.INSUFFICIENT_MEM,
    RejectReason.INSUFFICIENT_CPU, RejectReason.VRAM, RejectReason.UNSUPPORTED,
))}


def gpu_matches(requested_gpu: str | None, sku_gpu: str | None) -> bool:
    if requested_gpu is None:
        return True
    if requested_gpu == "none":
        return sku_gpu == "none"
    if sku_gpu == requested_gpu:
        return True
    return sku_gpu in _GPU_COMPATIBILITY.get(requested_gpu, frozenset())


def compute_shadow_rate(pool: Pool, now: datetime) -> tuple[float, str]:
    if pool.unit == "none":
        return 0.0, "free local pool (lambda=0)"
    if pool.is_cash:
        return pool.cash_equiv_rate, f"cash pool (lambda={pool.cash_equiv_rate:.4f})"
    remaining = pool.remaining
    if remaining <= 0:
        return pool.cash_equiv_rate, "pool depleted"
    if pool.resets_at is not None:
        days_left = max(0.0, (pool.resets_at - now).total_seconds() / 86400.0)
        horizon_days = days_left + max(0, pool.rollover_days)
    else:
        horizon_days = float(max(1, pool.rollover_days or 30))
    est_demand = pool.est_demand_per_day * horizon_days
    ratio = min(1.0, est_demand / max(remaining, 1e-9))
    lam = pool.cash_equiv_rate * (ratio ** pool.shadow_k)
    return lam, f"shadow_lambda={lam:.4f} (demand_ratio={ratio:.3f}, remaining={remaining:.2f} {pool.unit})"


def evaluate_sku(
    provider_name: str, sku: SkuSpec, spec: JobSpec, state: QuotaState,
    now: datetime | None = None, *, provider: Provider | None = None,
    matches_gpu: Callable[[str | None, str | None], bool] | None = None,
    sku_hourly_rate: Callable[[SkuSpec, JobSpec], float] | None = None,
    extra_builder: Callable[[SkuSpec, JobSpec], dict[str, Any]] | None = None,
    reason_builder: Callable[[SkuSpec, JobSpec], list[str]] | None = None,
    untracked_reason: str = "untracked pool (shadow_cost=0)",
    include_est_total_reason: bool = True,
) -> Quote | Reject:
    ts = now or utc_now()
    matches = matches_gpu or getattr(provider, "matches_gpu", gpu_matches)
    hourly = sku_hourly_rate or getattr(provider, "sku_hourly_rate", None)
    extra = extra_builder or getattr(provider, "quote_extra", None)
    additional_reasons = reason_builder or getattr(provider, "quote_reasons", None)
    untracked_reason = getattr(provider, "untracked_reason", untracked_reason)
    include_est_total_reason = getattr(provider, "include_est_total_reason", include_est_total_reason)

    def reject(reason: RejectReason, detail: str) -> Reject:
        return Reject(provider=provider_name, sku=sku.sku, pool=sku.pool, reason=reason, detail=detail)

    if not matches(spec.resources.gpu, sku.gpu):
        return reject(RejectReason.UNSUPPORTED, f"requested gpu={spec.resources.gpu}, sku has {sku.gpu}")
    if sku.gpus < spec.resources.gpus:
        return reject(RejectReason.UNSUPPORTED, f"requested {spec.resources.gpus} GPUs, sku has {sku.gpus}")
    if sku.vram_gb < spec.resources.min_vram_gb:
        return reject(RejectReason.VRAM, f"sku vram {sku.vram_gb}GB < min_vram_gb {spec.resources.min_vram_gb}GB")
    if sku.cpu_cores > 0 and spec.resources.cpu > sku.cpu_cores:
        return reject(RejectReason.INSUFFICIENT_CPU, f"sku cpu_cores {sku.cpu_cores} < requested cpu {spec.resources.cpu}")
    if sku.mem_gb > 0 and spec.resources.mem_gb > sku.mem_gb:
        return reject(RejectReason.INSUFFICIENT_MEM, f"sku mem_gb {sku.mem_gb}GB < requested mem_gb {spec.resources.mem_gb}GB")
    if spec.max_minutes > sku.max_runtime_minutes:
        return reject(RejectReason.RUNTIME_LIMIT, f"max_minutes {spec.max_minutes} > cap {sku.max_runtime_minutes}")
    if not spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes * 0.8:
        return reject(RejectReason.RUNTIME_LIMIT, f"max_minutes {spec.max_minutes} > 80% of cap {sku.max_runtime_minutes}")
    for cooldown_sku in (PROVIDER_COOLDOWN_SKU, sku.sku):
        cooldown = state.cooldowns.get((provider_name, cooldown_sku))
        if cooldown is not None and cooldown.until > ts:
            return reject(RejectReason.COOLDOWN, f"cooldown until {cooldown.until.isoformat()} ({cooldown.reason})")

    est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
    est_run_sec = max(1, int(est_minutes * 60 / max(sku.speed_factor, 0.05)))
    est_start_sec = max(0, sku.setup_sec)
    hourly_rate = hourly(sku, spec) if hourly is not None else sku.units_per_hour
    est_cost_units = round((est_run_sec + est_start_sec) / 3600.0 * hourly_rate, 6)
    pool = state.pools.get(sku.pool)
    reasons: list[str] = []
    est_cash_usd = 0.0
    if pool is None:
        if hourly_rate > 0 or sku.units_per_hour > 0:
            return reject(RejectReason.POOL_EMPTY, f"pool {sku.pool} not configured")
        shadow_cost_usd = 0.0
        reasons.append(untracked_reason)
    else:
        if pool.exhausted_until is not None and pool.exhausted_until > ts:
            return reject(RejectReason.POOL_EMPTY, f"pool exhausted until {pool.exhausted_until.isoformat()}")
        if pool.unit != "none" and pool.remaining <= 0:
            return reject(RejectReason.POOL_EMPTY, f"remaining {pool.remaining:.3f} {pool.unit} <= required {est_cost_units * 1.2:.3f}")
        required_with_margin = est_cost_units * 1.2
        if pool.unit != "none" and required_with_margin > 0 and pool.remaining <= required_with_margin:
            return reject(RejectReason.POOL_EMPTY, f"remaining {pool.remaining:.3f} {pool.unit} <= required {required_with_margin:.3f}")
        if pool.is_cash:
            cash_rate = pool.cash_equiv_rate if pool.cash_equiv_rate > 0 else (1.0 if pool.unit == "usd" else 0.0)
            est_cash_usd = round(est_cost_units * cash_rate, 6)
            if est_cash_usd > spec.max_cash_usd:
                return reject(RejectReason.CASH_CAP, f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}")
        shadow_rate, rate_reason = compute_shadow_rate(pool, ts)
        if pool.is_cash and shadow_rate == 0.0 and pool.unit == "usd":
            shadow_rate = 1.0
        shadow_cost_usd = round(est_cost_units * shadow_rate, 6)
        reasons.append(getattr(provider, "pool_reason", rate_reason))
    quote_extra = extra(sku, spec) if extra is not None else {}
    if hourly is not None:
        quote_extra = {**quote_extra, "hourly_rate_usd": hourly_rate}
        reasons.append(f"pessimistic_rate=${hourly_rate:.4f}/h")
    if additional_reasons is not None:
        reasons.extend(additional_reasons(sku, spec))
    if include_est_total_reason:
        reasons.append(f"est_total_sec={est_start_sec + est_run_sec}")
    return Quote(
        provider=provider_name, sku=sku.sku, pool=sku.pool, est_cost_units=est_cost_units,
        shadow_cost_usd=shadow_cost_usd, est_cash_usd=est_cash_usd,
        est_start_sec=est_start_sec, est_run_sec=est_run_sec,
        score=shadow_cost_usd + _URGENCY_ALPHA[spec.urgency] * (est_start_sec + est_run_sec),
        vram_gb=sku.vram_gb, reasons=reasons, extra=quote_extra,
    )


def evaluate_provider_quote(
    provider: Provider, spec: JobSpec, state: QuotaState, now: datetime | None = None,
    *, sort_key: Callable[[Quote], Any] | None = None,
) -> Quote | Reject:
    ts = now or utc_now()
    caps = provider.capabilities()
    validate = getattr(provider, "validate_spec", None)
    if validate is not None:
        invalid = validate(spec)
        if invalid is not None:
            return invalid
    if provider.name in state.circuit_broken:
        return Reject(provider=provider.name, pool=caps.skus[0].pool if caps.skus else None, reason=RejectReason.COOLDOWN, detail="provider circuit-broken after auth failure")
    cooldown = state.cooldowns.get((provider.name, PROVIDER_COOLDOWN_SKU))
    if cooldown is not None and cooldown.until > ts:
        return Reject(provider=provider.name, pool=caps.skus[0].pool if caps.skus else None, reason=RejectReason.COOLDOWN, detail=f"provider cooldown until {cooldown.until.isoformat()} ({cooldown.reason})")
    slot = state.slots.get(provider.name)
    active, limit = (slot.active, slot.limit) if slot is not None else (0, caps.max_slots)
    if limit <= 0 or active >= limit:
        return Reject(provider=provider.name, pool=caps.skus[0].pool if caps.skus else None, reason=RejectReason.NO_SLOT, detail=f"slots full ({active}/{limit})")
    outcomes = [evaluate_sku(provider.name, sku, spec, state, ts, provider=provider) for sku in caps.skus]
    quotes = [outcome for outcome in outcomes if isinstance(outcome, Quote)]
    if quotes:
        key = sort_key or getattr(provider, "quote_sort_key", None)
        quotes.sort(key=key or (lambda q: (q.score, q.shadow_cost_usd, q.est_start_sec + q.est_run_sec, q.vram_gb, q.sku)))
        return quotes[0]
    rejects = [outcome for outcome in outcomes if isinstance(outcome, Reject)]
    if rejects:
        return min(rejects, key=lambda r: _REJECT_PRIORITY.get(r.reason, 99))
    return Reject(provider=provider.name, reason=RejectReason.UNSUPPORTED)
