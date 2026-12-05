from __future__ import annotations

from datetime import datetime
from typing import Any

from gpupie.ledger import PROVIDER_COOLDOWN_SKU, Ledger
from gpupie.models import (
    FailureClass,
    JobSpec,
    Pool,
    Provider,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    RoutingPlan,
    SkuSpec,
    utc_now,
)
from gpupie.telemetry_advisor import (
    TelemetryAdvice,
    advise_from_history,
    compute_workload_signature,
)

_URGENCY_ALPHA = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_GPU_COMPATIBILITY: dict[str, frozenset[str]] = {
    "a10": frozenset({"a10", "a10g"}),
    "a10g": frozenset({"a10g", "a10"}),
    "a100-40": frozenset({"a100-40", "a100-80"}),
}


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
        est_demand = pool.est_demand_per_day * horizon_days
    else:
        horizon_days = float(max(1, pool.rollover_days or 30))
        est_demand = pool.est_demand_per_day * horizon_days

    ratio = min(1.0, est_demand / max(remaining, 1e-9))
    lam = pool.cash_equiv_rate * (ratio ** pool.shadow_k)
    return lam, f"shadow_lambda={lam:.4f} (demand_ratio={ratio:.3f}, remaining={remaining:.2f} {pool.unit})"


class Router:
    def __init__(self, providers: list[Provider], ledger: Ledger) -> None:
        self.providers = providers
        self.ledger = ledger
        self._by_name = {provider.name: provider for provider in providers}

    def get_provider(self, name: str) -> Provider | None:
        return self._by_name.get(name)

    def slot_limits(self) -> dict[str, int]:
        limits = {provider.name: provider.capabilities().max_slots for provider in self.providers}
        for provider_name, override in self.ledger.slot_overrides.items():
            if provider_name in limits:
                limits[provider_name] = override
        return limits

    def explain(self, spec: JobSpec, now: datetime | None = None) -> RoutingPlan:
        return self.plan(spec, now=now)

    def plan(self, spec: JobSpec, now: datetime | None = None) -> RoutingPlan:
        ts = now or utc_now()
        state = self.ledger.get_quota_state(slot_limits=self.slot_limits(), now=ts)
        return self.explain_with_state(spec, state, now=ts)

    def explain_with_state(
        self,
        spec: JobSpec,
        state: QuotaState,
        now: datetime | None = None,
    ) -> RoutingPlan:
        ts = now or utc_now()
        effective_spec, telemetry_advice = self._apply_telemetry_feedback(spec)
        candidates: list[tuple[Quote, Pool | None]] = []
        rejects: list[Reject] = []

        for provider in self.providers:
            if effective_spec.allow is not None and provider.name not in effective_spec.allow:
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.DISALLOWED,
                        detail=f"provider not in allow list {effective_spec.allow}",
                    )
                )
                continue

            if provider.name in effective_spec.deny:
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.DISALLOWED,
                        detail="provider in deny list",
                    )
                )
                continue

            if provider.name in state.circuit_broken:
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.COOLDOWN,
                        detail="provider circuit-broken after auth failure",
                    )
                )
                continue

            provider_cd = state.cooldowns.get((provider.name, PROVIDER_COOLDOWN_SKU))
            if provider_cd is not None and provider_cd.until > ts:
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.COOLDOWN,
                        detail=f"provider cooldown until {provider_cd.until.isoformat()} ({provider_cd.reason})",
                    )
                )
                continue

            caps = provider.capabilities()

            if effective_spec.trust_class == "private" and caps.trust_class != "private":
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.TRUST,
                        detail=f"provider trust_class={caps.trust_class} blocked for private job",
                    )
                )
                continue

            slot = state.slots.get(provider.name)
            active_slots = slot.active if slot is not None else 0
            slot_limit = slot.limit if slot is not None else caps.max_slots
            if slot_limit <= 0 or active_slots >= slot_limit:
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.NO_SLOT,
                        detail=f"slots full ({active_slots}/{slot_limit})",
                    )
                )
                continue

            if not caps.skus:
                outcome = provider.quote(effective_spec, state)
                if isinstance(outcome, Reject):
                    rejects.append(outcome)
                else:
                    pool = state.pools.get(outcome.pool)
                    candidates.append((outcome, pool))
                continue

            for sku_spec in caps.skus:
                outcome = self._evaluate_sku(provider.name, sku_spec, effective_spec, state, ts)
                if isinstance(outcome, Reject):
                    rejects.append(outcome)
                else:
                    candidates.append((outcome, state.pools.get(sku_spec.pool)))

        filtered_quotes = self._apply_reservation_guard(effective_spec, candidates, rejects)
        filtered_quotes.sort(key=lambda q: (q.score, q.shadow_cost_usd, q.est_start_sec + q.est_run_sec, q.provider, q.sku))

        plan_extra: dict[str, Any] = {}
        if telemetry_advice is not None:
            plan_extra["telemetry_advice"] = telemetry_advice.to_dict()
            if filtered_quotes:
                self._annotate_selected_quote(filtered_quotes[0], telemetry_advice)

        return RoutingPlan(
            job_id=spec.job_id,
            quotes=filtered_quotes,
            rejects=rejects,
            selected=filtered_quotes[0] if filtered_quotes else None,
            extra=plan_extra,
        )

    def _apply_telemetry_feedback(
        self,
        spec: JobSpec,
    ) -> tuple[JobSpec, TelemetryAdvice | None]:
        if spec.extra.get("disable_telemetry_feedback") is True:
            return spec, None

        sig = compute_workload_signature(spec)
        history = self.ledger.query_workload_telemetry_history(sig)
        advice = advise_from_history(spec, history)
        if advice.sample_count < 2:
            return spec, None

        explicit_gpu_requested = (
            spec.resources.min_vram_gb > 0
            or spec.resources.gpu not in (None, "", "none")
        )
        allow_gpu_downgrade = (
            spec.extra.get("auto_downgrade_idle_gpu") is True
            or spec.extra.get("allow_gpu_downgrade") is True
        )

        oom_floor = self._resolve_oom_vram_floor(spec)
        res_updates: dict[str, Any] = {}
        spec_updates: dict[str, Any] = {}

        if advice.recommended_gpu == "none" and advice.recommended_min_vram_gb == 0:
            if oom_floor == 0 and (not explicit_gpu_requested or allow_gpu_downgrade):
                res_updates["gpu"] = "none"
                res_updates["min_vram_gb"] = 0
                if spec.resources.gpus > 1:
                    res_updates["gpus"] = 1
                    advice.applied_overrides["gpus"] = 1
            else:
                advice.recommended_gpu = None
                advice.recommended_min_vram_gb = None
                advice.applied_overrides.pop("gpu", None)
                advice.applied_overrides.pop("min_vram_gb", None)
        elif advice.recommended_min_vram_gb is not None:
            if not explicit_gpu_requested or advice.recommended_min_vram_gb > 0 or allow_gpu_downgrade:
                calibrated_vram = max(advice.recommended_min_vram_gb, oom_floor)
                if oom_floor > 0 and calibrated_vram >= spec.resources.min_vram_gb:
                    advice.recommended_min_vram_gb = None
                    advice.applied_overrides.pop("min_vram_gb", None)
                else:
                    res_updates["min_vram_gb"] = calibrated_vram
                    advice.recommended_min_vram_gb = calibrated_vram
                    advice.applied_overrides["min_vram_gb"] = calibrated_vram

        if advice.calibrated_est_minutes is not None:
            clamped_est = min(advice.calibrated_est_minutes, spec.max_minutes)
            spec_updates["est_minutes"] = clamped_est
            advice.applied_overrides["est_minutes"] = clamped_est

        if res_updates:
            spec_updates["resources"] = spec.resources.model_copy(update=res_updates)

        effective_spec = spec.model_copy(update=spec_updates) if spec_updates else spec
        return effective_spec, advice

    def _resolve_oom_vram_floor(self, spec: JobSpec) -> int:
        floor = 0
        for key in ("min_vram_floor", "_oom_min_vram_floor"):
            raw = spec.extra.get(key)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
                floor = max(floor, int(raw))
        if spec.extra.get("oom_retried") is True or spec.extra.get("_oom_retried") is True:
            floor = max(floor, spec.resources.min_vram_gb)
        if spec.resources.min_vram_gb > floor and hasattr(self.ledger, "list_attempts"):
            attempts = self.ledger.list_attempts(job_id=spec.job_id)
            if any(attempt.failure == FailureClass.OOM for attempt in attempts):
                floor = max(floor, spec.resources.min_vram_gb)
        return floor

    def _annotate_selected_quote(
        self,
        quote: Quote,
        advice: TelemetryAdvice,
    ) -> None:
        if advice.applied_overrides:
            parts = ", ".join(f"{k}={v}" for k, v in advice.applied_overrides.items())
            quote.reasons.append(
                f"telemetry_calibrated({parts}, sig={advice.workload_sig}, n={advice.sample_count})"
            )
        for warning in advice.warnings:
            quote.reasons.append(f"telemetry_warning: {warning}")

    def _evaluate_sku(
        self,
        provider_name: str,
        sku: SkuSpec,
        spec: JobSpec,
        state: QuotaState,
        now: datetime,
    ) -> Quote | Reject:
        if not gpu_matches(spec.resources.gpu, sku.gpu):
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested gpu={spec.resources.gpu}, sku has {sku.gpu}",
            )

        if sku.gpus < spec.resources.gpus:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested {spec.resources.gpus} GPUs, sku has {sku.gpus}",
            )

        if sku.vram_gb < spec.resources.min_vram_gb:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.VRAM,
                detail=f"sku vram {sku.vram_gb}GB < min_vram_gb {spec.resources.min_vram_gb}GB",
            )

        if sku.cpu_cores > 0 and spec.resources.cpu > sku.cpu_cores:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_CPU,
                detail=f"sku cpu_cores {sku.cpu_cores} < requested cpu {spec.resources.cpu}",
            )

        if sku.mem_gb > 0 and spec.resources.mem_gb > sku.mem_gb:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_MEM,
                detail=f"sku mem_gb {sku.mem_gb}GB < requested mem_gb {spec.resources.mem_gb}GB",
            )

        if not spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes * 0.8:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} > 80% of cap {sku.max_runtime_minutes}",
            )

        cooldown = state.cooldowns.get((provider_name, sku.sku))
        if cooldown is not None and cooldown.until > now:
            return Reject(
                provider=provider_name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.COOLDOWN,
                detail=f"cooldown until {cooldown.until.isoformat()} ({cooldown.reason})",
            )

        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        est_run_sec = max(1, int((est_minutes * 60) / max(sku.speed_factor, 0.05)))
        est_start_sec = max(0, sku.setup_sec)
        billable_hours = (est_run_sec + est_start_sec) / 3600.0
        est_cost_units = billable_hours * sku.units_per_hour

        pool = state.pools.get(sku.pool)
        reasons: list[str] = []
        est_cash_usd = 0.0

        if pool is not None:
            if pool.exhausted_until is not None and pool.exhausted_until > now:
                return Reject(
                    provider=provider_name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool exhausted until {pool.exhausted_until.isoformat()}",
                )

            if pool.unit != "none":
                required_with_margin = est_cost_units * 1.2
                if required_with_margin > 0 and pool.remaining <= required_with_margin:
                    return Reject(
                        provider=provider_name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.POOL_EMPTY,
                        detail=f"remaining {pool.remaining:.3f} {pool.unit} <= required {required_with_margin:.3f}",
                    )

            if pool.is_cash:
                est_cash_usd = est_cost_units * pool.cash_equiv_rate
                if est_cash_usd > spec.max_cash_usd:
                    return Reject(
                        provider=provider_name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.CASH_CAP,
                        detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                    )

            shadow_rate, rate_reason = compute_shadow_rate(pool, now)
            shadow_cost_usd = est_cost_units * shadow_rate
            reasons.append(rate_reason)
        else:
            if sku.units_per_hour > 0:
                return Reject(
                    provider=provider_name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool {sku.pool} not configured",
                )
            shadow_cost_usd = 0.0
            reasons.append("untracked pool (shadow_cost=0)")

        alpha = _URGENCY_ALPHA[spec.urgency]
        score = shadow_cost_usd + alpha * (est_start_sec + est_run_sec)
        reasons.append(f"est_total_sec={est_start_sec + est_run_sec}")

        return Quote(
            provider=provider_name,
            sku=sku.sku,
            pool=sku.pool,
            est_cost_units=est_cost_units,
            shadow_cost_usd=shadow_cost_usd,
            est_cash_usd=est_cash_usd,
            est_start_sec=est_start_sec,
            est_run_sec=est_run_sec,
            score=score,
            vram_gb=sku.vram_gb,
            reasons=reasons,
        )

    def _apply_reservation_guard(
        self,
        spec: JobSpec,
        candidates: list[tuple[Quote, Pool | None]],
        rejects: list[Reject],
    ) -> list[Quote]:
        has_unreserved_option = any(
            pool is None
            or pool.min_reserved_vram_gb <= 0
            or spec.resources.min_vram_gb >= pool.min_reserved_vram_gb
            for _, pool in candidates
        )
        if not has_unreserved_option:
            return [quote for quote, _ in candidates]

        kept: list[Quote] = []
        for quote, pool in candidates:
            if (
                pool is not None
                and pool.min_reserved_vram_gb > 0
                and spec.resources.min_vram_gb < pool.min_reserved_vram_gb
            ):
                rejects.append(
                    Reject(
                        provider=quote.provider,
                        sku=quote.sku,
                        pool=quote.pool,
                        reason=RejectReason.DISALLOWED,
                        detail=(
                            f"pool {pool.name} reserved for >= {pool.min_reserved_vram_gb}GB VRAM "
                            "while unreserved pool is available"
                        ),
                    )
                )
            else:
                kept.append(quote)
        return kept
