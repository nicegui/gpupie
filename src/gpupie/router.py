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
    get_provider_type,
    utc_now,
)
from gpupie.providers._shared.quoting import _URGENCY_ALPHA, compute_shadow_rate, evaluate_sku, gpu_matches
from gpupie.telemetry_advisor import (
    TelemetryAdvice,
    advise_from_history,
    compute_workload_signature,
)


def _build_recommended_action(
    spec: JobSpec, rejects: list[Reject], providers: dict[str, Provider] | None = None,
) -> dict[str, Any] | None:
    if not rejects:
        return None

    top_reasons = list(dict.fromkeys(reject.reason.value for reject in rejects))
    cpu_detail = (
        f"Lower the requested {spec.resources.cpu} CPU cores to fit a provider SKU "
        "(e.g. --cpu 4 for 4-core SKUs such as kaggle/gcp_vm)."
    )
    if RejectReason.DISALLOWED in top_reasons:
        cpu_detail += " Widen --allow to include providers with more CPU capacity."

    actions = {
        RejectReason.INSUFFICIENT_CPU: ("cpu", cpu_detail, "--cpu"),
        RejectReason.INSUFFICIENT_MEM: (
            "memory", "Lower --mem-gb to fit the available SKU memory.", "--mem-gb",
        ),
        RejectReason.VRAM: (
            "gpu", "Lower --min-vram-gb or adjust --gpu to match an available SKU.",
            "--min-vram-gb / --gpu",
        ),
        RejectReason.UNSUPPORTED: (
            "gpu", "Lower --min-vram-gb or adjust --gpu to match an available SKU.",
            "--min-vram-gb / --gpu",
        ),
        RejectReason.POOL_EMPTY: (
            "quota", "Check pool availability with gpm quota.", "gpm quota",
        ),
        RejectReason.CASH_CAP: (
            "cash", "Check gpm quota or raise --max-cash-usd to cover the estimated cost.",
            "--max-cash-usd",
        ),
        RejectReason.COOLDOWN: (
            "availability", "Wait for capacity or cooldown recovery; run gpm quota or gpm reap.",
            "gpm quota / gpm reap",
        ),
        RejectReason.NO_SLOT: (
            "availability", "Wait for capacity or cooldown recovery; run gpm quota or gpm reap.",
            "gpm quota / gpm reap",
        ),
        RejectReason.RUNTIME_LIMIT: (
            "runtime", "Lower --max-minutes to fit the provider runtime limit.", "--max-minutes",
        ),
    }
    if spec.allow is not None:
        blocked = list(dict.fromkeys(
            reject.provider for reject in rejects
            if reject.reason == RejectReason.DISALLOWED and reject.provider not in spec.allow
            and (not providers or get_provider_type(providers.get(reject.provider)) not in spec.allow)
        ))
        if blocked:
            actions[RejectReason.DISALLOWED] = (
                "allow", f"Widen --allow to include blocked providers: {', '.join(blocked)}.", "--allow",
            )
    if spec.trust_class == "private":
        actions[RejectReason.TRUST] = (
            "trust", "Use --trust-class any if this job can run on untrusted providers.",
            "--trust-class any",
        )

    suggestions: list[dict[str, str]] = []
    seen_kinds: set[str] = set()
    for reason in top_reasons:
        action = actions.get(reason)
        if action is None:
            continue
        kind, detail, flag_hint = action
        if kind not in seen_kinds:
            suggestions.append({"kind": kind, "detail": detail, "flag_hint": flag_hint})
            seen_kinds.add(kind)

    primary_fix = f"Try {suggestions[0]['flag_hint']}" if suggestions else "Review the rejection details"
    return {
        "summary": f"No provider selected ({', '.join(top_reasons)}). {primary_fix}.",
        "top_reasons": top_reasons,
        "suggestions": suggestions,
    }


class Router:
    def __init__(self, providers: list[Provider], ledger: Ledger) -> None:
        self.providers = providers
        self.ledger = ledger
        self._by_name = {provider.name: provider for provider in providers}

    def get_provider(self, name: str) -> Provider | None:
        return self._by_name.get(name)

    def resolve_provider_names(self, name: str | None) -> list[str] | None:
        if not name or not name.strip():
            return None
        name = name.strip()
        return [p.name for p in self.providers if name in (p.name, get_provider_type(p))] or [name]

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
            identities = {provider.name, get_provider_type(provider)}
            if effective_spec.allow is not None and identities.isdisjoint(effective_spec.allow):
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.DISALLOWED,
                        detail=f"provider not in allow list {effective_spec.allow}",
                    )
                )
                continue

            if not identities.isdisjoint(effective_spec.deny):
                rejects.append(
                    Reject(
                        provider=provider.name,
                        reason=RejectReason.DISALLOWED,
                        detail="provider in deny list",
                    )
                )
                continue

            validate = getattr(provider, "validate_spec", None)
            invalid = validate(effective_spec) if validate is not None else None
            if invalid is not None:
                rejects.append(invalid)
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
        if not filtered_quotes and rejects:
            plan_extra["recommended_action"] = _build_recommended_action(effective_spec, rejects, self._by_name)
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
        return evaluate_sku(provider_name, sku, spec, state, now, provider=self._by_name.get(provider_name))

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
