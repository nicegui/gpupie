from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from gpupie.models import (
    BillingSource,
    Pool,
    PoolSpend,
    ProviderSpend,
    SkuSpend,
    SpendSummary,
    UsageEvent,
    utc_now,
)
from gpupie.storage.db import Database, dt_to_iso, iso_to_dt
from gpupie.storage.quota_store import row_to_pool

_RELATIVE_WINDOW_RE = re.compile(r"^(\d+)\s*([mhdw])$", re.IGNORECASE)


def parse_time_window(
    value: str | datetime | None,
    *,
    now: datetime | None = None,
) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    raw = str(value).strip()
    if not raw or raw.lower() == "all":
        return None
    ts = now or utc_now()
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    else:
        ts = ts.astimezone(timezone.utc)

    lowered = raw.lower()
    if lowered == "today":
        return ts.replace(hour=0, minute=0, second=0, microsecond=0)
    if lowered in ("month", "this_month", "this-month"):
        return ts.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    match = _RELATIVE_WINDOW_RE.match(lowered)
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        if unit == "m":
            return ts - timedelta(minutes=amount)
        if unit == "h":
            return ts - timedelta(hours=amount)
        if unit == "d":
            return ts - timedelta(days=amount)
        if unit == "w":
            return ts - timedelta(weeks=amount)

    parsed = iso_to_dt(raw)
    if parsed is None:
        raise ValueError(f"Invalid time window: {value!r}")
    return parsed


def is_snapshot_reconcile(event: UsageEvent) -> bool:
    if "reconcile_mode" in event.model_fields_set:
        return event.reconcile_mode == "snapshot"
    mode = event.extra.get("reconcile_mode")
    if mode in ("delta", "snapshot"):
        return mode == "snapshot"
    return event.extra.get("snapshot") is True or event.reconcile_mode == "snapshot" or (
        event.source == "reconciled" and event.job_id is None
    )


def is_actual_billing_event(event: UsageEvent) -> bool:
    if "actual_billing" in event.model_fields_set or event.actual_billing:
        return bool(event.actual_billing)
    if event.source != "reconciled" or event.unit != "usd":
        return False
    billing_source = event.extra.get("billing_source")
    return isinstance(billing_source, str) and billing_source.strip().lower() not in (
        "", "estimated_local", "none"
    )


def combine_billing_sources(sources: list[BillingSource]) -> BillingSource:
    has_actual = any(s in ("actual_api", "mixed") for s in sources)
    has_estimated = any(s in ("estimated_local", "mixed") for s in sources)
    if has_actual and has_estimated:
        return "mixed"
    if has_actual:
        return "actual_api"
    if has_estimated:
        return "estimated_local"
    return "none"


def to_est_usd(units_val: float, unit: str, cash_equiv_rate: float) -> float:
    if unit == "usd":
        return units_val
    if unit != "none" and cash_equiv_rate > 0:
        return units_val * cash_equiv_rate
    return 0.0


def row_to_usage_event(row: sqlite3.Row, fallback_ts: datetime) -> UsageEvent:
    extra = json.loads(row["extra_json"] or "{}")
    explicit = {}
    if extra.get("reconcile_mode") in ("delta", "snapshot"):
        explicit["reconcile_mode"] = extra["reconcile_mode"]
    if isinstance(extra.get("actual_billing"), bool):
        explicit["actual_billing"] = extra["actual_billing"]
    return UsageEvent(
        **explicit,
        event_id=row["event_id"],
        pool=row["pool"],
        provider=row["provider"],
        sku=row["sku"],
        job_id=row["job_id"],
        attempt=row["attempt"],
        units=float(row["units"]),
        unit=row["unit"],
        source=row["source"],
        recorded_at=iso_to_dt(row["recorded_at"]) or fallback_ts,
        extra=extra,
    )


def _accumulate_pool_buckets(
    all_pools: dict[str, Pool],
    events: list[UsageEvent],
    provider_filter: str | None,
    pool_filter: str | None,
    providers: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    provider_set = set(providers or ([provider_filter] if provider_filter else []))
    pool_buckets: dict[str, dict[str, Any]] = {}
    for pool_name, pool_obj in all_pools.items():
        if provider_set and pool_obj.provider not in provider_set:
            continue
        if pool_filter is not None and pool_name != pool_filter:
            continue
        pool_buckets[pool_name] = {
            "pool": pool_name,
            "provider": pool_obj.provider,
            "unit": pool_obj.unit,
            "cash_equiv_rate": pool_obj.cash_equiv_rate,
            "is_cash": pool_obj.is_cash,
            "metered_units": 0.0,
            "reconciled_units": None,
            "actual_usd": None,
            "actual_extra": {},
            "job_ids": set(),
            "events_count": 0,
            "skus": {},
        }

    for ev in events:
        if provider_set and ev.provider not in provider_set:
            continue
        bucket = pool_buckets.get(ev.pool)
        if bucket is None:
            known_pool = all_pools.get(ev.pool)
            unit = known_pool.unit if known_pool is not None else ev.unit
            cash_rate = (
                known_pool.cash_equiv_rate
                if known_pool is not None
                else (1.0 if unit == "usd" else 0.0)
            )
            bucket = {
                "pool": ev.pool,
                "provider": ev.provider,
                "unit": unit,
                "cash_equiv_rate": cash_rate,
                "is_cash": known_pool.is_cash if known_pool is not None else False,
                "metered_units": 0.0,
                "reconciled_units": None,
                "actual_usd": None,
                "actual_extra": {},
                "job_ids": set(),
                "events_count": 0,
                "skus": {},
            }
            pool_buckets[ev.pool] = bucket

        bucket["events_count"] += 1
        if ev.job_id:
            bucket["job_ids"].add(ev.job_id)

        if ev.source == "metered":
            bucket["metered_units"] += ev.units
        elif is_snapshot_reconcile(ev):
            bucket["reconciled_units"] = ev.units
            if is_actual_billing_event(ev):
                bucket["actual_usd"] = ev.units
                bucket["actual_extra"] = {
                    "billing_api_source": ev.extra.get("billing_source"),
                    "billing_period": ev.extra.get("period"),
                    "billed_cost_usd": ev.extra.get("billed_cost_usd"),
                    "actual_recorded_at": dt_to_iso(ev.recorded_at),
                }
        else:
            prev_rec = bucket["reconciled_units"]
            bucket["reconciled_units"] = (prev_rec or 0.0) + ev.units

        if ev.source == "metered" or not is_snapshot_reconcile(ev):
            sku_bucket = bucket["skus"].get(ev.sku)
            if sku_bucket is None:
                sku_bucket = {
                    "sku": ev.sku,
                    "unit": bucket["unit"],
                    "metered_units": 0.0,
                    "job_ids": set(),
                    "events_count": 0,
                }
                bucket["skus"][ev.sku] = sku_bucket
            sku_bucket["events_count"] += 1
            if ev.job_id:
                sku_bucket["job_ids"].add(ev.job_id)
            if ev.source == "metered":
                sku_bucket["metered_units"] += ev.units

    return pool_buckets


def _build_pool_spend(pool_name: str, b: dict[str, Any]) -> PoolSpend:
    unit = b["unit"]
    rate = float(b["cash_equiv_rate"])
    metered_val = round(float(b["metered_units"]), 6)
    reconciled_val = (
        round(float(b["reconciled_units"]), 6) if b["reconciled_units"] is not None else None
    )
    est_usd = round(to_est_usd(metered_val, unit, rate), 6)
    actual_usd = round(float(b["actual_usd"]), 6) if b["actual_usd"] is not None else None

    if actual_usd is not None:
        pool_billing_source: BillingSource = "actual_api"
    elif metered_val > 0 or (reconciled_val is not None and reconciled_val > 0):
        pool_billing_source = "estimated_local"
    else:
        pool_billing_source = "none"

    by_sku_models: dict[str, SkuSpend] = {}
    for sku_name in sorted(b["skus"]):
        sb = b["skus"][sku_name]
        sku_metered = round(float(sb["metered_units"]), 6)
        by_sku_models[sku_name] = SkuSpend(
            sku=sku_name,
            unit=sb["unit"],
            metered_units=sku_metered,
            est_usd=round(to_est_usd(sku_metered, unit, rate), 6),
            jobs_count=len(sb["job_ids"]),
            events_count=int(sb["events_count"]),
        )

    pool_extra = {k: v for k, v in b["actual_extra"].items() if v is not None}
    pool_spend = PoolSpend(
        pool=pool_name,
        provider=b["provider"],
        unit=unit,
        metered_units=metered_val,
        reconciled_units=reconciled_val,
        est_usd=est_usd,
        actual_usd=actual_usd,
        billing_source=pool_billing_source,
        cash_equiv_rate=rate,
        is_cash=bool(b["is_cash"]),
        jobs_count=len(b["job_ids"]),
        events_count=int(b["events_count"]),
        by_sku=by_sku_models,
        extra=pool_extra,
    )

    return pool_spend


def _build_provider_spend(prov_name: str, pb: dict[str, Any]) -> ProviderSpend:
    prov_actual = round(sum(pb["actual_values"]), 6) if pb["actual_values"] else None
    prov_source = combine_billing_sources(pb["sources"])
    prov_skus = {
        sku_name: SkuSpend(
            sku=sku_name,
            unit=sb["unit"],
            metered_units=round(float(sb["metered_units"]), 6),
            est_usd=round(float(sb["est_usd"]), 6),
            jobs_count=len(sb["job_ids"]),
            events_count=int(sb["events_count"]),
        )
        for sku_name, sb in sorted(pb["skus"].items())
    }
    return ProviderSpend(
        provider=prov_name,
        metered_by_unit=dict(sorted(pb["metered_by_unit"].items())),
        est_usd=round(float(pb["est_usd"]), 6),
        actual_usd=prov_actual,
        billing_source=prov_source,
        jobs_count=len(pb["job_ids"]),
        events_count=int(pb["events_count"]),
        pools=pb["pools"],
        by_sku=prov_skus,
    )


def aggregate_spend(
    all_pools: dict[str, Pool],
    events: list[UsageEvent],
    *,
    provider_filter: str | None = None,
    providers: Sequence[str] | None = None,
    pool_filter: str | None = None,
    since_dt: datetime | None = None,
    until_dt: datetime | None = None,
    generated_at: datetime | None = None,
) -> SpendSummary:
    ts = generated_at or utc_now()
    filtered_events = [
        event
        for event in events
        if (pool_filter is None or event.pool == pool_filter)
        and (since_dt is None or event.recorded_at >= since_dt)
        and (until_dt is None or event.recorded_at <= until_dt)
    ]
    pool_buckets = _accumulate_pool_buckets(
        all_pools, filtered_events, provider_filter, pool_filter, providers
    )
    provider_buckets: dict[str, dict[str, Any]] = {}
    total_metered_by_unit: dict[str, float] = {}
    total_est_usd = 0.0
    total_actual_values: list[float] = []
    total_job_ids: set[str] = set()
    total_events_count = 0

    for pool_name in sorted(pool_buckets):
        b = pool_buckets[pool_name]
        pool_spend = _build_pool_spend(pool_name, b)
        unit = pool_spend.unit
        metered_val = pool_spend.metered_units
        est_usd = pool_spend.est_usd
        actual_usd = pool_spend.actual_usd
        pool_billing_source = pool_spend.billing_source
        rate = pool_spend.cash_equiv_rate
        prov_name = b["provider"]
        pb = provider_buckets.get(prov_name)
        if pb is None:
            pb = {
                "provider": prov_name,
                "metered_by_unit": {},
                "est_usd": 0.0,
                "actual_values": [],
                "sources": [],
                "job_ids": set(),
                "events_count": 0,
                "pools": {},
                "skus": {},
            }
            provider_buckets[prov_name] = pb

        pb["pools"][pool_name] = pool_spend
        pb["est_usd"] += est_usd
        if actual_usd is not None:
            pb["actual_values"].append(actual_usd)
        pb["sources"].append(pool_billing_source)
        pb["job_ids"].update(b["job_ids"])
        pb["events_count"] += int(b["events_count"])
        if unit != "none" and metered_val > 0:
            pb["metered_by_unit"][unit] = round(
                pb["metered_by_unit"].get(unit, 0.0) + metered_val, 6
            )
            total_metered_by_unit[unit] = round(
                total_metered_by_unit.get(unit, 0.0) + metered_val, 6
            )

        for sku_name, sb in b["skus"].items():
            psb = pb["skus"].get(sku_name)
            if psb is None:
                psb = {
                    "sku": sku_name,
                    "unit": sb["unit"],
                    "metered_units": 0.0,
                    "est_usd": 0.0,
                    "job_ids": set(),
                    "events_count": 0,
                }
                pb["skus"][sku_name] = psb
            psb["metered_units"] += float(sb["metered_units"])
            psb["est_usd"] += to_est_usd(float(sb["metered_units"]), unit, rate)
            psb["job_ids"].update(sb["job_ids"])
            psb["events_count"] += int(sb["events_count"])

        total_est_usd += est_usd
        if actual_usd is not None:
            total_actual_values.append(actual_usd)
        total_job_ids.update(b["job_ids"])
        total_events_count += int(b["events_count"])

    provider_models: dict[str, ProviderSpend] = {}
    provider_sources: list[BillingSource] = []
    for prov_name in sorted(provider_buckets):
        pb = provider_buckets[prov_name]
        provider_model = _build_provider_spend(prov_name, pb)
        provider_sources.append(provider_model.billing_source)
        provider_models[prov_name] = provider_model

    return SpendSummary(
        generated_at=ts,
        since=since_dt,
        until=until_dt,
        provider_filter=provider_filter,
        pool_filter=pool_filter,
        metered_by_unit=dict(sorted(total_metered_by_unit.items())),
        est_usd=round(float(total_est_usd), 6),
        actual_usd=round(sum(total_actual_values), 6) if total_actual_values else None,
        billing_source=combine_billing_sources(provider_sources),
        jobs_count=len(total_job_ids),
        events_count=total_events_count,
        providers=provider_models,
    )


class SpendStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record_usage(self, event: UsageEvent) -> None:
        extra_payload = dict(event.extra)
        if "reconcile_mode" in event.model_fields_set or event.reconcile_mode == "snapshot":
            extra_payload["reconcile_mode"] = event.reconcile_mode
        if "actual_billing" in event.model_fields_set or event.actual_billing:
            extra_payload["actual_billing"] = event.actual_billing
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO usage_events (
                    event_id, pool, provider, sku, job_id, attempt,
                    units, unit, source, recorded_at, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.pool,
                    event.provider,
                    event.sku,
                    event.job_id,
                    event.attempt,
                    event.units,
                    event.unit,
                    event.source,
                    dt_to_iso(event.recorded_at),
                    json.dumps(extra_payload),
                ),
            )
            if event.source == "metered":
                conn.execute(
                    "UPDATE pools SET used_metered = used_metered + ? WHERE name = ?",
                    (event.units, event.pool),
                )
            elif is_snapshot_reconcile(event):
                conn.execute(
                    "UPDATE pools SET used_reconciled = ? WHERE name = ?",
                    (event.units, event.pool),
                )
            else:
                conn.execute(
                    "UPDATE pools SET used_reconciled = COALESCE(used_reconciled, 0.0) + ? WHERE name = ?",
                    (event.units, event.pool),
                )

    def list_usage_events(self, job_id: str | None = None) -> list[UsageEvent]:
        with self.db.transaction() as conn:
            if job_id is not None:
                rows = conn.execute(
                    "SELECT * FROM usage_events WHERE job_id = ? ORDER BY recorded_at ASC",
                    (job_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM usage_events ORDER BY recorded_at ASC"
                ).fetchall()
            return [row_to_usage_event(row, utc_now()) for row in rows]

    def summarize_spend(
        self,
        *,
        provider: str | None = None,
        providers: Sequence[str] | None = None,
        pool: str | None = None,
        since: str | datetime | None = None,
        until: str | datetime | None = None,
        now: datetime | None = None,
    ) -> SpendSummary:
        ts = now or utc_now()
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        since_dt = parse_time_window(since, now=ts)
        until_dt = parse_time_window(until, now=ts)

        provider_filter = (
            provider.strip() if isinstance(provider, str) and provider.strip() else None
        )
        pool_filter = pool.strip() if isinstance(pool, str) and pool.strip() else None

        with self.db.transaction() as conn:
            pool_rows = conn.execute("SELECT * FROM pools ORDER BY name").fetchall()
            all_pools = {row["name"]: row_to_pool(row) for row in pool_rows}

            clauses: list[str] = []
            params: list[Any] = []
            if providers:
                placeholders = ", ".join("?" for _ in providers)
                clauses.append(f"provider IN ({placeholders})")
                params.extend(providers)
            elif provider_filter is not None:
                clauses.append("provider = ?")
                params.append(provider_filter)
            if pool_filter is not None:
                clauses.append("pool = ?")
                params.append(pool_filter)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            event_rows = conn.execute(
                f"SELECT * FROM usage_events {where_sql} ORDER BY recorded_at ASC, rowid ASC",
                params,
            ).fetchall()

        events = [row_to_usage_event(row, ts) for row in event_rows]
        events = [
            event
            for event in events
            if (since_dt is None or event.recorded_at >= since_dt)
            and (until_dt is None or event.recorded_at <= until_dt)
        ]
        return aggregate_spend(
            all_pools,
            events,
            provider_filter=provider_filter,
            providers=providers,
            pool_filter=pool_filter,
            since_dt=since_dt,
            until_dt=until_dt,
            generated_at=ts,
        )
