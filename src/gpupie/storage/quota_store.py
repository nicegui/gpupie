from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from gpupie.models import (
    AttemptState,
    Cooldown,
    FailureClass,
    Pool,
    QuotaState,
    SlotState,
    utc_now,
)
from gpupie.storage.db import Database, dt_to_iso, iso_to_dt

PROVIDER_COOLDOWN_SKU = "*"


def row_to_pool(row: sqlite3.Row) -> Pool:
    return Pool(
        name=row["name"],
        provider=row["provider"],
        unit=row["unit"],
        granted=row["granted"],
        used_metered=row["used_metered"],
        used_reconciled=row["used_reconciled"],
        resets_at=iso_to_dt(row["resets_at"]),
        rollover_days=row["rollover_days"],
        safety_cap_ratio=row["safety_cap_ratio"],
        cash_equiv_rate=row["cash_equiv_rate"],
        is_cash=bool(row["is_cash"]),
        est_demand_per_day=row["est_demand_per_day"],
        shadow_k=row["shadow_k"],
        min_reserved_vram_gb=row["min_reserved_vram_gb"],
        exhausted_until=iso_to_dt(row["exhausted_until"]),
        extra=json.loads(row["extra_json"] or "{}"),
    )


class QuotaStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def upsert_pool(self, pool: Pool, preserve_usage: bool = False) -> None:
        with self.db.transaction() as conn:
            if preserve_usage:
                existing = conn.execute(
                    "SELECT used_metered, used_reconciled, exhausted_until FROM pools WHERE name = ?",
                    (pool.name,),
                ).fetchone()
                if existing is not None:
                    pool = pool.model_copy(
                        update={
                            "used_metered": existing["used_metered"],
                            "used_reconciled": existing["used_reconciled"],
                            "exhausted_until": iso_to_dt(existing["exhausted_until"]),
                        }
                    )
            conn.execute(
                """
                INSERT INTO pools (
                    name, provider, unit, granted, used_metered, used_reconciled,
                    resets_at, rollover_days, safety_cap_ratio, cash_equiv_rate,
                    is_cash, est_demand_per_day, shadow_k, min_reserved_vram_gb,
                    exhausted_until, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    provider = excluded.provider,
                    unit = excluded.unit,
                    granted = excluded.granted,
                    used_metered = excluded.used_metered,
                    used_reconciled = excluded.used_reconciled,
                    resets_at = excluded.resets_at,
                    rollover_days = excluded.rollover_days,
                    safety_cap_ratio = excluded.safety_cap_ratio,
                    cash_equiv_rate = excluded.cash_equiv_rate,
                    is_cash = excluded.is_cash,
                    est_demand_per_day = excluded.est_demand_per_day,
                    shadow_k = excluded.shadow_k,
                    min_reserved_vram_gb = excluded.min_reserved_vram_gb,
                    exhausted_until = excluded.exhausted_until,
                    extra_json = excluded.extra_json
                """,
                (
                    pool.name,
                    pool.provider,
                    pool.unit,
                    pool.granted,
                    pool.used_metered,
                    pool.used_reconciled,
                    dt_to_iso(pool.resets_at),
                    pool.rollover_days,
                    pool.safety_cap_ratio,
                    pool.cash_equiv_rate,
                    int(pool.is_cash),
                    pool.est_demand_per_day,
                    pool.shadow_k,
                    pool.min_reserved_vram_gb,
                    dt_to_iso(pool.exhausted_until),
                    json.dumps(pool.extra),
                ),
            )

    def load_pools_yaml(
        self, yaml_path: str | Path, preserve_usage: bool = True
    ) -> tuple[list[Pool], dict[str, int] | None]:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and isinstance(raw.get("slots"), dict):
            parsed_slots: dict[str, int] = {}
            for provider_name, limit_val in raw["slots"].items():
                if limit_val is None or isinstance(limit_val, bool):
                    continue
                parsed_slots[str(provider_name)] = int(limit_val)
        else:
            parsed_slots = None
        items = raw.get("pools", []) if isinstance(raw, dict) else raw
        loaded: list[Pool] = []
        for item in items:
            pool = Pool.model_validate(item)
            self.upsert_pool(pool, preserve_usage=preserve_usage)
            loaded.append(pool)
        return loaded, parsed_slots

    def get_pool(self, name: str) -> Pool | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM pools WHERE name = ?", (name,)).fetchone()
            return row_to_pool(row) if row is not None else None

    def list_pools(self) -> list[Pool]:
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT * FROM pools ORDER BY name").fetchall()
            return [row_to_pool(row) for row in rows]

    def mark_pool_exhausted(self, pool_name: str, until: datetime) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE pools SET exhausted_until = ? WHERE name = ?",
                (dt_to_iso(until), pool_name),
            )

    def record_cooldown(
        self,
        provider: str,
        sku: str,
        reason: str = "",
        now: datetime | None = None,
        base_sec: int = 15,
        max_sec: int = 3600,
    ) -> Cooldown:
        ts = now or utc_now()
        with self.db.transaction(immediate=True) as conn:
            existing = conn.execute(
                "SELECT failures, until, reason FROM cooldowns WHERE provider = ? AND sku = ?",
                (provider, sku),
            ).fetchone()
            failures = (existing["failures"] + 1) if existing is not None else 1
            delay_sec = min(max_sec, base_sec * (2 ** (failures - 1)))
            until = ts + timedelta(seconds=delay_sec)
            if existing is not None and existing["reason"].startswith("rolling_fail_rate:"):
                if existing["until"] >= dt_to_iso(until):
                    until = iso_to_dt(existing["until"])
                    reason = existing["reason"]
            conn.execute(
                """
                INSERT INTO cooldowns (provider, sku, until, failures, reason, extra_json)
                VALUES (?, ?, ?, ?, ?, '{}')
                ON CONFLICT(provider, sku) DO UPDATE SET
                    until = excluded.until,
                    failures = excluded.failures,
                    reason = excluded.reason
                """,
                (provider, sku, dt_to_iso(until), failures, reason),
            )
        return Cooldown(
            provider=provider,
            sku=sku,
            until=until,
            failures=failures,
            reason=reason,
        )

    def record_provider_transient(
        self,
        provider: str,
        now: datetime | None = None,
        window_sec: int = 120,
        threshold: int = 2,
        cooldown_sec: int = 120,
    ) -> Cooldown | None:
        ts = now or utc_now()
        ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        start = ts - timedelta(seconds=window_sec)
        with self.db.transaction(immediate=True) as conn:
            existing = conn.execute(
                "SELECT extra_json FROM cooldowns WHERE provider = ? AND sku = ?",
                (provider, PROVIDER_COOLDOWN_SKU),
            ).fetchone()
            extra = json.loads(existing["extra_json"]) if existing is not None else {}
            recent = []
            for value in extra.get("recent_at", []):
                timestamp = iso_to_dt(value)
                if timestamp is not None and timestamp >= start:
                    recent.append(value)
            recent.append(ts.isoformat())
            extra["recent_at"] = recent

            failures = len(recent)
            tripped = failures >= threshold
            until = ts + timedelta(seconds=cooldown_sec if tripped else -1)
            reason = f"INFRA_TRANSIENT_PROVIDER:{failures}/{window_sec}s" if tripped else ""
            conn.execute(
                """
                INSERT INTO cooldowns (provider, sku, until, failures, reason, extra_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, sku) DO UPDATE SET
                    until = excluded.until,
                    failures = excluded.failures,
                    reason = excluded.reason,
                    extra_json = excluded.extra_json
                """,
                (
                    provider,
                    PROVIDER_COOLDOWN_SKU,
                    dt_to_iso(until),
                    failures,
                    reason,
                    json.dumps(extra),
                ),
            )

        if tripped:
            return Cooldown(
                provider=provider,
                sku=PROVIDER_COOLDOWN_SKU,
                until=until,
                failures=failures,
                reason=reason,
                extra=extra,
            )
        return None

    def maybe_trip_rolling_cooldown(
        self,
        provider: str,
        sku: str,
        now: datetime | None = None,
        window_minutes: int = 60,
        min_attempts: int = 5,
        fail_rate_threshold: float = 0.8,
        cooldown_minutes: int = 30,
    ) -> Cooldown | None:
        ts = now or utc_now()
        ts = ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)
        start = ts - timedelta(minutes=window_minutes)
        with self.db.transaction(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT state, finished_at, started_at FROM attempts
                WHERE provider = ? AND sku = ? AND state IN (?, ?) AND failure IS NOT ?
                """,
                (
                    provider,
                    sku,
                    AttemptState.SUCCEEDED,
                    AttemptState.FAILED,
                    FailureClass.USER_ERROR,
                ),
            )
            total = failed_count = 0
            for row in rows:
                timestamp = iso_to_dt(row["finished_at"] or row["started_at"])
                if timestamp is not None and start <= timestamp <= ts:
                    total += 1
                    failed_count += row["state"] == AttemptState.FAILED

            if not total or total < min_attempts or failed_count / total < fail_rate_threshold:
                return None

            reason = f"rolling_fail_rate:{failed_count}/{total}"
            row = conn.execute(
                """
                INSERT INTO cooldowns (provider, sku, until, failures, reason)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(provider, sku) DO UPDATE SET
                    until = MAX(cooldowns.until, excluded.until),
                    reason = excluded.reason
                RETURNING *
                """,
                (
                    provider,
                    sku,
                    dt_to_iso(ts + timedelta(minutes=cooldown_minutes)),
                    reason,
                ),
            ).fetchone()
            return Cooldown(
                provider=provider,
                sku=sku,
                until=iso_to_dt(row["until"]),
                failures=row["failures"],
                reason=reason,
                extra=json.loads(row["extra_json"]),
            )

    def clear_cooldown(self, provider: str, sku: str) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                "DELETE FROM cooldowns WHERE provider = ? AND sku = ?",
                (provider, sku),
            )

    def trip_circuit_breaker(self, provider: str, reason: str, now: datetime | None = None) -> None:
        ts = now or utc_now()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO circuit_breakers (provider, reason, tripped_at)
                VALUES (?, ?, ?)
                ON CONFLICT(provider) DO UPDATE SET
                    reason = excluded.reason,
                    tripped_at = excluded.tripped_at
                """,
                (provider, reason, dt_to_iso(ts)),
            )

    def clear_circuit_breaker(self, provider: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM circuit_breakers WHERE provider = ?", (provider,))

    def get_quota_state(
        self,
        slot_limits: dict[str, int] | None = None,
        now: datetime | None = None,
    ) -> QuotaState:
        ts = now or utc_now()
        limits = slot_limits or {}
        with self.db.transaction() as conn:
            pool_rows = conn.execute("SELECT * FROM pools ORDER BY name").fetchall()
            pools = {row["name"]: row_to_pool(row) for row in pool_rows}

            slot_rows = conn.execute(
                "SELECT provider, COUNT(*) AS cnt FROM active_slots GROUP BY provider"
            ).fetchall()
            active_counts = {row["provider"]: int(row["cnt"]) for row in slot_rows}

            providers = (
                set(limits.keys())
                | set(active_counts.keys())
                | {p.provider for p in pools.values()}
            )
            slots = {
                provider: SlotState(
                    provider=provider,
                    active=active_counts.get(provider, 0),
                    limit=limits.get(provider, 1),
                )
                for provider in providers
            }

            cd_rows = conn.execute("SELECT * FROM cooldowns").fetchall()
            cooldowns: dict[tuple[str, str], Cooldown] = {}
            for row in cd_rows:
                until = iso_to_dt(row["until"])
                if until is not None and until > ts:
                    cooldowns[(row["provider"], row["sku"])] = Cooldown(
                        provider=row["provider"],
                        sku=row["sku"],
                        until=until,
                        failures=row["failures"],
                        reason=row["reason"],
                        extra=json.loads(row["extra_json"] or "{}"),
                    )

            cb_rows = conn.execute("SELECT provider FROM circuit_breakers").fetchall()
            circuit_broken = {row["provider"] for row in cb_rows}

        return QuotaState(
            pools=pools,
            slots=slots,
            cooldowns=cooldowns,
            circuit_broken=circuit_broken,
        )
