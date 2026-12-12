from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from gpupie.models import Handle, JobSpec, Lease, LeaseAwareProvider, Provider, utc_now
from gpupie.storage.db import Database, dt_to_iso


def _normalize_dt(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _lease_identifiers(lease: Lease | None, handle: Handle | None = None) -> list[str]:
    candidates: list[str] = []
    if lease is not None:
        if lease.lease_id:
            candidates.append(lease.lease_id)
        runtime_name = str(lease.extra.get("runtime_name") or "").strip()
        if runtime_name and runtime_name not in candidates:
            candidates.append(runtime_name)
    if handle is not None:
        for field in ("runtime_name", "lease_id"):
            identifier = str(handle.extra.get(field) or "").strip()
            if identifier and identifier not in candidates:
                candidates.append(identifier)
    return candidates


def _lease_matches_identifiers(lease: Lease, identifiers: set[str]) -> bool:
    if lease.lease_id in identifiers:
        return True
    runtime_name = str(lease.extra.get("runtime_name") or "").strip()
    return bool(runtime_name and runtime_name in identifiers)


def _payload_matches_identifiers(payload_json: str, identifiers: set[str]) -> bool:
    try:
        payload = json.loads(payload_json)
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    extra = payload.get("extra")
    if not isinstance(extra, dict):
        return False
    runtime_name = str(extra.get("runtime_name") or "").strip()
    return bool(runtime_name and runtime_name in identifiers)


def _parse_live_lease(payload_json: str, now_utc: datetime) -> Lease | None:
    try:
        lease = Lease.model_validate_json(payload_json)
    except Exception:
        return None
    if _normalize_dt(lease.expires_at) <= now_utc:
        return None
    return lease


def _partition_rows(rows: list[sqlite3.Row], now_utc: datetime) -> tuple[list[Lease], list[str]]:
    live: list[Lease] = []
    expired_ids: list[str] = []
    for row in rows:
        lease_id = str(row["lease_id"])
        lease = _parse_live_lease(row["payload_json"], now_utc)
        if lease is None:
            expired_ids.append(lease_id)
        else:
            live.append(lease)
    return live, expired_ids


def _delete_lease_ids(conn: sqlite3.Connection, lease_ids: list[str]) -> None:
    if lease_ids:
        conn.executemany(
            "DELETE FROM warm_leases WHERE lease_id = ?",
            [(lease_id,) for lease_id in lease_ids],
        )


def _select_matching_lease(leases: list[Lease], env_hash: str) -> tuple[Lease | None, list[Lease]]:
    selected: Lease | None = None
    remaining: list[Lease] = []
    for lease in leases:
        matches_env = not lease.env_hash or not env_hash or lease.env_hash == env_hash
        if selected is None and matches_env:
            selected = lease
        else:
            remaining.append(lease)
    return selected, remaining


class LeasePool:
    def __init__(
        self,
        default_lease_ttl_sec: int = 1800,
        lock: threading.Lock | None = None,
        db: Database | None = None,
    ) -> None:
        self.default_lease_ttl_sec = default_lease_ttl_sec
        self._lock = lock if lock is not None else threading.Lock()
        self._db = db
        self._warm_leases: dict[tuple[str, str], list[Lease]] = {}
        if self._db is not None:
            self.warm_leases(utc_now())

    def _set_bucket(self, key: tuple[str, str], leases: list[Lease]) -> None:
        if leases:
            self._warm_leases[key] = leases
        else:
            self._warm_leases.pop(key, None)

    def _sync_from_db_conn(self, conn: sqlite3.Connection, now_utc: datetime) -> list[Lease]:
        rows = conn.execute(
            "SELECT lease_id, payload_json FROM warm_leases ORDER BY updated_at ASC, lease_id ASC"
        ).fetchall()
        live_all, expired_ids = _partition_rows(rows, now_utc)
        _delete_lease_ids(conn, expired_ids)
        grouped: dict[tuple[str, str], list[Lease]] = {}
        for lease in live_all:
            grouped.setdefault((lease.provider, lease.sku), []).append(lease)
        self._warm_leases.clear()
        self._warm_leases.update(grouped)
        return live_all

    def _load_bucket_from_db_conn(
        self, conn: sqlite3.Connection, provider_name: str, sku_name: str, now_utc: datetime
    ) -> list[Lease]:
        rows = conn.execute(
            """
            SELECT lease_id, payload_json
            FROM warm_leases
            WHERE provider = ? AND sku = ?
            ORDER BY updated_at ASC, lease_id ASC
            """,
            (provider_name, sku_name),
        ).fetchall()
        live, expired_ids = _partition_rows(rows, now_utc)
        _delete_lease_ids(conn, expired_ids)
        return live

    def _prune_expired_in_db_conn(self, conn: sqlite3.Connection, now_utc: datetime) -> None:
        rows = conn.execute("SELECT lease_id, payload_json FROM warm_leases").fetchall()
        _, expired_ids = _partition_rows(rows, now_utc)
        _delete_lease_ids(conn, expired_ids)

    def _borrow_from_db(
        self, provider_name: str, sku_name: str, env_hash: str, now_utc: datetime
    ) -> Lease | None:
        assert self._db is not None
        with self._db.transaction(immediate=True) as conn:
            live = self._load_bucket_from_db_conn(conn, provider_name, sku_name, now_utc)
            selected, remaining = _select_matching_lease(live, env_hash)
            if selected is not None:
                conn.execute("DELETE FROM warm_leases WHERE lease_id = ?", (selected.lease_id,))
            self._set_bucket((provider_name, sku_name), remaining)
            return selected

    def _save_lease_to_db(self, lease: Lease, now_utc: datetime) -> None:
        assert self._db is not None
        expires_iso = dt_to_iso(_normalize_dt(lease.expires_at)) or ""
        updated_iso = dt_to_iso(now_utc) or ""
        with self._db.transaction(immediate=True) as conn:
            self._prune_expired_in_db_conn(conn, now_utc)
            conn.execute(
                """
                INSERT OR REPLACE INTO warm_leases (
                    lease_id, provider, sku, env_hash, expires_at, payload_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lease.lease_id,
                    lease.provider,
                    lease.sku,
                    lease.env_hash,
                    expires_iso,
                    lease.model_dump_json(),
                    updated_iso,
                ),
            )

    def _discard_from_memory(self, id_set: set[str]) -> None:
        for key in list(self._warm_leases):
            remaining = [
                item for item in self._warm_leases[key]
                if not _lease_matches_identifiers(item, id_set)
            ]
            self._set_bucket(key, remaining)

    def _discard_from_db(self, id_set: set[str]) -> None:
        if self._db is None:
            return
        with self._db.transaction(immediate=True) as conn:
            rows = conn.execute("SELECT lease_id, payload_json FROM warm_leases").fetchall()
            delete_ids = [
                str(row["lease_id"])
                for row in rows
                if str(row["lease_id"]) in id_set
                or _payload_matches_identifiers(row["payload_json"], id_set)
            ]
            _delete_lease_ids(conn, delete_ids)

    def warm_leases(self, now: datetime) -> list[Lease]:
        now_utc = _normalize_dt(now)
        with self._lock:
            if self._db is not None:
                with self._db.transaction(immediate=True) as conn:
                    return self._sync_from_db_conn(conn, now_utc)
            result: list[Lease] = []
            for key in list(self._warm_leases):
                live = [lease for lease in self._warm_leases[key] if _normalize_dt(lease.expires_at) > now_utc]
                self._set_bucket(key, live)
                result.extend(live)
            return result

    def borrow(self, provider_name: str, sku_name: str, env_hash: str, now: datetime) -> Lease | None:
        key = (provider_name, sku_name)
        now_utc = _normalize_dt(now)
        with self._lock:
            if self._db is not None:
                return self._borrow_from_db(provider_name, sku_name, env_hash, now_utc)
            bucket = self._warm_leases.get(key)
            if not bucket:
                return None
            live = [lease for lease in bucket if _normalize_dt(lease.expires_at) > now_utc]
            selected, remaining = _select_matching_lease(live, env_hash)
            self._set_bucket(key, remaining)
            return selected

    def return_lease(self, provider: Provider, lease: Lease, now: datetime) -> None:
        now_utc = _normalize_dt(now)
        if _normalize_dt(lease.expires_at) <= now_utc:
            return
        key = (lease.provider, lease.sku)
        with self._lock:
            if self._db is not None:
                self._save_lease_to_db(lease, now_utc)
            bucket = [
                item for item in self._warm_leases.get(key, [])
                if _normalize_dt(item.expires_at) > now_utc and item.lease_id != lease.lease_id
            ]
            bucket.append(lease)
            self._warm_leases[key] = bucket
        register_fn = provider.register_lease if isinstance(provider, LeaseAwareProvider) else getattr(provider, "register_lease", None)
        if callable(register_fn):
            try:
                register_fn(lease)
            except Exception:
                pass

    def discard(self, provider: Provider, lease: Lease | None, handle: Handle | None = None) -> None:
        candidates = _lease_identifiers(lease, handle)
        if candidates:
            id_set = set(candidates)
            with self._lock:
                self._discard_from_memory(id_set)
                self._discard_from_db(id_set)
        release_fn = provider.release_lease if isinstance(provider, LeaseAwareProvider) else getattr(provider, "release_lease", None)
        if not callable(release_fn):
            return
        for identifier in candidates:
            try:
                release_fn(identifier)
            except Exception:
                pass

    def extract_reusable(self, provider: Provider, handle: Handle, spec: JobSpec, now: datetime) -> Lease | None:
        if handle.extra.get("lease_reusable") is False:
            return None
        raw_lease = handle.extra.get("lease")
        if isinstance(raw_lease, Lease):
            return raw_lease if raw_lease.expires_at > now else None
        if isinstance(raw_lease, dict):
            parsed = Lease.model_validate(raw_lease)
            return parsed if parsed.expires_at > now else None
        build_fn = provider.build_lease if isinstance(provider, LeaseAwareProvider) else getattr(provider, "build_lease", None)
        if callable(build_fn):
            built = build_fn(handle, spec)
            return built if isinstance(built, Lease) and built.expires_at > now else None
        runtime_name = str(handle.extra.get("runtime_name") or "").strip()
        if runtime_name:
            extra: dict[str, Any] = {"runtime_name": runtime_name}
            session_name = str(handle.extra.get("session_name") or "").strip()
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
