from __future__ import annotations

import threading
from datetime import datetime, timedelta
from typing import Any

from gpupie.models import Handle, JobSpec, Lease, LeaseAwareProvider, Provider


class LeasePool:
    def __init__(self, default_lease_ttl_sec: int = 1800, lock: threading.Lock | None = None) -> None:
        self.default_lease_ttl_sec = default_lease_ttl_sec
        self._lock = lock if lock is not None else threading.Lock()
        self._warm_leases: dict[tuple[str, str], list[Lease]] = {}

    def warm_leases(self, now: datetime) -> list[Lease]:
        result: list[Lease] = []
        with self._lock:
            for key in list(self._warm_leases):
                live = [lease for lease in self._warm_leases[key] if lease.expires_at > now]
                if live:
                    self._warm_leases[key] = live
                    result.extend(live)
                else:
                    self._warm_leases.pop(key, None)
        return result

    def borrow(self, provider_name: str, sku_name: str, env_hash: str, now: datetime) -> Lease | None:
        key = (provider_name, sku_name)
        with self._lock:
            bucket = self._warm_leases.get(key)
            if not bucket:
                return None
            live = [lease for lease in bucket if lease.expires_at > now]
            selected: Lease | None = None
            remaining: list[Lease] = []
            for lease in live:
                if selected is None and (not lease.env_hash or not env_hash or lease.env_hash == env_hash):
                    selected = lease
                else:
                    remaining.append(lease)
            if remaining:
                self._warm_leases[key] = remaining
            else:
                self._warm_leases.pop(key, None)
            return selected

    def return_lease(self, provider: Provider, lease: Lease, now: datetime) -> None:
        if lease.expires_at <= now:
            return
        key = (lease.provider, lease.sku)
        with self._lock:
            bucket = [
                item for item in self._warm_leases.get(key, [])
                if item.expires_at > now and item.lease_id != lease.lease_id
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
        release_fn = provider.release_lease if isinstance(provider, LeaseAwareProvider) else getattr(provider, "release_lease", None)
        if not callable(release_fn):
            return
        candidates: list[str] = []
        if lease is not None:
            candidates.append(lease.lease_id)
            runtime_name = str(lease.extra.get("runtime_name") or "").strip()
            if runtime_name and runtime_name not in candidates:
                candidates.append(runtime_name)
        if handle is not None:
            for field in ("runtime_name", "lease_id"):
                identifier = str(handle.extra.get(field) or "").strip()
                if identifier and identifier not in candidates:
                    candidates.append(identifier)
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
