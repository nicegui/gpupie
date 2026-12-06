from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from gpupie.failure_policy import FailurePolicy
from gpupie.lease_pool import LeasePool
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState, AttemptStatus, FailureClass, GpuType, Handle, JobSpec, KnownGpuType,
    Lease, LeaseAwareProvider, Pool, ProviderCaps, ReapableSlotProvider, ResourceReq,
    SkuSpec, UsageEvent, utc_now,
)
from gpupie.router import Router
from gpupie.runner import JobRunner, QueueScheduler as RunnerQueueScheduler
from gpupie.scheduler import QueueScheduler
from gpupie.storage.spend import is_actual_billing_event, is_snapshot_reconcile


class ContractProvider:
    name = "contract"

    def __init__(self, outcomes: list[AttemptStatus] | None = None, backup_sku: bool = False) -> None:
        self.outcomes = outcomes or [AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0)]
        self.backup_sku = backup_sku
        self.launched: list[tuple[JobSpec, Lease | None]] = []
        self.cancelled: list[Handle] = []
        self.registered: list[Lease] = []
        self.released: list[str] = []
        self.poll_count = 0
        self.on_poll = None

    def capabilities(self) -> ProviderCaps:
        skus = [SkuSpec(sku="gpu", pool="credits", gpu="rtx4090", vram_gb=24, units_per_hour=1)]
        if self.backup_sku:
            skus.append(SkuSpec(sku="large", pool="credits", gpu="rtx4090", vram_gb=32, units_per_hour=2))
        return ProviderCaps(provider=self.name, skus=skus)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.launched.append((spec, lease))
        return Handle(provider=self.name, sku=spec.extra["_sku"], pool="credits", job_id=spec.job_id,
                      attempt=spec.extra["_attempt"], remote_id="initial",
                      extra={"runtime_name": "warm-runtime"})

    def poll(self, handle: Handle) -> AttemptStatus:
        self.poll_count += 1
        if self.on_poll is not None:
            self.on_poll(self.poll_count)
        return self.outcomes[min(self.poll_count - 1, len(self.outcomes) - 1)]

    def logs(self, handle: Handle, tail: int = 200) -> str:
        return "CUDA out of memory" if self.outcomes[0].provider_signal == "oom" else ""

    def fetch_outputs(self, handle: Handle, dest: str) -> list[str]:
        return ["result.txt"]

    def cancel(self, handle: Handle) -> None:
        self.cancelled.append(handle)

    def register_lease(self, lease: Lease) -> None:
        self.registered.append(lease)

    def release_lease(self, runtime_or_lease_id: str) -> None:
        self.released.append(runtime_or_lease_id)

    def build_lease(self, handle: Handle, spec: JobSpec) -> Lease | None:
        return Lease(lease_id="warm", provider=self.name, sku=handle.sku, env_hash=spec.env.env_hash,
                     expires_at=utc_now() + timedelta(hours=1))

    def stop_reaped_slot(self, slot: dict[str, object]) -> bool:
        return True


def make_runner(tmp_path: Path, provider: ContractProvider, max_attempts: int = 2) -> tuple[JobRunner, Ledger]:
    ledger = Ledger(tmp_path / "contracts.db")
    ledger.upsert_pool(Pool(name="credits", provider=provider.name, unit="usd", granted=100, cash_equiv_rate=1))
    runner = JobRunner(Router([provider], ledger), ledger, outputs_root=tmp_path / "outputs",
                       poll_interval_sec=0, transient_backoff_sec=0, max_attempts=max_attempts)
    return runner, ledger


def test_provider_protocols_and_partial_lease_fallback() -> None:
    provider = ContractProvider()
    assert isinstance(provider, LeaseAwareProvider)
    assert isinstance(provider, ReapableSlotProvider)
    partial = Mock(spec=["register_lease", "release_lease"])
    assert not isinstance(partial, LeaseAwareProvider)
    assert not isinstance(partial, ReapableSlotProvider)
    pool = LeasePool()
    now = utc_now()
    lease = Lease(lease_id="partial", provider="contract", sku="gpu", env_hash="default",
                  expires_at=now + timedelta(minutes=10))
    pool.return_lease(partial, lease, now)
    partial.register_lease.assert_called_once_with(lease)
    assert pool.borrow("contract", "gpu", "default", now) == lease
    pool.discard(partial, lease)
    partial.release_lease.assert_called_once_with("partial")
    assert pool.extract_reusable(partial,
        Handle(provider="contract", sku="gpu", pool="credits", job_id="job", attempt=1,
               remote_id="remote", extra={"runtime_name": "partial-runtime"}),
        JobSpec(entry=["python"]), now).lease_id == "partial-runtime"
    assert FailurePolicy().next_oom_state(False, 8, 24) == (True, True, 25)
    assert QueueScheduler is RunnerQueueScheduler


@pytest.mark.parametrize("remote,app_id,expected", [
    ("preferred", "legacy", "preferred"), (None, "legacy", "legacy"),
])
def test_remote_handle_updates_slot_during_run(tmp_path: Path, remote: str | None, app_id: str, expected: str) -> None:
    provider = ContractProvider([
        AttemptStatus(state=AttemptState.RUNNING, remote_handle_id=remote, extra={"app_id": app_id}),
        AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0),
    ])
    runner, ledger = make_runner(tmp_path, provider)
    heartbeat = Mock(wraps=ledger.heartbeat_slot)
    ledger.heartbeat_slot = heartbeat
    result = runner.run(JobSpec(entry=["python"]))
    assert result.status == "ok"
    assert any(call.kwargs.get("handle_id") == expected for call in heartbeat.call_args_list)
    assert runner.warm_leases()
    assert runner._warm_leases is runner.lease_pool._warm_leases


@pytest.mark.parametrize("gpu", ["mps", "rtx3060", "rtx4090", "custom-gpu"])
def test_gpu_strings_validate(gpu: str) -> None:
    assert ResourceReq(gpu=gpu).gpu == gpu
    assert SkuSpec(sku="gpu", pool="pool", gpu=gpu).gpu == gpu
    assert GpuType is not None and KnownGpuType is not None


def test_usage_contract_and_sqlite_round_trip(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "spend.db")
    ledger.upsert_pool(Pool(name="credits", provider="contract", unit="usd", granted=100,
                            cash_equiv_rate=1, is_cash=True))
    base = dict(pool="credits", provider="contract", sku="gpu", units=3.0,
                unit="usd", source="reconciled")
    derived = UsageEvent(**base, extra={"billing_source": "actual_api"})
    assert derived.reconcile_mode == "snapshot" and derived.actual_billing
    assert UsageEvent(**base, job_id="job", extra={"snapshot": True}).reconcile_mode == "snapshot"
    assert UsageEvent(**base, extra={"reconcile_mode": "delta", "actual_billing": False}).reconcile_mode == "delta"
    assert UsageEvent(**base, extra={"billing_source": "estimated_local"}).actual_billing is False
    explicit = UsageEvent(**base, reconcile_mode="delta", actual_billing=False,
                          extra={"snapshot": True, "billing_source": "actual_api"})
    assert not is_snapshot_reconcile(explicit) and not is_actual_billing_event(explicit)
    ledger.record_usage(derived)
    ledger.record_usage(explicit)
    loaded = {event.event_id: event for event in ledger.list_usage_events()}
    assert loaded[derived.event_id].reconcile_mode == "snapshot"
    assert loaded[derived.event_id].actual_billing is True
    assert loaded[explicit.event_id].reconcile_mode == "delta"
    assert loaded[explicit.event_id].actual_billing is False
    assert ledger.summarize_spend().actual_usd == 3.0
    mutable = UsageEvent(**base, job_id="job")
    mutable.extra["snapshot"] = True
    mutable.extra["billing_source"] = "actual_api"
    assert is_snapshot_reconcile(mutable) and is_actual_billing_event(mutable)


def test_runner_random_uniform_controls_transient_retry_delay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = ContractProvider([
        AttemptStatus(state=AttemptState.FAILED, exit_code=1, provider_signal="connection_reset"),
        AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0),
    ])
    runner, _ = make_runner(tmp_path, provider)
    runner.transient_backoff_sec = 5.0
    spec = JobSpec(entry=["python"])
    cancel_event = Event()
    delays: list[float | None] = []
    runner._cancel_events[spec.job_id] = cancel_event
    monkeypatch.setattr(cancel_event, "wait", lambda timeout: delays.append(timeout) or False)
    monkeypatch.setattr("gpupie.runner.random.uniform", lambda low, high: 0.8)

    result = runner.run(spec)

    assert result.status == "ok"
    assert result.attempts[0].failure == FailureClass.INFRA_TRANSIENT
    assert delays == [4.0]


def test_failure_oom_retry_floor_and_warm_lease_reuse(tmp_path: Path) -> None:
    provider = ContractProvider([
        AttemptStatus(state=AttemptState.FAILED, exit_code=1, provider_signal="oom"),
        AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0),
    ], backup_sku=True)
    runner, _ = make_runner(tmp_path, provider)
    result = runner.run(JobSpec(entry=["python"]))
    assert result.status == "ok"
    assert result.attempts[0].failure == FailureClass.OOM
    assert provider.launched[1][0].resources.min_vram_gb == 25
    assert len(result.attempts) == 2
    returned_lease = provider.registered[-1]
    runner.run(JobSpec(entry=["python"], resources=ResourceReq(min_vram_gb=25)))
    assert provider.launched[2][1] == returned_lease


def test_cancel_during_poll_and_user_error_failure(tmp_path: Path) -> None:
    provider = ContractProvider([AttemptStatus(state=AttemptState.RUNNING)])
    runner, ledger = make_runner(tmp_path, provider)
    spec = JobSpec(entry=["python"])
    runner._cancel_events[spec.job_id] = Event()
    provider.on_poll = lambda count: runner._cancel_events[spec.job_id].set()
    result = runner.run(spec)
    assert result.status == "cancelled"
    assert provider.cancelled
    assert ledger.get_job(spec.job_id)["state"].value == "cancelled"
    failed_provider = ContractProvider([AttemptStatus(state=AttemptState.FAILED, exit_code=1)])
    failed_runner, _ = make_runner(tmp_path / "failed", failed_provider)
    failed = failed_runner.run(JobSpec(entry=["python"]))
    assert failed.status == "failed" and failed.failure == FailureClass.USER_ERROR
    assert len(failed.attempts) == 1
