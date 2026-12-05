from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    Pool,
    Provider,
    ProviderCaps,
    Reject,
    RejectReason,
    ResourceReq,
    SkuSpec,
)
from gpupie.router import Router
from gpupie.runner import JobRunner

NOW = datetime(2026, 6, 1, 12, tzinfo=timezone.utc)


def make_provider(ledger: Ledger, name: str, sku_count: int, hourly_rate: float) -> Mock:
    pool = Pool(name=f"{name}-pool", provider=name, unit="usd", granted=100.0, cash_equiv_rate=1.0, is_cash=True)
    ledger.upsert_pool(pool)
    provider = Mock(spec=Provider)
    provider.name = name
    provider.capabilities.return_value = ProviderCaps(
        provider=name,
        max_slots=1,
        skus=[
            SkuSpec(
                sku=f"{name}-{index}",
                pool=pool.name,
                gpu="l4",
                vram_gb=16 + 8 * index if name == "modal" else 24,
                units_per_hour=hourly_rate + index,
                setup_sec=0,
            )
            for index in range(sku_count)
        ],
    )

    def launch(spec: JobSpec, lease=None) -> Handle:
        return Handle(
            provider=name,
            sku=spec.extra["_sku"],
            pool=pool.name,
            job_id=spec.job_id,
            attempt=spec.extra["_attempt"],
            remote_id=f"{spec.job_id}-{spec.extra['_attempt']}",
            started_at=NOW,
        )

    provider.launch.side_effect = launch
    provider.poll.return_value = AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0)
    provider.logs.return_value = ""
    provider.fetch_outputs.return_value = []
    return provider


@pytest.fixture
def routing(tmp_path: Path) -> tuple[Ledger, Router, Mock, Mock]:
    ledger = Ledger(tmp_path / "ledger.db")
    modal = make_provider(ledger, "modal", sku_count=8, hourly_rate=1.0)
    modal.poll.return_value = AttemptStatus(
        state=AttemptState.FAILED, exit_code=1, provider_signal="connection_reset"
    )
    backup = make_provider(ledger, "backup", sku_count=1, hourly_rate=10.0)
    return ledger, Router([modal, backup], ledger), modal, backup


def test_provider_cooldown_trips_across_skus_and_expires(tmp_path: Path, routing) -> None:
    ledger, router, modal, backup = routing
    first_job = JobSpec(entry=["python", "train.py"], max_cash_usd=20.0)
    first_runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs", max_attempts=1)
    first = first_runner.run(first_job, now=NOW)
    assert [(a.sku, a.failure) for a in first.attempts] == [("modal-0", FailureClass.INFRA_TRANSIENT)]

    second_at = NOW + timedelta(seconds=119)
    second_job = JobSpec(entry=first_job.entry, resources=ResourceReq(min_vram_gb=24), max_cash_usd=20.0)
    runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs", transient_backoff_sec=0)
    second = runner.run(second_job, now=second_at)

    assert second.status == "ok"
    assert [(a.sku, a.failure) for a in second.attempts] == [
        ("modal-1", FailureClass.INFRA_TRANSIENT),
        ("backup-0", None),
    ]
    assert modal.launch.call_count == 2
    assert backup.launch.call_count == 1

    cooldown = ledger.get_quota_state(now=second_at).cooldowns[("modal", "*")]
    assert cooldown.failures == 2
    assert cooldown.until == second_at + timedelta(seconds=120)
    assert cooldown.reason == "INFRA_TRANSIENT_PROVIDER:2/120s"
    assert cooldown.extra["recent_at"] == [NOW.isoformat(), second_at.isoformat()]

    plan = router.explain(first_job, now=cooldown.until - timedelta(seconds=1))
    assert plan.selected is not None and plan.selected.provider == "backup"
    assert [q.provider for q in plan.quotes] == ["backup"]
    assert plan.rejects == [
        Reject(
            provider="modal",
            reason=RejectReason.COOLDOWN,
            detail=f"provider cooldown until {cooldown.until.isoformat()} ({cooldown.reason})",
        )
    ]

    plan = router.explain(first_job, now=cooldown.until)
    assert ("modal", "*") not in ledger.get_quota_state(now=cooldown.until).cooldowns
    assert plan.selected is not None and plan.selected.provider == "modal"


def test_single_transient_keeps_provider_routable(routing) -> None:
    ledger, router, _, _ = routing
    assert ledger.record_provider_transient("modal", now=NOW) is None
    assert ("modal", "*") not in ledger.get_quota_state(now=NOW).cooldowns
    plan = router.explain(JobSpec(entry=["python", "train.py"], max_cash_usd=20.0), now=NOW)
    assert plan.selected is not None and plan.selected.provider == "modal"


def test_transients_outside_window_do_not_trip_breaker(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    assert ledger.record_provider_transient("modal", now=NOW) is None

    second_at = NOW + timedelta(seconds=121)
    assert ledger.record_provider_transient("modal", now=second_at) is None
    assert ("modal", "*") not in ledger.get_quota_state(now=second_at).cooldowns

    third_at = second_at + timedelta(seconds=1)
    cooldown = ledger.record_provider_transient("modal", now=third_at)
    assert cooldown is not None
    assert cooldown.extra["recent_at"] == [second_at.isoformat(), third_at.isoformat()]


@pytest.mark.parametrize("raise_on_launch", [False, True])
@pytest.mark.parametrize("cancel_during_wait", [False, True])
def test_transient_backoff_before_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, routing, raise_on_launch: bool, cancel_during_wait: bool
) -> None:
    ledger, router, modal, _ = routing
    if raise_on_launch:
        modal.launch.side_effect = RuntimeError("connection_reset")

    runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs", max_attempts=2)
    spec = JobSpec(entry=["python", "train.py"], max_cash_usd=20.0)
    cancel_event = Event()
    runner._cancel_events[spec.job_id] = cancel_event
    uniform = Mock(return_value=1.1)
    monkeypatch.setattr("gpupie.runner.random.uniform", uniform)

    def wait(timeout: float) -> None:
        assert timeout == pytest.approx(2.2)
        assert modal.launch.call_count == 1
        slots = ledger.get_quota_state(slot_limits=router.slot_limits(), now=NOW).slots
        assert slots["modal"].active == 0
        if cancel_during_wait:
            cancel_event.set()

    monkeypatch.setattr(cancel_event, "wait", Mock(side_effect=wait))
    result = runner.run(spec, now=NOW)

    uniform.assert_called_once_with(0.8, 1.2)
    cancel_event.wait.assert_called_once()
    assert result.status == ("cancelled" if cancel_during_wait else "failed")
    assert len(result.attempts) == (1 if cancel_during_wait else 2)
    assert all(a.failure == FailureClass.INFRA_TRANSIENT for a in result.attempts)
