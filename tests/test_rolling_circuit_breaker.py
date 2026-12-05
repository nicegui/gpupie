from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpupie.ledger import Ledger
from gpupie.models import AttemptRecord, AttemptState, FailureClass, JobSpec, RejectReason, ResourceReq
from gpupie.providers.colab import ColabProvider
from gpupie.providers.modal import ModalProvider
from gpupie.router import Router
from gpupie.runner import JobRunner


NOW = datetime(2026, 6, 1, 12, tzinfo=timezone.utc)
KEY = ("colab", "colab-a100")


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger.db")


def record(
    ledger: Ledger,
    number: int,
    failure: FailureClass | None = FailureClass.CAPACITY,
    *,
    state: AttemptState | None = None,
    started_at: datetime = NOW,
    finished_at: datetime | None = NOW,
    provider: str = KEY[0],
    sku: str = KEY[1],
) -> None:
    ledger.record_attempt(AttemptRecord(
        job_id=f"job-{number}",
        attempt=1,
        provider=provider,
        sku=sku,
        pool="colab-cu",
        state=state or (AttemptState.FAILED if failure else AttemptState.SUCCEEDED),
        failure=failure,
        started_at=started_at,
        finished_at=finished_at,
    ))


@pytest.mark.parametrize("failures, successes", [(4, 0), (3, 2)])
def test_below_threshold_does_not_trip(ledger: Ledger, failures: int, successes: int) -> None:
    for i in range(successes + failures):
        record(ledger, i, None if i < successes else FailureClass.INFRA_TRANSIENT)
    assert ledger.maybe_trip_rolling_cooldown(*KEY, now=NOW) is None
    assert not ledger.get_quota_state(now=NOW).cooldowns


def test_runner_trips_breaker_and_router_uses_fallback(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger.load_pools_yaml(Path(__file__).resolve().parents[1] / "pools.example.yaml")
    colab = ColabProvider()
    router = Router([colab, ModalProvider()], ledger)
    runner = JobRunner(router, ledger, outputs_root=tmp_path, max_attempts=1)
    spec = JobSpec(entry=["train"], resources=ResourceReq(gpu="a100-40", min_vram_gb=40))
    record(ledger, 0, None)
    for i in range(1, 4):
        record(ledger, i, FailureClass.INFRA_TRANSIENT)
    initial = router.plan(spec, now=NOW)
    assert initial.selected is not None
    assert (initial.selected.provider, initial.selected.sku) == KEY

    monkeypatch.setattr(colab, "launch", Mock(side_effect=RuntimeError("capacity_stockout")))
    result = runner.run(spec, now=NOW)
    assert result.failure == FailureClass.CAPACITY
    cooldown = ledger.get_quota_state(now=NOW).cooldowns[KEY]
    assert cooldown.reason == "rolling_fail_rate:4/5"
    assert cooldown.until == NOW + timedelta(minutes=30)
    plan = router.plan(spec, now=cooldown.until - timedelta(microseconds=1))
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert any((r.provider, r.sku) == KEY and r.reason == RejectReason.COOLDOWN for r in plan.rejects)
    recovered = router.plan(spec, now=cooldown.until)
    assert recovered.selected is not None
    assert (recovered.selected.provider, recovered.selected.sku) == KEY


def test_user_error_excluded_from_both_counts(ledger: Ledger) -> None:
    record(ledger, 0, None)
    record(ledger, 1, FailureClass.USER_ERROR)
    for i in range(2, 5):
        record(ledger, i)
    assert ledger.maybe_trip_rolling_cooldown(*KEY, now=NOW) is None
    record(ledger, 5)
    assert ledger.get_quota_state(now=NOW).cooldowns[KEY].reason == "rolling_fail_rate:4/5"

    later = NOW + timedelta(minutes=1)
    record(ledger, 6, FailureClass.USER_ERROR, finished_at=later)
    assert ledger.get_quota_state(now=later).cooldowns[KEY].until == NOW + timedelta(minutes=30)


def test_window_uses_completion_time_with_start_time_fallback(ledger: Ledger) -> None:
    cutoff = NOW - timedelta(hours=1)
    old = cutoff - timedelta(microseconds=1)
    record(ledger, 0, started_at=old, finished_at=old)
    record(ledger, 1, finished_at=NOW + timedelta(microseconds=1))
    record(ledger, 2, None, started_at=cutoff, finished_at=None)
    record(ledger, 3, started_at=old, finished_at=cutoff)
    record(ledger, 4)
    record(ledger, 5)
    assert ledger.maybe_trip_rolling_cooldown(*KEY, now=NOW) is None
    record(ledger, 6)
    assert ledger.get_quota_state(now=NOW).cooldowns[KEY].reason == "rolling_fail_rate:4/5"


def test_only_completed_attempts_for_same_pair_count(ledger: Ledger) -> None:
    record(ledger, 0, provider="other")
    record(ledger, 1, sku="other")
    for i, state in enumerate((AttemptState.PENDING, AttemptState.RUNNING, AttemptState.CANCELLED), 2):
        record(ledger, i, None, state=state, finished_at=None)
    for i in range(5, 9):
        record(ledger, i)
    assert ledger.maybe_trip_rolling_cooldown(*KEY, now=NOW) is None
    record(ledger, 9)
    assert ledger.get_quota_state(now=NOW).cooldowns[KEY].reason == "rolling_fail_rate:5/5"


def test_configurable_breaker_preserves_longer_cooldown(ledger: Ledger) -> None:
    old = NOW - timedelta(minutes=11)
    record(ledger, 0, None, started_at=old, finished_at=old)
    record(ledger, 1, None)
    record(ledger, 2)
    for minutes in (45, 15):
        cooldown = ledger.maybe_trip_rolling_cooldown(
            *KEY, now=NOW, window_minutes=10, min_attempts=2,
            fail_rate_threshold=0.5, cooldown_minutes=minutes,
        )
        assert cooldown is not None
        assert cooldown.reason == "rolling_fail_rate:1/2"
        assert cooldown.until == NOW + timedelta(minutes=45)
        assert cooldown == ledger.get_quota_state(now=NOW).cooldowns[KEY]
