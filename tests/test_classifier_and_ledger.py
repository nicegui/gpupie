from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import FailureClass, Pool, UsageEvent


def test_classify_failure_matrix() -> None:
    assert classify_failure(0, "all good") is None
    assert classify_failure(75, "flushing checkpoint") == FailureClass.PREEMPTED
    assert classify_failure(1, "torch.cuda.OutOfMemoryError: CUDA out of memory") == FailureClass.OOM
    assert classify_failure(1, "RuntimeError: boom") == FailureClass.USER_ERROR
    assert classify_failure(1, "no gpu", provider_signal="capacity_stockout") == FailureClass.CAPACITY
    assert classify_failure(1, "quota reached", provider_signal="quota_exhausted") == FailureClass.QUOTA_EXHAUSTED
    assert classify_failure(1, "unauthorized", provider_signal="401_unauthorized") == FailureClass.AUTH
    assert classify_failure(137, "killed", provider_signal="spot_preempted") == FailureClass.PREEMPTED
    assert classify_failure(143, "terminated", provider_signal="evicted") == FailureClass.PREEMPTED
    assert classify_failure(None, "rpc timeout", provider_signal="503_rpc_timeout") == FailureClass.INFRA_TRANSIENT


def test_ledger_yaml_sync_safety_cap_and_cooldown(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    ledger = Ledger(db_path=db_path)

    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"
    loaded = ledger.load_pools_yaml(pools_yaml)
    assert len(loaded) >= 4

    modal = ledger.get_pool("modal-free")
    assert modal is not None
    assert abs(modal.effective_granted - 30.0 * 0.833) < 1e-6
    assert abs(modal.remaining - 30.0 * 0.833) < 1e-6

    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-1",
            attempt=1,
            units=5.0,
            unit="usd",
        )
    )
    modal_after = ledger.get_pool("modal-free")
    assert modal_after is not None
    assert abs(modal_after.used_metered - 5.0) < 1e-6
    assert abs(modal_after.remaining - (30.0 * 0.833 - 5.0)) < 1e-6

    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    cd1 = ledger.record_cooldown("colab", "colab-a100", reason="CAPACITY", now=t0)
    assert cd1.failures == 1
    assert (cd1.until - t0) == timedelta(seconds=15)

    cd2 = ledger.record_cooldown("colab", "colab-a100", reason="CAPACITY", now=t0)
    assert cd2.failures == 2
    assert (cd2.until - t0) == timedelta(seconds=30)

    cd3 = ledger.record_cooldown("colab", "colab-a100", reason="CAPACITY", now=t0)
    assert cd3.failures == 3
    assert (cd3.until - t0) == timedelta(seconds=60)

    state = ledger.get_quota_state(now=t0 + timedelta(seconds=10))
    assert ("colab", "colab-a100") in state.cooldowns

    expired_state = ledger.get_quota_state(now=t0 + timedelta(seconds=61))
    assert ("colab", "colab-a100") not in expired_state.cooldowns


def test_ledger_wal_mode_enabled(tmp_path: Path) -> None:
    db_path = tmp_path / "wal.db"
    ledger = Ledger(db_path=db_path)
    ledger.upsert_pool(Pool(name="p", provider="x", unit="usd", granted=10.0))
    with ledger._connection() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"
