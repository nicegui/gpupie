from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpupie.ledger import Ledger, parse_time_window
from gpupie.models import Pool, UsageEvent
from gpupie.providers.modal import (
    ModalProvider,
    fetch_modal_billing_summary,
    parse_modal_billing_summary,
)


def _make_ledger(tmp_path: Path) -> Ledger:
    ledger = Ledger(db_path=tmp_path / "spend.db")
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.833,
            cash_equiv_rate=1.0,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="hf-cash",
            provider="hf_jobs",
            unit="usd",
            granted=50.0,
            safety_cap_ratio=1.0,
            cash_equiv_rate=1.0,
            is_cash=True,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="kaggle-weekly",
            provider="kaggle",
            unit="hour",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.4,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
        )
    )
    return ledger


def test_used_reconciled_accumulates_per_job_and_overwrites_snapshots(tmp_path: Path) -> None:
    ledger = _make_ledger(tmp_path)

    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-m1",
            attempt=1,
            units=1.25,
            unit="usd",
            source="reconciled",
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-m2",
            attempt=1,
            units=0.75,
            unit="usd",
            source="reconciled",
        )
    )
    modal_pool = ledger.get_pool("modal-free")
    assert modal_pool is not None
    assert modal_pool.used_reconciled == pytest.approx(2.0)

    ledger.record_usage(
        UsageEvent(
            pool="hf-cash",
            provider="hf_jobs",
            sku="hf-t4-small",
            job_id="job-h1",
            attempt=1,
            units=0.40,
            unit="usd",
            source="reconciled",
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="hf-cash",
            provider="hf_jobs",
            sku="hf-a10g-small",
            job_id="job-h2",
            attempt=1,
            units=1.10,
            unit="usd",
            source="reconciled",
        )
    )
    hf_pool = ledger.get_pool("hf-cash")
    assert hf_pool is not None
    assert hf_pool.used_reconciled == pytest.approx(1.50)

    ledger.record_usage(
        UsageEvent(
            pool="kaggle-weekly",
            provider="kaggle",
            sku="kaggle-t4x2",
            job_id="job-k1",
            attempt=1,
            units=0.5,
            unit="hour",
            source="reconciled",
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="kaggle-weekly",
            provider="kaggle",
            sku="kaggle-t4x2",
            job_id="job-k2",
            attempt=1,
            units=1.25,
            unit="hour",
            source="reconciled",
        )
    )
    kaggle_pool = ledger.get_pool("kaggle-weekly")
    assert kaggle_pool is not None
    assert kaggle_pool.used_reconciled == pytest.approx(1.75)

    ledger.record_usage(
        UsageEvent(
            pool="colab-cu",
            provider="colab",
            sku="colab-subscription",
            job_id=None,
            units=120.0,
            unit="cu",
            source="reconciled",
        )
    )
    colab_pool = ledger.get_pool("colab-cu")
    assert colab_pool is not None
    assert colab_pool.used_reconciled == pytest.approx(120.0)

    ledger.record_usage(
        UsageEvent(
            pool="colab-cu",
            provider="colab",
            sku="colab-subscription",
            job_id=None,
            units=145.5,
            unit="cu",
            source="reconciled",
        )
    )
    colab_pool = ledger.get_pool("colab-cu")
    assert colab_pool is not None
    assert colab_pool.used_reconciled == pytest.approx(145.5)

    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-billing",
            job_id=None,
            units=2.74,
            unit="usd",
            source="reconciled",
            extra={"billing_source": "modal_billing_api"},
        )
    )
    modal_pool = ledger.get_pool("modal-free")
    assert modal_pool is not None
    assert modal_pool.used_reconciled == pytest.approx(2.74)


def test_parse_time_window() -> None:
    anchor = datetime(2026, 12, 4, 15, 30, 0, tzinfo=timezone.utc)
    assert parse_time_window(None, now=anchor) is None
    assert parse_time_window("", now=anchor) is None
    assert parse_time_window("all", now=anchor) is None
    assert parse_time_window("today", now=anchor) == datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_time_window("month", now=anchor) == datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert parse_time_window("24h", now=anchor) == anchor - timedelta(hours=24)
    assert parse_time_window("7d", now=anchor) == anchor - timedelta(days=7)
    assert parse_time_window("30d", now=anchor) == anchor - timedelta(days=30)
    assert parse_time_window("2w", now=anchor) == anchor - timedelta(weeks=2)
    assert parse_time_window("45m", now=anchor) == anchor - timedelta(minutes=45)
    assert parse_time_window("2026-12-01T00:00:00Z", now=anchor) == datetime(
        2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc
    )
    with pytest.raises(ValueError):
        parse_time_window("not-a-window", now=anchor)


def test_summarize_spend_aggregation_cash_equiv_and_filters(tmp_path: Path) -> None:
    ledger = _make_ledger(tmp_path)
    anchor = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)

    empty = ledger.summarize_spend(now=anchor)
    assert empty.est_usd == 0.0
    assert empty.actual_usd is None
    assert empty.billing_source == "none"
    assert empty.events_count == 0
    assert set(empty.providers.keys()) == {"colab", "hf_jobs", "kaggle", "modal"}

    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-1",
            attempt=1,
            units=1.50,
            unit="usd",
            source="metered",
            recorded_at=anchor - timedelta(days=10),
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-2",
            attempt=1,
            units=1.00,
            unit="usd",
            source="metered",
            recorded_at=anchor - timedelta(hours=2),
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-2",
            attempt=1,
            units=1.05,
            unit="usd",
            source="reconciled",
            recorded_at=anchor - timedelta(hours=1),
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-billing",
            job_id=None,
            units=2.74,
            unit="usd",
            source="reconciled",
            recorded_at=anchor - timedelta(minutes=30),
            extra={"billing_source": "modal_billing_api", "period": "this month", "billed_cost_usd": 0.0},
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="colab-cu",
            provider="colab",
            sku="colab-a100",
            job_id="job-c1",
            attempt=1,
            units=10.0,
            unit="cu",
            source="metered",
            recorded_at=anchor - timedelta(hours=3),
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="colab-cu",
            provider="colab",
            sku="colab-subscription",
            job_id=None,
            units=50.0,
            unit="cu",
            source="reconciled",
            recorded_at=anchor - timedelta(minutes=20),
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="kaggle-weekly",
            provider="kaggle",
            sku="kaggle-t4x2",
            job_id="job-k1",
            attempt=1,
            units=2.5,
            unit="hour",
            source="metered",
            recorded_at=anchor - timedelta(hours=4),
        )
    )

    summary_all = ledger.summarize_spend(now=anchor)
    assert summary_all.metered_by_unit == {"cu": 10.0, "hour": 2.5, "usd": 2.5}
    assert summary_all.est_usd == pytest.approx(2.5 + 10.0 * 0.1 + 2.5 * 0.4)
    assert summary_all.actual_usd == pytest.approx(2.74)
    assert summary_all.billing_source == "mixed"
    assert summary_all.jobs_count == 4
    assert summary_all.events_count == 7

    modal_spend = summary_all.providers["modal"]
    assert modal_spend.metered_by_unit == {"usd": 2.5}
    assert modal_spend.est_usd == pytest.approx(2.5)
    assert modal_spend.actual_usd == pytest.approx(2.74)
    assert modal_spend.billing_source == "actual_api"
    assert modal_spend.jobs_count == 2
    assert modal_spend.by_sku["modal-l4"].metered_units == pytest.approx(2.5)
    assert modal_spend.pools["modal-free"].extra["billing_api_source"] == "modal_billing_api"

    colab_spend = summary_all.providers["colab"]
    assert colab_spend.est_usd == pytest.approx(1.0)
    assert colab_spend.actual_usd is None
    assert colab_spend.billing_source == "estimated_local"
    assert colab_spend.pools["colab-cu"].reconciled_units == pytest.approx(50.0)

    kaggle_spend = summary_all.providers["kaggle"]
    assert kaggle_spend.est_usd == pytest.approx(1.0)
    assert kaggle_spend.actual_usd is None
    assert kaggle_spend.billing_source == "estimated_local"

    summary_7d = ledger.summarize_spend(since="7d", now=anchor)
    assert summary_7d.providers["modal"].est_usd == pytest.approx(1.0)
    assert summary_7d.providers["modal"].actual_usd == pytest.approx(2.74)
    assert summary_7d.jobs_count == 3

    summary_colab_only = ledger.summarize_spend(provider="colab", now=anchor)
    assert list(summary_colab_only.providers.keys()) == ["colab"]
    assert summary_colab_only.actual_usd is None
    assert summary_colab_only.billing_source == "estimated_local"
    assert summary_colab_only.est_usd == pytest.approx(1.0)

    summary_pool_only = ledger.summarize_spend(pool="modal-free", since="24h", now=anchor)
    assert list(summary_pool_only.providers.keys()) == ["modal"]
    assert summary_pool_only.actual_usd == pytest.approx(2.74)
    assert summary_pool_only.billing_source == "actual_api"


def test_modal_billing_parser_and_reconcile_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_payload = {
        "metered_cost": "2.73721039",
        "billed_cost": "0E-8",
        "adjustments": {
            "credits": "-2.71000000",
        },
        "metered_cost_breakdown": {
            "ephemeral_apps": "2.70538881",
            "network_egress": "0.02721039",
        },
    }
    ev = parse_modal_billing_summary(sample_payload)
    assert ev is not None
    assert ev.pool == "modal-free"
    assert ev.provider == "modal"
    assert ev.job_id is None
    assert ev.source == "reconciled"
    assert ev.unit == "usd"
    assert ev.units == pytest.approx(2.73721)
    assert ev.extra["billing_source"] == "modal_billing_api"
    assert ev.extra["billed_cost_usd"] == pytest.approx(0.0)
    assert ev.extra["metered_cost_breakdown"]["ephemeral_apps"] == "2.70538881"

    assert parse_modal_billing_summary(None) is None
    assert parse_modal_billing_summary({}) is None
    assert parse_modal_billing_summary({"metered_cost": "nan"}) is None

    assert fetch_modal_billing_summary(modal_bin="/nonexistent/modal-bin-xyz") is None

    class _DummyBackend:
        def submit(self, request):
            return "r1"

        def poll(self, remote_id):
            raise NotImplementedError

        def cancel(self, remote_id):
            return None

        def list_active(self):
            return []

    provider_ok = ModalProvider(
        backend=_DummyBackend(),
        billing_fetcher=lambda period: sample_payload,
    )
    events = provider_ok.reconcile_usage()
    assert len(events) == 1
    assert events[0].job_id is None
    assert events[0].units == pytest.approx(2.73721)
    assert events[0].extra["billing_source"] == "modal_billing_api"

    def _boom(period: str):
        raise RuntimeError("modal billing unavailable")

    provider_err = ModalProvider(
        backend=_DummyBackend(),
        billing_fetcher=_boom,
    )
    assert provider_err.reconcile_usage() == []

    provider_disabled = ModalProvider(
        backend=_DummyBackend(),
        billing_fetcher=lambda period: sample_payload,
        enable_billing_api=False,
    )
    assert provider_disabled.reconcile_usage() == []
