from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpupie.ledger import Ledger, parse_time_window
from gpupie.models import Pool, UsageEvent
from gpupie.providers.gcp_vm import (
    CommandResult,
    GcpVmProvider,
    build_gcp_billing_sql,
    fetch_gcp_billing_summary,
    parse_gcp_billing_summary,
)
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


def test_cli_spend_json_table_and_invalid_window(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import json
    from gpupie.cli import main as cli_main

    db_path = tmp_path / "cli_spend.db"
    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"
    ledger = Ledger(db_path=db_path)
    ledger.load_pools_yaml(pools_yaml)
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-cli-1",
            attempt=1,
            units=1.25,
            unit="usd",
            source="metered",
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-billing",
            job_id=None,
            units=2.7372,
            unit="usd",
            source="reconciled",
            extra={"billing_source": "modal_billing_api", "period": "this month"},
        )
    )

    rc = cli_main(["--db", str(db_path), "spend", "--provider", "modal"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provider_filter"] == "modal"
    assert payload["est_usd"] == pytest.approx(1.25)
    assert payload["actual_usd"] == pytest.approx(2.7372)
    assert payload["billing_source"] == "actual_api"

    rc_table = cli_main(["--db", str(db_path), "spend", "--table"])
    assert rc_table == 0
    table_out = capsys.readouterr().out
    assert "provider" in table_out
    assert "modal" in table_out
    assert "$1.2500" in table_out
    assert "$2.7372" in table_out
    assert "TOTAL" in table_out

    rc_bad = cli_main(["--db", str(db_path), "spend", "--since", "bogus-window"])
    assert rc_bad == 2
    bad_payload = json.loads(capsys.readouterr().out)
    assert "error" in bad_payload


def test_mcp_gpu_spend_tool(tmp_path: Path) -> None:
    from gpupie.mcp_server import create_mcp_server
    from gpupie.runtime import build_runtime

    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"
    rt = build_runtime(
        db_path=tmp_path / "mcp_spend.db",
        pools_yaml=pools_yaml,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    rt.ledger.record_usage(
        UsageEvent(
            pool="colab-cu",
            provider="colab",
            sku="colab-a100",
            job_id="job-mcp-1",
            attempt=1,
            units=20.0,
            unit="cu",
            source="metered",
        )
    )
    server, tools = create_mcp_server(rt)
    assert server is not None

    spend = tools.gpu_spend(provider="colab", since="7d")
    assert spend["provider_filter"] == "colab"
    assert spend["est_usd"] == pytest.approx(2.0)
    assert spend["actual_usd"] is None
    assert spend["billing_source"] == "estimated_local"
    assert spend["metered_by_unit"] == {"cu": 20.0}


def test_web_api_spend_and_dashboard_panel(tmp_path: Path) -> None:
    import json
    import threading
    from urllib.error import HTTPError
    from urllib.request import urlopen

    from gpupie.runtime import build_runtime
    from gpupie.web import create_server

    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"
    rt = build_runtime(
        db_path=tmp_path / "web_spend.db",
        pools_yaml=pools_yaml,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    rt.ledger.record_usage(
        UsageEvent(
            pool="modal-free",
            provider="modal",
            sku="modal-l4",
            job_id="job-web-1",
            attempt=1,
            units=0.85,
            unit="usd",
            source="metered",
        )
    )

    server = create_server(rt, host="127.0.0.1", port=0, enable_scheduler=False)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        base = f"http://{host}:{port}"
        with urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert "/api/spend" in html
        assert "Spend by Provider" in html

        with urlopen(f"{base}/api/spend?since=7d&provider=modal", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["provider_filter"] == "modal"
        assert data["est_usd"] == pytest.approx(0.85)
        assert data["actual_usd"] is None
        assert data["billing_source"] == "estimated_local"

        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base}/api/spend?since=invalid-window", timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_build_gcp_billing_sql_validation_and_filters() -> None:
    sql_minimal = build_gcp_billing_sql("my-proj.billing_ds.gcp_billing_export_v1_ABC123")
    assert "FROM `my-proj.billing_ds.gcp_billing_export_v1_ABC123`" in sql_minimal
    assert "invoice.month = '" in sql_minimal
    assert "project.id" not in sql_minimal
    assert "service.description" not in sql_minimal
    assert "SUM(cost)" in sql_minimal
    assert "UNNEST(credits)" in sql_minimal

    sql_full = build_gcp_billing_sql(
        "billing_ds.export_table$202612",
        project_id="my-gcp-project",
        invoice_month="202612",
        service_description="Compute Engine",
    )
    assert "FROM `billing_ds.export_table$202612`" in sql_full
    assert "invoice.month = '202612'" in sql_full
    assert "project.id = 'my-gcp-project'" in sql_full
    assert "service.description = 'Compute Engine'" in sql_full

    for bad_table in (
        "",
        "single_part",
        "a.b.c.d",
        "proj.ds.tbl; DROP TABLE x",
        "proj.ds.`tbl`",
        "proj.ds.tbl -- comment",
        "proj.ds.tbl' OR '1'='1",
    ):
        with pytest.raises(ValueError):
            build_gcp_billing_sql(bad_table)

    for bad_month in ("", "2026-12", "202613", "202600", "202612' OR '1'='1"):
        with pytest.raises(ValueError):
            build_gcp_billing_sql("proj.ds.tbl", invoice_month=bad_month)

    with pytest.raises(ValueError):
        build_gcp_billing_sql("proj.ds.tbl", project_id="my-gcp-project' OR '1'='1")

    with pytest.raises(ValueError):
        build_gcp_billing_sql("proj.ds.tbl", service_description="Compute Engine'; DROP TABLE x; --")


def test_parse_gcp_billing_summary_variants() -> None:
    raw_json = (
        '[{"gross_cost_usd": "14.2567891", "credits_usd": "-3.50", '
        '"net_cost_usd": "10.7567891", "row_count": "42", "currency": "USD"}]'
    )
    parsed = parse_gcp_billing_summary(raw_json)
    assert parsed == {
        "gross_cost_usd": 14.256789,
        "credits_usd": -3.5,
        "net_cost_usd": 10.756789,
        "row_count": 42,
        "currency": "USD",
    }

    empty_arr = parse_gcp_billing_summary("[]")
    assert empty_arr == {
        "gross_cost_usd": 0.0,
        "credits_usd": 0.0,
        "net_cost_usd": 0.0,
        "row_count": 0,
        "currency": "USD",
    }

    null_sums = parse_gcp_billing_summary(
        [{"gross_cost_usd": None, "credits_usd": None, "net_cost_usd": None, "row_count": "0", "currency": None}]
    )
    assert null_sums == {
        "gross_cost_usd": 0.0,
        "credits_usd": 0.0,
        "net_cost_usd": 0.0,
        "row_count": 0,
        "currency": "USD",
    }

    dict_input = parse_gcp_billing_summary({"gross_cost_usd": 5.5, "credits_usd": -1.25})
    assert dict_input is not None
    assert dict_input["gross_cost_usd"] == pytest.approx(5.5)
    assert dict_input["credits_usd"] == pytest.approx(-1.25)
    assert dict_input["net_cost_usd"] == pytest.approx(4.25)

    assert parse_gcp_billing_summary("") is None
    assert parse_gcp_billing_summary("not-json") is None
    assert parse_gcp_billing_summary("{}") is None
    assert parse_gcp_billing_summary([{"gross_cost_usd": "nan"}]) is None


def test_fetch_gcp_billing_summary_runner_and_fallbacks() -> None:
    captured_cmds: list[list[str]] = []

    def ok_runner(args: list[str], **kwargs) -> CommandResult:
        captured_cmds.append(list(args))
        return CommandResult(
            0,
            stdout='[{"gross_cost_usd":"8.40","credits_usd":"-2.10","net_cost_usd":"6.30","row_count":"11","currency":"USD"}]',
        )

    res = fetch_gcp_billing_summary(
        "billing-proj.billing_ds.gcp_billing_export_v1_XYZ",
        bq_bin="bq-custom",
        project_id="my-gcp-project",
        invoice_month="202612",
        service_description="Compute Engine",
        runner=ok_runner,
    )
    assert res is not None
    assert res["gross_cost_usd"] == pytest.approx(8.4)
    assert res["credits_usd"] == pytest.approx(-2.1)
    assert res["net_cost_usd"] == pytest.approx(6.3)
    assert res["row_count"] == 11
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert cmd[:5] == ["bq-custom", "query", "--use_legacy_sql=false", "--format=json", "--quiet"]
    assert "--project_id=billing-proj" in cmd
    assert "project.id = 'my-gcp-project'" in cmd[-1]
    assert "service.description = 'Compute Engine'" in cmd[-1]

    assert (
        fetch_gcp_billing_summary(
            "billing-proj.billing_ds.export",
            runner=lambda args, **_: CommandResult(1, stderr="Access Denied"),
        )
        is None
    )

    def missing_bin_runner(args: list[str], **kwargs) -> CommandResult:
        raise FileNotFoundError("bq not found")

    assert (
        fetch_gcp_billing_summary(
            "billing-proj.billing_ds.export",
            runner=missing_bin_runner,
        )
        is None
    )

    assert (
        fetch_gcp_billing_summary(
            "billing-proj.billing_ds.export",
            bq_bin="/nonexistent/bq-bin-xyz",
        )
        is None
    )

    assert fetch_gcp_billing_summary("bad_table; DROP TABLE x", runner=ok_runner) is None


def test_gcp_vm_reconcile_usage_billing_bq_and_ledger_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GPUPIE_GCP_BILLING_BQ_TABLE", raising=False)
    monkeypatch.delenv("GPUPIE_GCP_BILLING_SERVICE", raising=False)
    monkeypatch.delenv("GPUPIE_GCP_BILLING_USE_NET", raising=False)

    describe_only = lambda args, **_: CommandResult(0, stdout="TERMINATED\n")

    provider_disabled = GcpVmProvider(runner=describe_only)
    assert provider_disabled.enable_billing_api is False
    assert provider_disabled.reconcile_usage() == []

    sample_summary = {
        "gross_cost_usd": 12.75,
        "credits_usd": -4.25,
        "net_cost_usd": 8.50,
        "row_count": 20,
        "currency": "USD",
    }

    provider_gross = GcpVmProvider(
        runner=describe_only,
        billing_bq_table="billing-proj.ds.export_v1",
        billing_fetcher=lambda: sample_summary,
    )
    events_gross = provider_gross.reconcile_usage()
    assert len(events_gross) == 1
    ev = events_gross[0]
    assert ev.pool == "gcp-cash"
    assert ev.provider == "gcp_vm"
    assert ev.sku == "billing_summary"
    assert ev.job_id is None
    assert ev.attempt is None
    assert ev.unit == "usd"
    assert ev.source == "reconciled"
    assert ev.units == pytest.approx(12.75)
    assert ev.extra["billing_source"] == "gcp_billing_bq"
    assert ev.extra["snapshot"] is True
    assert ev.extra["gross_cost_usd"] == pytest.approx(12.75)
    assert ev.extra["credits_usd"] == pytest.approx(-4.25)
    assert ev.extra["net_cost_usd"] == pytest.approx(8.50)
    assert ev.extra["currency"] == "USD"
    assert ev.extra["bq_table"] == "billing-proj.ds.export_v1"
    assert ev.extra["project"] == provider_gross.project

    provider_net = GcpVmProvider(
        runner=describe_only,
        billing_fetcher=lambda: sample_summary,
        billing_use_net_cost=True,
    )
    events_net = provider_net.reconcile_usage()
    assert len(events_net) == 1
    assert events_net[0].units == pytest.approx(8.50)

    provider_net_clamped = GcpVmProvider(
        runner=describe_only,
        billing_fetcher=lambda: {"gross_cost_usd": 2.0, "credits_usd": -5.0, "net_cost_usd": -3.0},
        billing_use_net_cost=True,
    )
    events_clamped = provider_net_clamped.reconcile_usage()
    assert len(events_clamped) == 1
    assert events_clamped[0].units == pytest.approx(0.0)

    def boom_fetcher() -> dict[str, object] | None:
        raise RuntimeError("bq billing error")

    provider_err = GcpVmProvider(runner=describe_only, billing_fetcher=boom_fetcher)
    assert provider_err.reconcile_usage() == []

    provider_explicit_off = GcpVmProvider(
        runner=describe_only,
        billing_fetcher=lambda: sample_summary,
        enable_billing_api=False,
    )
    assert provider_explicit_off.reconcile_usage() == []

    def bq_and_gcloud_runner(args: list[str], **kwargs) -> CommandResult:
        if args[0] == "gcloud":
            return CommandResult(0, stdout="TERMINATED\n")
        if args[0] == "bq":
            return CommandResult(
                0,
                stdout='[{"gross_cost_usd":"3.21","credits_usd":"-0.21","net_cost_usd":"3.00","row_count":"5","currency":"USD"}]',
            )
        raise AssertionError(f"Unexpected cmd: {args}")

    monkeypatch.setenv("GPUPIE_GCP_BILLING_BQ_TABLE", "billing-proj.ds.gcp_billing_export_v1")
    monkeypatch.setenv("GPUPIE_GCP_BILLING_SERVICE", "Compute Engine")
    monkeypatch.setenv("GPUPIE_GCP_BILLING_USE_NET", "true")
    provider_env = GcpVmProvider(runner=bq_and_gcloud_runner)
    assert provider_env.enable_billing_api is True
    assert provider_env.billing_use_net_cost is True
    events_env = provider_env.reconcile_usage()
    assert len(events_env) == 1
    assert events_env[0].units == pytest.approx(3.00)

    ledger = Ledger(db_path=tmp_path / "gcp_spend.db")
    ledger.upsert_pool(
        Pool(
            name="gcp-cash",
            provider="gcp_vm",
            unit="usd",
            granted=100.0,
            safety_cap_ratio=1.0,
            cash_equiv_rate=1.0,
            is_cash=True,
        )
    )
    ledger.record_usage(
        UsageEvent(
            pool="gcp-cash",
            provider="gcp_vm",
            sku="gcp-l4",
            job_id="job-gcp-1",
            attempt=1,
            units=1.42,
            unit="usd",
            source="metered",
        )
    )
    for reconciled_ev in events_gross:
        ledger.record_usage(reconciled_ev)

    gcp_pool = ledger.get_pool("gcp-cash")
    assert gcp_pool is not None
    assert gcp_pool.used_reconciled == pytest.approx(12.75)

    spend = ledger.summarize_spend(provider="gcp_vm")
    assert spend.actual_usd == pytest.approx(12.75)
    assert spend.est_usd == pytest.approx(1.42)
    assert spend.billing_source == "actual_api"
    assert spend.providers["gcp_vm"].actual_usd == pytest.approx(12.75)
    assert spend.providers["gcp_vm"].billing_source == "actual_api"
    assert spend.providers["gcp_vm"].pools["gcp-cash"].extra["billing_api_source"] == "gcp_billing_bq"
