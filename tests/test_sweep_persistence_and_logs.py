from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gpupie import cli as cli_mod
from gpupie.cli import main as cli_main
from gpupie.ledger import Ledger
from gpupie.models import JobSpec
from gpupie.providers.local import LocalProvider
from gpupie.runtime import build_runtime
from gpupie.sweep import SweepRunner, SweepSpec
from gpupie.web import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
POOLS_EXAMPLE = REPO_ROOT / "pools.example.yaml"


def _http_get(base_url: str, path: str) -> tuple[int, str, bytes]:
    req = Request(f"{base_url}{path}", method="GET")
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


def test_ledger_sweeps_crud_and_ordering(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "sweeps.db")
    assert ledger.get_sweep("sweep-missing") is None
    assert ledger.list_sweeps() == []

    spec_json = json.dumps({"sweep_id": "sweep-1", "name": "lr-grid"})
    initial_result = json.dumps({"sweep_id": "sweep-1", "total": 2, "succeeded": 0, "failed": 0, "items": []})
    ledger.upsert_sweep(
        sweep_id="sweep-1",
        name="lr-grid",
        status="running",
        total=2,
        succeeded=0,
        failed=0,
        spec_json=spec_json,
        result_json=initial_result,
    )

    first = ledger.get_sweep("sweep-1")
    assert first is not None
    assert first["status"] == "running"
    assert first["total"] == 2
    assert first["succeeded"] == 0
    assert first["failed"] == 0
    assert first["result"]["items"] == []
    created_at = first["created_at"]

    time.sleep(0.02)
    final_result = json.dumps(
        {
            "sweep_id": "sweep-1",
            "total": 2,
            "succeeded": 2,
            "failed": 0,
            "items": [{"index": 0, "status": "ok", "metric": 0.91}],
        }
    )
    ledger.upsert_sweep(
        sweep_id="sweep-1",
        name="lr-grid",
        status="ok",
        total=2,
        succeeded=2,
        failed=0,
        spec_json=spec_json,
        result_json=final_result,
    )

    updated = ledger.get_sweep("sweep-1")
    assert updated is not None
    assert updated["status"] == "ok"
    assert updated["succeeded"] == 2
    assert updated["created_at"] == created_at
    assert updated["updated_at"] >= created_at
    assert updated["result"]["items"][0]["metric"] == 0.91

    time.sleep(0.02)
    ledger.upsert_sweep(
        sweep_id="sweep-2",
        name="seed-grid",
        status="failed",
        total=1,
        succeeded=0,
        failed=1,
        spec_json=json.dumps({"sweep_id": "sweep-2", "name": "seed-grid"}),
        result_json=json.dumps({"sweep_id": "sweep-2", "total": 1, "succeeded": 0, "failed": 1, "items": []}),
    )

    listed = ledger.list_sweeps(limit=10)
    assert [row["sweep_id"] for row in listed] == ["sweep-2", "sweep-1"]


def test_sweep_runner_persists_and_cli_list_status(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "sweep-cli.db"
    local = LocalProvider(runs_root=tmp_path / "runs", max_slots=2)
    rt = build_runtime(
        db_path=db_path,
        pools_yaml=POOLS_EXAMPLE,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[local],
    )

    script = 'import os; v = float(os.environ["SWEEP_PARAM_LR"]) * 100; print(f"metric={v:.2f}")'
    spec = SweepSpec(
        sweep_id="sweep-persist-ok",
        name="lr-sweep",
        base_spec=JobSpec(entry=[sys.executable, "-c", script]),
        matrix={"lr": [0.01, 0.02]},
        max_concurrency=2,
        metric_regex=r"metric=([0-9.]+)",
    )
    result = SweepRunner(rt.runner).run(spec)
    assert result.succeeded == 2
    assert result.failed == 0

    stored = rt.ledger.get_sweep("sweep-persist-ok")
    assert stored is not None
    assert stored["status"] == "ok"
    assert stored["total"] == 2
    assert stored["succeeded"] == 2
    assert stored["failed"] == 0
    assert len(stored["result"]["items"]) == 2

    rc_list = cli_main(["--db", str(db_path), "sweep", "--list"])
    assert rc_list == 0
    list_payload = json.loads(capsys.readouterr().out)
    assert any(s["sweep_id"] == "sweep-persist-ok" for s in list_payload["sweeps"])

    rc_list_tbl = cli_main(["--db", str(db_path), "sweep", "--list", "--table"])
    assert rc_list_tbl == 0
    list_table = capsys.readouterr().out
    assert "sweep-persist-ok" in list_table
    assert "2/2" in list_table

    rc_status = cli_main(["--db", str(db_path), "sweep", "--status", "sweep-persist-ok"])
    assert rc_status == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["sweep_id"] == "sweep-persist-ok"
    assert status_payload["status"] == "ok"

    rc_status_tbl = cli_main(["--db", str(db_path), "sweep", "--status", "sweep-persist-ok", "--table"])
    assert rc_status_tbl == 0
    status_table = capsys.readouterr().out
    assert "lr=0.01" in status_table
    assert "lr=0.02" in status_table
    assert "provider/sku" in status_table

    rc_missing = cli_main(["--db", str(db_path), "sweep", "--status", "sweep-does-not-exist"])
    assert rc_missing == 1
    missing_payload = json.loads(capsys.readouterr().out)
    assert missing_payload["found"] is False


def test_web_sweeps_endpoints_and_overview(tmp_path: Path) -> None:
    local = LocalProvider(runs_root=tmp_path / "runs", max_slots=2)
    rt = build_runtime(
        db_path=tmp_path / "web-sweeps.db",
        pools_yaml=POOLS_EXAMPLE,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[local],
    )
    spec = SweepSpec(
        sweep_id="sweep-web-1",
        name="web-check",
        base_spec=JobSpec(entry=[sys.executable, "-c", 'print("score=0.875")']),
        matrix={"seed": [1, 2]},
        max_concurrency=2,
        metric_regex=r"score=([0-9.]+)",
    )
    SweepRunner(rt.runner).run(spec)

    server = create_server(rt, host="127.0.0.1", port=0, enable_scheduler=False)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    base_url = f"http://{host}:{port}"
    try:
        code, _, raw = _http_get(base_url, "/api/overview")
        assert code == 200
        overview = json.loads(raw.decode("utf-8"))
        assert "sweeps" in overview
        assert len(overview["sweeps"]) == 1
        assert overview["sweeps"][0]["sweep_id"] == "sweep-web-1"

        code, _, raw = _http_get(base_url, "/api/sweeps")
        assert code == 200
        sweeps_resp = json.loads(raw.decode("utf-8"))
        assert len(sweeps_resp["sweeps"]) == 1
        assert sweeps_resp["sweeps"][0]["status"] == "ok"

        code, _, raw = _http_get(base_url, "/api/sweeps/sweep-web-1")
        assert code == 200
        detail = json.loads(raw.decode("utf-8"))
        assert detail["sweep_id"] == "sweep-web-1"
        assert detail["succeeded"] == 2
        assert len(detail["result"]["items"]) == 2
        assert detail["result"]["items"][0]["metric"] == 0.875

        code, _, _ = _http_get(base_url, "/api/sweeps/sweep-unknown")
        assert code == 404

        code, _, html_raw = _http_get(base_url, "/")
        assert code == 200
        html = html_raw.decode("utf-8")
        assert "sweeps-tbody" in html
        assert "/api/sweeps/" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_cli_logs_follow_streams_incrementally_without_duplicates(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    db_path = tmp_path / "follow.db"
    local = LocalProvider(runs_root=tmp_path / "runs", max_slots=2)
    rt = build_runtime(
        db_path=db_path,
        pools_yaml=POOLS_EXAMPLE,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[local],
    )

    script = (
        "import sys, time\n"
        "for i in range(1, 5):\n"
        "    print(f'stream-line-{i}', flush=True)\n"
        "    time.sleep(0.08)\n"
    )
    job_spec = JobSpec(entry=[sys.executable, "-u", "-c", script], allow=["local"])
    job_id, _ = rt.runner.submit_async(job_spec)

    monkeypatch.setattr(cli_mod, "build_runtime", lambda **kwargs: rt)

    rc = cli_main(["--db", str(db_path), "logs", job_id, "--follow", "--interval", "0.05"])
    assert rc == 0

    out_lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip()]
    expected = ["stream-line-1", "stream-line-2", "stream-line-3", "stream-line-4"]
    assert out_lines == expected
