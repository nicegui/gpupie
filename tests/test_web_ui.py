from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from gpupie.cli import build_parser
from gpupie.runtime import build_runtime
from gpupie.web import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
POOLS_EXAMPLE = REPO_ROOT / "pools.example.yaml"


def _http_request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> tuple[int, str, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except HTTPError as exc:
        return exc.code, exc.headers.get("Content-Type", ""), exc.read()


@pytest.fixture()
def live_dashboard(tmp_path: Path):
    rt = build_runtime(
        db_path=tmp_path / "ledger.db",
        pools_yaml=POOLS_EXAMPLE,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    server = create_server(rt, host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", rt
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_dashboard_html_and_overview(live_dashboard) -> None:
    base_url, _ = live_dashboard

    status, content_type, body = _http_request(base_url, "/")
    assert status == 200
    assert "text/html" in content_type
    html = body.decode("utf-8")
    assert "gpupie" in html
    assert "/api/overview" in html
    assert "/api/smoke" in html
    assert "Smoke Check" in html

    status, content_type, body = _http_request(base_url, "/api/overview")
    assert status == 200
    assert "application/json" in content_type
    overview = json.loads(body.decode("utf-8"))
    assert set(overview["quota"]["pools"].keys()) >= {
        "local-default",
        "modal-free",
        "colab-cu",
        "kaggle-weekly",
        "hf-cash",
        "gcp-cash",
        "modelscope-free",
    }
    assert "local" in overview["quota"]["slots"]
    provider_names = {p["provider"] for p in overview["providers"]}
    assert provider_names == {"local", "modal", "colab", "kaggle", "hf_jobs", "gcp_vm", "modelscope"}
    assert isinstance(overview["jobs"], list)


def test_explain_l4_selects_modal_and_rejects_colab_disallowed(live_dashboard) -> None:
    base_url, _ = live_dashboard

    status, _, body = _http_request(
        base_url,
        "/api/explain",
        method="POST",
        payload={"gpu": "l4", "min_vram_gb": 24, "max_minutes": 30},
    )
    assert status == 200
    plan = json.loads(body.decode("utf-8"))
    assert plan["selected"] is not None
    assert plan["selected"]["provider"] == "modal"
    assert plan["selected"]["sku"] == "modal-l4"

    colab_l4_rejects = [
        r for r in plan["rejects"] if r["provider"] == "colab" and r["sku"] == "colab-l4"
    ]
    assert len(colab_l4_rejects) == 1
    assert colab_l4_rejects[0]["reason"] == "DISALLOWED"


def test_submit_local_python_job_completes_and_exposes_logs_and_overview(
    live_dashboard, tmp_path: Path
) -> None:
    base_url, _ = live_dashboard

    status, _, body = _http_request(
        base_url,
        "/api/submit",
        method="POST",
        payload={
            "gpu": "none",
            "min_vram_gb": 0,
            "allow": ["local"],
            "entry": [sys.executable, "-c", "print('hello-gpupie-ui')"],
            "cwd": str(tmp_path),
        },
    )
    assert status == 202
    submitted = json.loads(body.decode("utf-8"))
    job_id = submitted["job_id"]
    assert submitted["plan"]["selected"]["provider"] == "local"

    detail: dict[str, Any] | None = None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        code, _, raw = _http_request(base_url, f"/api/jobs/{job_id}")
        assert code == 200
        detail = json.loads(raw.decode("utf-8"))
        if detail["state"] in ("ok", "failed", "cancelled"):
            break
        time.sleep(0.05)

    assert detail is not None
    assert detail["state"] == "ok"
    assert detail["result"]["status"] == "ok"
    assert "hello-gpupie-ui" in detail["log_tail"]
    assert len(detail["attempts"]) == 1

    code, _, raw = _http_request(base_url, "/api/overview")
    assert code == 200
    overview = json.loads(raw.decode("utf-8"))
    matching = [j for j in overview["jobs"] if j["job_id"] == job_id]
    assert len(matching) == 1
    assert matching[0]["state"] == "ok"
    assert len(matching[0]["attempts"]) == 1


def test_reap_catches_provider_errors_and_cli_ui_flags(live_dashboard, monkeypatch) -> None:
    base_url, rt = live_dashboard
    modal_provider = rt.router.get_provider("modal")
    colab_provider = rt.router.get_provider("colab")
    assert modal_provider is not None
    assert colab_provider is not None

    def _boom() -> list[str]:
        raise RuntimeError("modal offline")

    monkeypatch.setattr(modal_provider, "reap_orphans", _boom)
    monkeypatch.setattr(colab_provider, "reap_orphans", lambda: ["colab-orphan-1"])

    status, _, body = _http_request(base_url, "/api/reap", method="POST")
    assert status == 200
    payload = json.loads(body.decode("utf-8"))
    assert "local" in payload["reaped"]
    assert payload["reaped"]["modal"] == []
    assert payload["reaped"]["colab"] == ["colab-orphan-1"]
    assert "modal offline" in payload["errors"]["modal"]

    cancel_status, _, cancel_body = _http_request(base_url, "/api/jobs/nonexistent/cancel", method="POST")
    assert cancel_status == 200
    assert json.loads(cancel_body.decode("utf-8")) == {"job_id": "nonexistent", "cancelled": False}

    parser = build_parser()
    args = parser.parse_args(["ui", "--host", "0.0.0.0", "--port", "8899", "--open"])
    assert args.command == "ui"
    assert args.host == "0.0.0.0"
    assert args.port == 8899
    assert args.open is True


def test_smoke_endpoint_and_cli_flags(live_dashboard, monkeypatch) -> None:
    base_url, rt = live_dashboard
    for name in ("modal", "colab", "kaggle", "hf_jobs", "gcp_vm", "modelscope"):
        provider = rt.router.get_provider(name)
        assert provider is not None
        monkeypatch.setattr(provider, "reconcile_usage", lambda: [])

    status, _, body = _http_request(base_url, "/api/smoke", method="POST", payload={"live": False})
    assert status == 200
    data = json.loads(body.decode("utf-8"))
    results = data["results"]
    assert [item["provider"] for item in results] == [
        "local",
        "modal",
        "colab",
        "kaggle",
        "hf_jobs",
        "gcp_vm",
        "modelscope",
    ]
    assert all(item["ok"] is True for item in results)
    assert all(item["mode"] == "probe" for item in results)

    kaggle = rt.router.get_provider("kaggle")
    assert kaggle is not None

    def _auth_fail() -> list[Any]:
        raise RuntimeError("401 unauthorized kaggle token")

    monkeypatch.setattr(kaggle, "reconcile_usage", _auth_fail)
    status_sub, _, body_sub = _http_request(
        base_url,
        "/api/smoke",
        method="POST",
        payload={"providers": ["local", "kaggle"], "live": False},
    )
    assert status_sub == 200
    sub_results = json.loads(body_sub.decode("utf-8"))["results"]
    assert len(sub_results) == 2
    assert sub_results[0]["provider"] == "local"
    assert sub_results[0]["ok"] is True
    assert sub_results[1]["provider"] == "kaggle"
    assert sub_results[1]["ok"] is False
    assert sub_results[1]["failure"] == "AUTH"

    parser = build_parser()
    smoke_args = parser.parse_args(["smoke", "--provider", "local", "--provider", "kaggle", "--live"])
    assert smoke_args.command == "smoke"
    assert smoke_args.providers == ["local", "kaggle"]
    assert smoke_args.live is True

    svc_args = parser.parse_args(["service", "status", "--host", "127.0.0.1", "--port", "7865"])
    assert svc_args.command == "service"
    assert svc_args.action == "status"
    assert svc_args.host == "127.0.0.1"
    assert svc_args.port == 7865
