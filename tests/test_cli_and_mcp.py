from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from gpupie.cli import main as cli_main
from gpupie.mcp_server import create_mcp_server
from gpupie.models import JobSpec, Reject, RejectReason, ResourceReq
from gpupie.providers import LocalProvider
from gpupie.router import _build_recommended_action
from gpupie.runtime import build_runtime


def test_cli_explain_quota_and_run_smoke(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli.db"
    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"

    rc_quota = cli_main(["--db", str(db_path), "--pools", str(pools_yaml), "quota"])
    assert rc_quota == 0
    quota_out = json.loads(capsys.readouterr().out)
    assert "local-default" in quota_out["pools"]
    assert "modal-free" in quota_out["pools"]

    rc_explain = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "explain",
            "--entry",
            f"{sys.executable} -c 'print(42)'",
        ]
    )
    assert rc_explain == 0
    explain_out = json.loads(capsys.readouterr().out)
    assert explain_out["selected"]["provider"] == "local"
    assert "recommended_action" not in explain_out["extra"]

    out_dest = tmp_path / "cli-out"
    rc_run = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "run",
            "--entry",
            f"{sys.executable} -c \"import os, pathlib; (pathlib.Path(os.environ['MAGPIE_OUT'])/'ok.txt').write_text('yes'); print('cli-ok')\"",
            "--outputs-dest",
            str(out_dest),
        ]
    )
    assert rc_run == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "ok"
    assert "ok.txt" in run_out["artifacts"]
    assert (out_dest / "COMMITTED").exists()

    job_id = run_out["job_id"]
    rc_status = cli_main(["--db", str(db_path), "status", job_id])
    assert rc_status == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["state"] == "ok"

    rc_logs = cli_main(["--db", str(db_path), "logs", job_id, "--tail", "50"])
    assert rc_logs == 0
    assert "cli-ok" in capsys.readouterr().out


def test_cli_explain_table(tmp_path: Path, capsys, monkeypatch) -> None:
    rt = build_runtime(
        db_path=tmp_path / "table.db",
        providers=[LocalProvider(runs_root=tmp_path / "runs", auto_detect=False, cpu_cores=4, mem_gb=16)],
    )
    monkeypatch.setattr("gpupie.cli.build_runtime", lambda **kwargs: rt)

    assert cli_main(["explain", "--entry", "python train.py", "--table"]) == 0
    output = capsys.readouterr().out
    assert "Selected: provider=local" in output
    assert "Quotes" in output
    assert "local-cpu" in output
    assert "local-default" in output
    for column in ("vram_gb", "shadow_usd", "est_cash", "start_s", "run_s", "score"):
        assert column in output
    assert "Recommended Action" not in output


@pytest.mark.parametrize("cpu,allow", [(8, ["local"]), (999, None)])
def test_explain_no_selection_recommendation(tmp_path: Path, capsys, monkeypatch, cpu, allow) -> None:
    rt = build_runtime(
        db_path=tmp_path / "rejected.db",
        providers=[LocalProvider(runs_root=tmp_path / "runs", auto_detect=False, cpu_cores=4, mem_gb=16)],
    )
    monkeypatch.setattr("gpupie.cli.build_runtime", lambda **kwargs: rt)
    args = ["explain", "--entry", "python train.py", "--cpu", str(cpu)]
    if allow is not None:
        args.extend(["--allow", *allow])

    assert cli_main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["selected"] is None
    action = payload["extra"]["recommended_action"]
    assert action["summary"]
    assert action["top_reasons"] == ["INSUFFICIENT_CPU"]
    assert action["suggestions"]
    assert "--cpu 4" in action["suggestions"][0]["detail"]
    assert all(set(item) == {"kind", "detail", "flag_hint"} for item in action["suggestions"])

    assert cli_main([*args, "--table"]) == 0
    output = capsys.readouterr().out
    assert "Selected: none" in output
    assert "Rejects" in output
    assert "INSUFFICIENT_CPU" in output
    assert "Recommended Action" in output
    assert action["summary"] in output
    assert "--cpu" in output

    _, tools = create_mcp_server(rt)
    explained = tools.gpu_explain({
        "entry": ["python", "train.py"], "resources": {"cpu": cpu}, "allow": allow,
    })
    assert explained["selected"] is None
    assert explained["extra"]["recommended_action"] == action


@pytest.mark.parametrize("reason,flag", [
    (RejectReason.INSUFFICIENT_CPU, "--cpu"),
    (RejectReason.INSUFFICIENT_MEM, "--mem-gb"),
    (RejectReason.DISALLOWED, "--allow"),
    (RejectReason.VRAM, "--min-vram-gb"),
    (RejectReason.UNSUPPORTED, "--gpu"),
    (RejectReason.TRUST, "--trust-class any"),
    (RejectReason.POOL_EMPTY, "gpm quota"),
    (RejectReason.CASH_CAP, "--max-cash-usd"),
    (RejectReason.COOLDOWN, "gpm reap"),
    (RejectReason.NO_SLOT, "gpm quota"),
    (RejectReason.RUNTIME_LIMIT, "--max-minutes"),
])
def test_recommended_action_suggestions(reason: RejectReason, flag: str) -> None:
    spec = JobSpec(entry=["python"], allow=["local"])
    action = _build_recommended_action(spec, [Reject(provider="kaggle", reason=reason)])
    assert action is not None
    assert action["top_reasons"] == [reason.value]
    assert flag in action["suggestions"][0]["flag_hint"]
    assert "No provider selected" in action["summary"]
    if reason == RejectReason.DISALLOWED:
        assert "kaggle" in action["suggestions"][0]["detail"]


def test_recommended_action_order_and_empty_rejects() -> None:
    spec = JobSpec(entry=["python"], resources=ResourceReq(cpu=8), allow=["local"])
    assert _build_recommended_action(spec, []) is None
    rejects = [
        Reject(provider="local", reason=RejectReason.INSUFFICIENT_CPU),
        Reject(provider="kaggle", reason=RejectReason.DISALLOWED),
        Reject(provider="gcp_vm", reason=RejectReason.DISALLOWED),
        Reject(provider="local", reason=RejectReason.INSUFFICIENT_CPU),
    ]
    action = _build_recommended_action(spec, rejects)
    assert action is not None
    assert action["top_reasons"] == ["INSUFFICIENT_CPU", "DISALLOWED"]
    assert len(action["suggestions"]) == 2
    assert "--allow" in action["suggestions"][0]["detail"]
    assert "kaggle, gcp_vm" in action["suggestions"][1]["detail"]
    assert _build_recommended_action(spec, rejects) == action


def test_mcp_tool_handlers_and_registration(tmp_path: Path) -> None:
    rt = build_runtime(
        db_path=tmp_path / "mcp.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    server, tools = create_mcp_server(rt)
    assert server is not None

    quota = tools.gpu_quota()
    assert "local-default" in quota["pools"]

    spec_dict = {
        "entry": [
            sys.executable,
            "-c",
            "import os, pathlib; (pathlib.Path(os.environ['MAGPIE_OUT'])/'a.txt').write_text('mcp'); print('mcp-hello')",
        ],
    }
    explained = tools.gpu_explain(spec_dict)
    assert explained["selected"]["provider"] == "local"

    submitted = tools.gpu_submit(spec_dict)
    job_id = submitted["job_id"]
    assert job_id.startswith("job-")

    waited = tools.gpu_wait(job_id, max_sec=999.0)
    assert waited["waited_cap_sec"] == 120.0
    assert waited["state"] == "ok"

    status = tools.gpu_status(job_id)
    assert status["state"] == "ok"

    logs = tools.gpu_logs(job_id, tail=20)
    assert "mcp-hello" in logs["logs"]

    artifacts = tools.gpu_artifacts(job_id)
    assert artifacts["committed"] is True
    assert "a.txt" in artifacts["artifacts"]

    cancel_done = tools.gpu_cancel(job_id)
    assert cancel_done["cancelled"] is False
