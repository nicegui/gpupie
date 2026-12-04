from __future__ import annotations

import json
import sys
from pathlib import Path

from gpupie.cli import main as cli_main
from gpupie.mcp_server import create_mcp_server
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
