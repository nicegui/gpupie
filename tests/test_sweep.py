from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from gpupie.cli import _load_spec_from_args, build_parser, main as cli_main
from gpupie.mcp_server import create_mcp_server
from gpupie.models import JobSpec, RunResult
from gpupie.providers.local import LocalProvider
from gpupie.runtime import build_runtime
from gpupie.sweep import (
    SweepItemResult,
    SweepResult,
    SweepRunner,
    SweepSpec,
    expand_variants,
    extract_metric,
    format_sweep_table,
    materialize_job_spec,
)


def test_expand_variants_matrix_variants_and_cartesian() -> None:
    assert expand_variants({}, []) == [{}]

    matrix_only = expand_variants({"seed": [1, 2], "lr": [0.01, 0.001]}, [])
    assert matrix_only == [
        {"lr": 0.01, "seed": 1},
        {"lr": 0.01, "seed": 2},
        {"lr": 0.001, "seed": 1},
        {"lr": 0.001, "seed": 2},
    ]

    variants_only = expand_variants({}, [{"model": "a"}, {"model": "b"}])
    assert variants_only == [{"model": "a"}, {"model": "b"}]

    both = expand_variants(
        {"seed": [10, 20]},
        [{"arch": "mlp"}, {"arch": "cnn"}],
    )
    assert both == [
        {"arch": "mlp", "seed": 10},
        {"arch": "mlp", "seed": 20},
        {"arch": "cnn", "seed": 10},
        {"arch": "cnn", "seed": 20},
    ]


def test_materialize_job_spec_preserves_python_braces_and_injects_env() -> None:
    base = JobSpec(
        entry=[
            sys.executable,
            "-c",
            'x = {lr} * {seed}; d = {"v": 1}; print(f"{x:.2f} {unknown}")',
        ],
        outputs_dest="/tmp/out-base",
        extra={"env": {"EXISTING": "yes"}},
    )
    variant = {"lr": 0.05, "seed": 3, "opt-name": "adamw"}
    spec = materialize_job_spec(base, variant, sweep_id="sweep-abc123", index=2)

    assert spec.job_id != base.job_id
    assert spec.job_id.startswith("job-")
    assert spec.entry[2] == 'x = 0.05 * 3; d = {"v": 1}; print(f"{x:.2f} {unknown}")'
    assert spec.outputs_dest == "/tmp/out-base/item-0002"
    assert spec.extra["sweep_id"] == "sweep-abc123"
    assert spec.extra["sweep_variant"] == variant
    assert spec.extra["env"]["EXISTING"] == "yes"
    assert spec.extra["env"]["SWEEP_ID"] == "sweep-abc123"
    assert spec.extra["env"]["SWEEP_INDEX"] == "2"
    assert spec.extra["env"]["SWEEP_PARAM_LR"] == "0.05"
    assert spec.extra["env"]["SWEEP_PARAM_SEED"] == "3"
    assert spec.extra["env"]["SWEEP_PARAM_OPT_NAME"] == "adamw"
    assert "SWEEP_ID" not in base.extra["env"]


def test_extract_metric_from_metrics_json_and_regex(tmp_path: Path) -> None:
    out_dir = tmp_path / "out-json"
    out_dir.mkdir()
    (out_dir / "metrics.json").write_text(
        json.dumps({"val_acc": 0.9125, "sharpe": 1.85}),
        encoding="utf-8",
    )

    res_json = RunResult(
        job_id="job-1",
        status="ok",
        outputs_uri=str(out_dir),
        log_tail="epoch=1 acc=0.50\nepoch=2 acc=0.80",
    )
    assert extract_metric(res_json, r"acc=([0-9.]+)", "val_acc") == 0.9125
    assert extract_metric(res_json, None, None) == 1.85

    res_log = RunResult(
        job_id="job-2",
        status="ok",
        log_tail="step=1 loss=0.95\nstep=2 loss=0.42",
    )
    assert extract_metric(res_log, r"loss=([0-9.]+)", None) == 0.42
    assert extract_metric(res_log, r"0\.42", None) == 0.42
    assert extract_metric(res_log, r"missing=([0-9.]+)", None) is None


def test_sweep_runner_six_variants_on_two_slots_without_no_slot(tmp_path: Path) -> None:
    local = LocalProvider(runs_root=tmp_path / "runs", max_slots=2)
    rt = build_runtime(
        db_path=tmp_path / "sweep.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[local],
    )
    script = (
        "import os, time; "
        "time.sleep(0.12); "
        "val = float(os.environ['SWEEP_PARAM_LR']) * int(os.environ['SWEEP_PARAM_SEED']); "
        'print(f"score={val:.4f}")'
    )
    sweep_spec = SweepSpec(
        name="slot-contention",
        base_spec=JobSpec(entry=[sys.executable, "-c", script]),
        matrix={"seed": [1, 2, 3], "lr": [1.0, 2.0]},
        max_concurrency=6,
        slot_wait_timeout_sec=30.0,
        slot_poll_interval_sec=0.05,
        metric_regex=r"score=([0-9.]+)",
    )
    result = SweepRunner(rt.runner).run(sweep_spec)

    assert result.total == 6
    assert result.succeeded == 6
    assert result.failed == 0
    assert [item.index for item in result.items] == [0, 1, 2, 3, 4, 5]
    assert all(item.status == "ok" for item in result.items)
    assert all(item.provider == "local" for item in result.items)
    assert [item.metric for item in result.items] == [1.0, 2.0, 3.0, 2.0, 4.0, 6.0]


def test_sweep_runner_fail_fast_stops_pending_items(tmp_path: Path) -> None:
    local = LocalProvider(runs_root=tmp_path / "runs", max_slots=1)
    rt = build_runtime(
        db_path=tmp_path / "failfast.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[local],
    )
    script = "import sys; seed = {seed}; sys.exit(1 if seed == 1 else 0)"
    sweep_spec = SweepSpec(
        name="fail-fast-check",
        base_spec=JobSpec(entry=[sys.executable, "-c", script]),
        matrix={"seed": [1, 2, 3, 4]},
        max_concurrency=1,
        fail_fast=True,
    )
    result = SweepRunner(rt.runner).run(sweep_spec)

    assert result.total == 4
    assert result.succeeded == 0
    assert result.failed == 4
    assert result.items[0].status == "failed"
    assert all(item.status == "cancelled" and item.error == "fail_fast" for item in result.items[1:])


def test_format_sweep_table_alignment_and_columns() -> None:
    res = SweepResult(
        sweep_id="sweep-1234567890ab",
        name="demo",
        total=2,
        succeeded=1,
        failed=1,
        elapsed_sec=1.25,
        total_cost_by_pool={"local-default": 0.0},
        items=[
            SweepItemResult(
                index=0,
                variant={"lr": 0.01, "seed": 1},
                job_id="job-a",
                status="ok",
                provider="local",
                sku="local-cpu",
                elapsed_sec=0.5,
                cost_units=0.0,
                gpu_util_avg=42.5,
                metric=0.91,
            ),
            SweepItemResult(
                index=1,
                variant={"lr": 0.01, "seed": 2},
                job_id="job-b",
                status="failed",
                provider="local",
                sku="local-cpu",
                elapsed_sec=0.2,
                cost_units=0.0,
                error="USER_ERROR",
            ),
        ],
    )
    table = format_sweep_table(res)
    lines = table.splitlines()
    assert len(lines) == 4
    for col in ("#", "variant", "status", "provider/sku", "elapsed", "gpu%", "metric", "cost"):
        assert col in lines[0]
    assert "lr=0.01,seed=1" in lines[2]
    assert "local/local-cpu" in lines[2]
    assert "42.5%" in lines[2]
    assert "0.91" in lines[2]
    assert "failed" in lines[3]


def test_cli_checkpoint_flags_on_entry_and_spec(tmp_path: Path) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--entry",
            f"{sys.executable} -c 'print(1)'",
            "--checkpoint-remote",
            "gdrive:ckpt/run1",
            "--checkpoint-interval",
            "45",
        ]
    )
    spec = _load_spec_from_args(args)
    assert spec.extra["checkpoint_remote"] == "gdrive:ckpt/run1"
    assert spec.extra["checkpoint_sync_interval_sec"] == 45

    spec_file = tmp_path / "job.yaml"
    spec_file.write_text(
        yaml.safe_dump({"entry": [sys.executable, "-c", "print(2)"]}),
        encoding="utf-8",
    )
    args_from_file = parser.parse_args(
        [
            "explain",
            "--spec",
            str(spec_file),
            "--checkpoint-remote",
            "s3:bucket/ckpt",
        ]
    )
    spec_from_file = _load_spec_from_args(args_from_file)
    assert spec_from_file.extra["checkpoint_remote"] == "s3:bucket/ckpt"
    assert spec_from_file.extra["checkpoint_sync_interval_sec"] == 120


def test_cli_sweep_param_table_and_sweep_file(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli_sweep.db"
    pools_yaml = Path(__file__).resolve().parents[1] / "pools.example.yaml"

    rc = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "sweep",
            "--entry",
            f"{sys.executable} -c 'print(\"val=\" + str({{seed}} * 10))'",
            "--param",
            "seed=1,2",
            "--param",
            "lr=0.1",
            "--max-concurrency",
            "2",
            "--metric-regex",
            r"val=([0-9.]+)",
            "--table",
        ]
    )
    assert rc == 0
    table_out = capsys.readouterr().out
    assert "provider/sku" in table_out
    assert "lr=0.1,seed=1" in table_out
    assert "lr=0.1,seed=2" in table_out
    assert "10" in table_out
    assert "20" in table_out

    sweep_file = tmp_path / "sweep.yaml"
    sweep_file.write_text(
        yaml.safe_dump(
            {
                "name": "yaml-sweep",
                "base_spec": {
                    "entry": [
                        sys.executable,
                        "-c",
                        "import json, os, pathlib; (pathlib.Path(os.environ['MAGPIE_OUT'])/'metrics.json').write_text(json.dumps({'acc': {seed} / 10.0}))",
                    ],
                },
                "matrix": {"seed": [5, 8]},
                "metric_key": "acc",
            }
        ),
        encoding="utf-8",
    )
    rc_file = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "sweep",
            "--sweep-file",
            str(sweep_file),
        ]
    )
    assert rc_file == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "yaml-sweep"
    assert payload["succeeded"] == 2
    assert [item["metric"] for item in payload["items"]] == [0.5, 0.8]


def test_mcp_gpu_sweep_tool(tmp_path: Path) -> None:
    rt = build_runtime(
        db_path=tmp_path / "mcp_sweep.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )
    server, tools = create_mcp_server(rt)
    assert server is not None

    payload = tools.gpu_sweep(
        {
            "name": "mcp-demo",
            "base_spec": {
                "entry": [
                    sys.executable,
                    "-c",
                    'x = {seed} * 2; print(f"metric={x:.1f}")',
                ],
            },
            "matrix": {"seed": [2, 3]},
            "metric_regex": r"metric=([0-9.]+)",
        }
    )
    assert payload["sweep_id"].startswith("sweep-")
    assert payload["name"] == "mcp-demo"
    assert payload["total"] == 2
    assert payload["succeeded"] == 2
    assert payload["failed"] == 0
    assert [item["metric"] for item in payload["items"]] == [4.0, 6.0]
