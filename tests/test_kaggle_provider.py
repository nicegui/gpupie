from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpupie.classifier import classify_failure
from gpupie.models import (
    AttemptState,
    CodeRef,
    FailureClass,
    JobSpec,
    Pool,
    Provider,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
    SlotState,
)
from gpupie.providers.kaggle import (
    KAGGLE_MAX_RUNTIME_MINUTES,
    KAGGLE_POOL_NAME,
    KAGGLE_SKU,
    CommandResult,
    CommandRunner,
    KaggleAuthError,
    KaggleProvider,
    parse_kaggle_status,
    resolve_kaggle_credentials,
)


class FakeKaggleRunner:
    def __init__(
        self,
        *,
        status_sequence: list[CommandResult] | None = None,
        push_result: CommandResult | None = None,
        delete_result: CommandResult | None = None,
        output_source_dir: Path | None = None,
        execute_runner_in: Path | None = None,
    ) -> None:
        self.status_sequence = list(status_sequence or [])
        self.push_result = push_result or CommandResult(returncode=0, stdout="Kernel version 1 successfully pushed.")
        self.delete_result = delete_result or CommandResult(returncode=0, stdout="Kernel deleted successfully")
        self.output_source_dir = output_source_dir
        self.execute_runner_in = execute_runner_in
        self.calls: list[list[str]] = []
        self.pushed_dirs: list[Path] = []
        self.envs: list[dict[str, str]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        cmd = list(args)
        self.calls.append(cmd)
        self.envs.append(dict(env or {}))

        if cmd[1:3] == ["kernels", "push"]:
            kernel_dir = Path(cmd[cmd.index("-p") + 1])
            self.pushed_dirs.append(kernel_dir)
            if self.push_result.returncode == 0 and self.execute_runner_in is not None:
                run_env = dict(os.environ)
                run_env["GPUP_KAGGLE_WORK_ROOT"] = str(self.execute_runner_in)
                proc = subprocess.run(
                    [sys.executable, str(kernel_dir / "runner.py")],
                    env=run_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 0, f"runner.py failed: {proc.stdout}\n{proc.stderr}"
                self.output_source_dir = self.execute_runner_in
            return self.push_result

        if cmd[1:3] == ["kernels", "status"]:
            if self.status_sequence:
                return self.status_sequence.pop(0)
            return CommandResult(returncode=0, stdout=f'{cmd[3]} has status "complete"')

        if cmd[1:3] == ["kernels", "output"]:
            dest_dir = Path(cmd[cmd.index("-p") + 1])
            dest_dir.mkdir(parents=True, exist_ok=True)
            if self.output_source_dir is not None and self.output_source_dir.exists():
                for name in ("magpie_log.txt", "magpie_rc.json"):
                    src_file = self.output_source_dir / name
                    if src_file.is_file():
                        shutil.copy2(src_file, dest_dir / name)
                src_out = self.output_source_dir / "magpie_out"
                if src_out.is_dir():
                    shutil.copytree(src_out, dest_dir / "magpie_out", symlinks=True, dirs_exist_ok=True)
            return CommandResult(returncode=0, stdout="Output files downloaded.")

        if cmd[1:3] == ["kernels", "delete"]:
            return self.delete_result

        raise AssertionError(f"Unexpected command: {cmd}")


def _make_pool(*, remaining_hours: float = 25.0) -> Pool:
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    return Pool(
        name=KAGGLE_POOL_NAME,
        provider="kaggle",
        unit="hour",
        granted=30.0,
        used_metered=max(0.0, 30.0 * 0.9 - remaining_hours),
        resets_at=now + timedelta(days=5),
        safety_cap_ratio=0.9,
        cash_equiv_rate=0.5,
        est_demand_per_day=2.0,
    )


def _make_state(*, pool: Pool | None = None, active_slots: int = 0, circuit_broken: bool = False) -> QuotaState:
    pools = {pool.name: pool} if pool is not None else {KAGGLE_POOL_NAME: _make_pool()}
    return QuotaState(
        pools=pools,
        slots={"kaggle": SlotState(provider="kaggle", active=active_slots, limit=2)},
        circuit_broken={"kaggle"} if circuit_broken else set(),
    )


def test_capabilities_and_protocol_conformance(tmp_path: Path) -> None:
    provider = KaggleProvider(kaggle_json_path=tmp_path / "missing.json", env={})
    assert isinstance(provider, Provider)
    assert isinstance(FakeKaggleRunner(), CommandRunner)

    caps = provider.capabilities()
    assert caps.provider == "kaggle"
    assert caps.trust_class == "private"
    assert caps.max_slots == 2
    assert caps.supports_checkpoint is True
    assert len(caps.skus) == 1

    sku = caps.skus[0]
    assert sku.sku == KAGGLE_SKU
    assert sku.pool == KAGGLE_POOL_NAME
    assert sku.gpu == "t4"
    assert sku.vram_gb == 16
    assert sku.gpus == 2
    assert sku.cpu_cores == 4.0
    assert sku.mem_gb == 29.0
    assert sku.max_runtime_minutes == KAGGLE_MAX_RUNTIME_MINUTES
    assert sku.units_per_hour == 1.0
    assert sku.setup_sec == 90
    assert sku.speed_factor == 0.7
    assert sku.extra["gpu_count"] == 2
    assert sku.extra["total_vram_gb"] == 32
    assert sku.extra["unit"] == "hour"
    assert "2x16GB" in sku.extra["note"]


def test_quote_accepts_t4_and_rejects_vram_and_runtime_limits(tmp_path: Path) -> None:
    provider = KaggleProvider(kaggle_json_path=tmp_path / "missing.json", env={})
    state = _make_state()
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    ok_spec = JobSpec(
        job_id="kaggle-ok",
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        max_minutes=120,
    )
    ok_quote = provider.quote(ok_spec, state, now=now)
    assert isinstance(ok_quote, Quote)
    assert ok_quote.provider == "kaggle"
    assert ok_quote.sku == KAGGLE_SKU
    assert ok_quote.vram_gb == 16
    assert ok_quote.est_start_sec == 90
    assert ok_quote.est_cost_units > 0

    vram_spec = JobSpec(
        job_id="kaggle-vram-24",
        entry=["python", "train.py"],
        resources=ResourceReq(gpu=None, min_vram_gb=24),
        max_minutes=60,
    )
    vram_reject = provider.quote(vram_spec, state, now=now)
    assert isinstance(vram_reject, Reject)
    assert vram_reject.reason == RejectReason.VRAM

    long_non_ckpt = JobSpec(
        job_id="kaggle-long",
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        max_minutes=700,
        checkpointable=False,
    )
    runtime_reject = provider.quote(long_non_ckpt, state, now=now)
    assert isinstance(runtime_reject, Reject)
    assert runtime_reject.reason == RejectReason.RUNTIME_LIMIT

    long_ckpt = long_non_ckpt.model_copy(update={"checkpointable": True})
    ckpt_quote = provider.quote(long_ckpt, state, now=now)
    assert isinstance(ckpt_quote, Quote)
    assert ckpt_quote.sku == KAGGLE_SKU

    too_long_ckpt = long_non_ckpt.model_copy(update={"checkpointable": True, "max_minutes": 721})
    hard_cap_reject = provider.quote(too_long_ckpt, state, now=now)
    assert isinstance(hard_cap_reject, Reject)
    assert hard_cap_reject.reason == RejectReason.RUNTIME_LIMIT

    slot_reject = provider.quote(ok_spec, _make_state(active_slots=2), now=now)
    assert isinstance(slot_reject, Reject)
    assert slot_reject.reason == RejectReason.NO_SLOT

    cb_reject = provider.quote(ok_spec, _make_state(circuit_broken=True), now=now)
    assert isinstance(cb_reject, Reject)
    assert cb_reject.reason == RejectReason.COOLDOWN

    cpu_reject = provider.quote(
        ok_spec.model_copy(update={"resources": ResourceReq(gpu="t4", min_vram_gb=16, cpu=8)}),
        state,
        now=now,
    )
    assert isinstance(cpu_reject, Reject)
    assert cpu_reject.reason == RejectReason.INSUFFICIENT_CPU

    mem_reject = provider.quote(
        ok_spec.model_copy(update={"resources": ResourceReq(gpu="t4", min_vram_gb=16, mem_gb=32)}),
        state,
        now=now,
    )
    assert isinstance(mem_reject, Reject)
    assert mem_reject.reason == RejectReason.INSUFFICIENT_MEM


def test_credential_resolution_sources_and_missing_auth_error(tmp_path: Path) -> None:
    missing_json = tmp_path / "nope.json"

    creds_env = resolve_kaggle_credentials(
        kaggle_json_path=missing_json,
        env={"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "secret-key"},
    )
    assert creds_env is not None
    assert creds_env.username == "alice"
    assert creds_env.key == "secret-key"
    assert creds_env.source == "env_key"

    creds_token = resolve_kaggle_credentials(
        kaggle_json_path=missing_json,
        env={"KAGGLE_API_TOKEN": "tok-123"},
        default_username="bob",
    )
    assert creds_token is not None
    assert creds_token.username == "bob"
    assert creds_token.api_token == "tok-123"
    assert creds_token.source == "env_token"

    kaggle_json = tmp_path / "kaggle.json"
    kaggle_json.write_text(json.dumps({"username": "carol", "key": "file-key"}), encoding="utf-8")
    creds_file = resolve_kaggle_credentials(kaggle_json_path=kaggle_json, env={})
    assert creds_file is not None
    assert creds_file.username == "carol"
    assert creds_file.key == "file-key"
    assert creds_file.source == "kaggle_json"

    assert resolve_kaggle_credentials(kaggle_json_path=missing_json, env={}) is None

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "main.py").write_text("print('hi')\n", encoding="utf-8")
    provider = KaggleProvider(
        kaggle_json_path=missing_json,
        runner=FakeKaggleRunner(),
        env={},
    )
    spec = JobSpec(job_id="no-auth", code=CodeRef(uri=str(code_dir)), entry=["python", "main.py"])
    with pytest.raises(KaggleAuthError) as exc_info:
        provider.launch(spec)
    assert exc_info.value.provider_signal == "auth_missing_credentials"
    assert classify_failure(None, "", exc_info.value.provider_signal) == FailureClass.AUTH


def test_full_lifecycle_launch_poll_logs_fetch_outputs(tmp_path: Path) -> None:
    code_dir = tmp_path / "project"
    code_dir.mkdir()
    (code_dir / "train.py").write_text(
        "\n".join(
            [
                "import json, os",
                "from pathlib import Path",
                "out = Path(os.environ['MAGPIE_OUT'])",
                "info = {",
                "    'in': os.environ['MAGPIE_IN'],",
                "    'out': os.environ['MAGPIE_OUT'],",
                "    'ckpt': os.environ['MAGPIE_CKPT'],",
                "    'job_id': os.environ['MAGPIE_JOB_ID'],",
                "    'attempt': os.environ['MAGPIE_ATTEMPT'],",
                "    'deadline': os.environ['MAGPIE_DEADLINE'],",
                "}",
                "(out / 'metrics.json').write_text(json.dumps(info), encoding='utf-8')",
                "(out / 'sub').mkdir(parents=True, exist_ok=True)",
                "(out / 'sub' / 'weights.txt').write_text('ok-weights', encoding='utf-8')",
                "print('epoch 1 done')",
                "print('epoch 2 done')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sim_working = tmp_path / "kaggle_working"
    runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=0, stdout='alice/gpupie-job has status "queued"'),
            CommandResult(returncode=0, stdout='alice/gpupie-job has status "running"'),
            CommandResult(returncode=0, stdout='alice/gpupie-job has status "complete"'),
        ],
        execute_runner_in=sim_working,
    )
    provider = KaggleProvider(
        runner=runner,
        work_root=tmp_path / "work",
        kaggle_json_path=tmp_path / "missing.json",
        env={"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "k-secret"},
    )
    spec = JobSpec(
        job_id="job-kaggle-e2e",
        code=CodeRef(uri=str(code_dir)),
        entry=[sys.executable, "train.py"],
        max_minutes=30,
    )

    handle = provider.launch(spec)
    assert handle.provider == "kaggle"
    assert handle.sku == KAGGLE_SKU
    assert handle.pool == KAGGLE_POOL_NAME
    assert handle.remote_id.startswith("alice/gpupie-")

    assert len(runner.pushed_dirs) == 1
    kernel_dir = runner.pushed_dirs[0]
    metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == handle.remote_id
    assert metadata["code_file"] == "runner.py"
    assert metadata["language"] == "python"
    assert metadata["kernel_type"] == "script"
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is True
    assert metadata["enable_internet"] is True

    runner_src = (kernel_dir / "runner.py").read_text(encoding="utf-8")
    for token in (
        "MAGPIE_IN",
        "MAGPIE_OUT",
        "MAGPIE_CKPT",
        "MAGPIE_JOB_ID",
        "MAGPIE_ATTEMPT",
        "MAGPIE_DEADLINE",
        "/kaggle/working",
        "magpie_out",
        "magpie_rc.json",
        "magpie_log.txt",
    ):
        assert token in runner_src

    st1 = provider.poll(handle)
    assert st1.state == AttemptState.RUNNING
    st2 = provider.poll(handle)
    assert st2.state == AttemptState.RUNNING
    st3 = provider.poll(handle)
    assert st3.state == AttemptState.SUCCEEDED
    assert st3.exit_code == 0

    log_tail = provider.logs(handle, tail=1)
    assert log_tail == "epoch 2 done"
    full_logs = provider.logs(handle, tail=200)
    assert "epoch 1 done" in full_logs
    assert "epoch 2 done" in full_logs

    dest_dir = tmp_path / "fetched"
    artifacts = provider.fetch_outputs(handle, str(dest_dir))
    assert artifacts == ["metrics.json", "sub/weights.txt"]
    metrics = json.loads((dest_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["job_id"] == "job-kaggle-e2e"
    assert metrics["attempt"] == "1"
    assert metrics["out"].endswith("magpie_out")
    assert int(metrics["deadline"]) > 0
    assert (dest_dir / "sub" / "weights.txt").read_text(encoding="utf-8") == "ok-weights"

    usage = provider.reconcile_usage()
    assert len(usage) == 1
    assert usage[0].pool == KAGGLE_POOL_NAME
    assert usage[0].unit == "hour"
    assert usage[0].units > 0
    assert provider.reconcile_usage() == []


def test_poll_error_cancel_and_quota_exhausted_signals(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "a.py").write_text("print('x')\n", encoding="utf-8")
    spec = JobSpec(job_id="status-cases", code=CodeRef(uri=str(code_dir)), entry=["python", "a.py"])
    env = {"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "secret"}

    quota_runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=1, stderr="429 Too Many Requests: Weekly GPU quota exceeded"),
        ]
    )
    p_quota = KaggleProvider(runner=quota_runner, work_root=tmp_path / "w1", env=env)
    h_quota = p_quota.launch(spec)
    st_quota = p_quota.poll(h_quota)
    assert st_quota.state == AttemptState.FAILED
    assert st_quota.provider_signal == "quota_exhausted"
    assert classify_failure(st_quota.exit_code, st_quota.message, st_quota.provider_signal) == FailureClass.QUOTA_EXHAUSTED

    err_runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=0, stdout='alice/slug has status "error"'),
        ]
    )
    p_err = KaggleProvider(runner=err_runner, work_root=tmp_path / "w2", env=env)
    h_err = p_err.launch(spec)
    st_err = p_err.poll(h_err)
    assert st_err.state == AttemptState.FAILED
    assert st_err.exit_code == 1

    cancel_runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=0, stdout='alice/slug has status "cancelAcknowledged"'),
        ]
    )
    p_cancel = KaggleProvider(runner=cancel_runner, work_root=tmp_path / "w3", env=env)
    h_cancel = p_cancel.launch(spec)
    st_cancel = p_cancel.poll(h_cancel)
    assert st_cancel.state == AttemptState.CANCELLED

    assert parse_kaggle_status("KernelWorkerStatus.COMPLETE") == "COMPLETE"
    assert parse_kaggle_status('{"status": "running"}') == "running"
    assert p_cancel.reap_orphans() == []


def test_fetch_outputs_blocks_symlinks_and_path_traversal(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "a.py").write_text("print('x')\n", encoding="utf-8")

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")

    out_src = tmp_path / "raw_out"
    (out_src / "magpie_out").mkdir(parents=True)
    (out_src / "magpie_out" / "safe.txt").write_text("safe", encoding="utf-8")
    (out_src / "magpie_out" / "escape.txt").symlink_to(secret_file)

    runner = FakeKaggleRunner(
        status_sequence=[CommandResult(returncode=0, stdout='alice/slug has status "complete"')],
        output_source_dir=out_src,
    )
    provider = KaggleProvider(
        runner=runner,
        work_root=tmp_path / "w",
        env={"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "secret"},
    )
    spec = JobSpec(job_id="traversal-check", code=CodeRef(uri=str(code_dir)), entry=["python", "a.py"])
    handle = provider.launch(spec)
    dest = tmp_path / "dest"
    artifacts = provider.fetch_outputs(handle, str(dest))
    assert artifacts == ["safe.txt"]
    assert (dest / "safe.txt").read_text(encoding="utf-8") == "safe"
    assert not (dest / "escape.txt").exists()


def test_launch_wires_dataset_model_kernel_sources_into_metadata(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "train.py").write_text("print('ok')\n", encoding="utf-8")

    runner = FakeKaggleRunner()
    provider = KaggleProvider(
        runner=runner,
        work_root=tmp_path / "work",
        kaggle_json_path=tmp_path / "missing.json",
        env={"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "k-secret"},
    )
    spec_with_sources = JobSpec(
        job_id="kaggle-sources",
        code=CodeRef(uri=str(code_dir)),
        entry=["python", "train.py"],
        extra={
            "dataset_sources": ["alice/dataset-a", "bob/dataset-b"],
            "model_sources": ["alice/model-v1/pytorch/default/1"],
            "kernel_sources": ["alice/upstream-kernel"],
        },
    )
    provider.launch(spec_with_sources)
    metadata = json.loads((runner.pushed_dirs[0] / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["dataset_sources"] == ["alice/dataset-a", "bob/dataset-b"]
    assert metadata["model_sources"] == ["alice/model-v1/pytorch/default/1"]
    assert metadata["kernel_sources"] == ["alice/upstream-kernel"]

    spec_default = JobSpec(
        job_id="kaggle-no-sources",
        code=CodeRef(uri=str(code_dir)),
        entry=["python", "train.py"],
    )
    provider.launch(spec_default)
    metadata_default = json.loads((runner.pushed_dirs[1] / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata_default["dataset_sources"] == []
    assert metadata_default["model_sources"] == []
    assert metadata_default["kernel_sources"] == []


def test_cancel_invokes_remote_delete_and_handles_errors_cleanly(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "train.py").write_text("print('ok')\n", encoding="utf-8")
    spec = JobSpec(job_id="kaggle-cancel", code=CodeRef(uri=str(code_dir)), entry=["python", "train.py"])
    env = {"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "k-secret"}

    ok_runner = FakeKaggleRunner()
    provider = KaggleProvider(runner=ok_runner, work_root=tmp_path / "w1", env=env)
    handle = provider.launch(spec)
    provider.cancel(handle)

    assert ["kaggle", "kernels", "delete", "-y", handle.remote_id] in ok_runner.calls
    status = provider.poll(handle)
    assert status.state == AttemptState.CANCELLED
    assert status.extra.get("cancel_status") == "deleted"

    unsupported_runner = FakeKaggleRunner(
        delete_result=CommandResult(returncode=2, stderr="kaggle kernels: error: invalid choice: 'delete'")
    )
    provider_err = KaggleProvider(runner=unsupported_runner, work_root=tmp_path / "w2", env=env)
    handle_err = provider_err.launch(spec)
    provider_err.cancel(handle_err)

    status_err = provider_err.poll(handle_err)
    assert status_err.state == AttemptState.CANCELLED
    assert status_err.extra.get("cancel_status") == "unsupported"
    assert "invalid choice" in status_err.extra.get("cancel_error", "")


def test_poll_separates_rate_limit_and_session_capacity_from_quota(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "a.py").write_text("print('x')\n", encoding="utf-8")
    spec = JobSpec(job_id="kaggle-signals", code=CodeRef(uri=str(code_dir)), entry=["python", "a.py"])
    env = {"KAGGLE_USERNAME": "alice", "KAGGLE_KEY": "secret"}

    rl_runner = FakeKaggleRunner(
        status_sequence=[CommandResult(returncode=1, stderr="429 Too Many Requests")]
    )
    p_rl = KaggleProvider(runner=rl_runner, work_root=tmp_path / "w1", env=env)
    h_rl = p_rl.launch(spec)
    st_rl = p_rl.poll(h_rl)
    assert st_rl.state == AttemptState.FAILED
    assert st_rl.provider_signal == "transient_kaggle_rate_limit"
    assert classify_failure(st_rl.exit_code, st_rl.message, st_rl.provider_signal) == FailureClass.INFRA_TRANSIENT
    assert "429 Too Many Requests" in p_rl.logs(h_rl)

    rl_backoff_runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=0, stdout='alice/gpupie-job has status "running"'),
            CommandResult(returncode=1, stderr="429 Too Many Requests"),
            CommandResult(returncode=0, stdout='alice/gpupie-job has status "complete"'),
        ]
    )
    p_backoff = KaggleProvider(
        runner=rl_backoff_runner,
        work_root=tmp_path / "w_backoff",
        env=env,
        poll_min_interval_sec=20.0,
    )
    h_backoff = p_backoff.launch(spec)
    assert p_backoff.poll(h_backoff).state == AttemptState.RUNNING
    with p_backoff._lock:
        p_backoff._runs[h_backoff.remote_id].last_poll_monotonic = 0.0
    st_429 = p_backoff.poll(h_backoff)
    assert st_429.state == AttemptState.RUNNING
    assert st_429.extra.get("kaggle_429_retry") == 1
    with p_backoff._lock:
        p_backoff._runs[h_backoff.remote_id].last_poll_monotonic = 0.0
    assert p_backoff.poll(h_backoff).state == AttemptState.SUCCEEDED

    cap_runner = FakeKaggleRunner(
        status_sequence=[
            CommandResult(returncode=1, stderr="Maximum number of active GPU sessions reached")
        ]
    )
    p_cap = KaggleProvider(runner=cap_runner, work_root=tmp_path / "w2", env=env)
    h_cap = p_cap.launch(spec)
    st_cap = p_cap.poll(h_cap)
    assert st_cap.state == AttemptState.FAILED
    assert st_cap.provider_signal == "capacity_kaggle"
    assert classify_failure(st_cap.exit_code, st_cap.message, st_cap.provider_signal) == FailureClass.CAPACITY
    assert "Maximum number of active GPU sessions" in p_cap.logs(h_cap)
