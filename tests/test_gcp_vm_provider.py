from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from gpupie.models import (
    AttemptState,
    CodeRef,
    Cooldown,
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
    utc_now,
)
from gpupie.providers.gcp_vm import (
    AuthError,
    CommandResult,
    GcpVmProvider,
    InfraTransientError,
)


class FakeCommandRunner:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[list[str], str | None]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        cmd = list(args)
        self.calls.append((cmd, input_text))
        return self._handler(cmd, input_text)


def _make_cash_state(
    *,
    remaining_usd: float = 100.0,
    active_slots: int = 0,
    slot_limit: int = 1,
    circuit_broken: set[str] | None = None,
    cooldowns: dict[tuple[str, str], Cooldown] | None = None,
) -> QuotaState:
    return QuotaState(
        pools={
            "gcp-cash": Pool(
                name="gcp-cash",
                provider="gcp_vm",
                unit="usd",
                granted=remaining_usd,
                safety_cap_ratio=1.0,
                cash_equiv_rate=1.0,
                is_cash=True,
            )
        },
        slots={"gcp_vm": SlotState(provider="gcp_vm", active=active_slots, limit=slot_limit)},
        circuit_broken=circuit_broken or set(),
        cooldowns=cooldowns or {},
    )


def _make_spec(
    *,
    job_id: str = "job-gcp-1",
    gpu: Any = "l4",
    min_vram_gb: int = 16,
    gpus: int = 1,
    cpu: int = 4,
    mem_gb: int = 16,
    max_minutes: int = 60,
    checkpointable: bool = False,
    max_cash_usd: float = 5.0,
    code_uri: str = ".",
    extra: dict[str, Any] | None = None,
) -> JobSpec:
    return JobSpec(
        job_id=job_id,
        resources=ResourceReq(
            gpu=gpu,
            min_vram_gb=min_vram_gb,
            gpus=gpus,
            cpu=cpu,
            mem_gb=mem_gb,
        ),
        code=CodeRef(uri=code_uri),
        entry=["python3", "train.py", "--epochs", "1"],
        max_minutes=max_minutes,
        checkpointable=checkpointable,
        max_cash_usd=max_cash_usd,
        extra=extra or {},
    )


def test_protocol_capabilities_and_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUPIE_GCP_PROJECT", "proj-env")
    monkeypatch.setenv("GPUPIE_GCP_ZONE", "us-west1-b")
    monkeypatch.setenv("GPUPIE_GCP_INSTANCE", "vm-env")
    monkeypatch.setenv("GPUPIE_GCP_AUTO_STOP", "false")

    provider = GcpVmProvider()
    assert isinstance(provider, Provider)
    assert provider.name == "gcp_vm"
    assert provider.project == "proj-env"
    assert provider.zone == "us-west1-b"
    assert provider.instance == "vm-env"
    assert provider.auto_stop is False

    caps = provider.capabilities()
    assert caps.provider == "gcp_vm"
    assert caps.trust_class == "private"
    assert caps.max_slots == 1
    assert len(caps.skus) == 1
    sku = caps.skus[0]
    assert sku.sku == "gcp-l4"
    assert sku.gpu == "l4"
    assert sku.vram_gb == 24
    assert sku.gpus == 1
    assert sku.cpu_cores == 4.0
    assert sku.mem_gb == 16.0
    assert sku.units_per_hour == pytest.approx(0.71)
    assert sku.setup_sec == 75
    assert sku.max_runtime_minutes == 1440
    assert sku.extra["unit"] == "usd"
    assert sku.extra["preemptible"] is False


def test_quote_matching_and_rejections() -> None:
    provider = GcpVmProvider()
    state = _make_cash_state()

    ok_l4 = provider.quote(_make_spec(gpu="l4"), state)
    assert isinstance(ok_l4, Quote)
    assert ok_l4.provider == "gcp_vm"
    assert ok_l4.sku == "gcp-l4"
    assert ok_l4.vram_gb == 24
    assert ok_l4.est_cash_usd > 0.0

    ok_none = provider.quote(_make_spec(gpu="none", min_vram_gb=0), state)
    assert isinstance(ok_none, Quote)

    rej_gpu = provider.quote(_make_spec(gpu="h100"), state)
    assert isinstance(rej_gpu, Reject)
    assert rej_gpu.reason == RejectReason.UNSUPPORTED

    rej_gpus = provider.quote(_make_spec(gpus=2), state)
    assert isinstance(rej_gpus, Reject)
    assert rej_gpus.reason == RejectReason.UNSUPPORTED

    rej_vram = provider.quote(_make_spec(min_vram_gb=48), state)
    assert isinstance(rej_vram, Reject)
    assert rej_vram.reason == RejectReason.VRAM

    rej_cpu = provider.quote(_make_spec(cpu=8), state)
    assert isinstance(rej_cpu, Reject)
    assert rej_cpu.reason == RejectReason.INSUFFICIENT_CPU

    rej_mem = provider.quote(_make_spec(mem_gb=32), state)
    assert isinstance(rej_mem, Reject)
    assert rej_mem.reason == RejectReason.INSUFFICIENT_MEM

    rej_runtime = provider.quote(_make_spec(max_minutes=1200, checkpointable=False), state)
    assert isinstance(rej_runtime, Reject)
    assert rej_runtime.reason == RejectReason.RUNTIME_LIMIT

    rej_cash = provider.quote(_make_spec(max_cash_usd=0.10), state)
    assert isinstance(rej_cash, Reject)
    assert rej_cash.reason == RejectReason.CASH_CAP

    rej_slot = provider.quote(_make_spec(), _make_cash_state(active_slots=1, slot_limit=1))
    assert isinstance(rej_slot, Reject)
    assert rej_slot.reason == RejectReason.NO_SLOT

    rej_pool = provider.quote(_make_spec(), _make_cash_state(remaining_usd=0.05))
    assert isinstance(rej_pool, Reject)
    assert rej_pool.reason == RejectReason.POOL_EMPTY

    rej_cb = provider.quote(_make_spec(), _make_cash_state(circuit_broken={"gcp_vm"}))
    assert isinstance(rej_cb, Reject)
    assert rej_cb.reason == RejectReason.COOLDOWN

    rej_cd = provider.quote(
        _make_spec(),
        _make_cash_state(
            cooldowns={
                ("gcp_vm", "gcp-l4"): Cooldown(
                    provider="gcp_vm",
                    sku="gcp-l4",
                    until=utc_now() + timedelta(minutes=10),
                    reason="CAPACITY",
                )
            }
        ),
    )
    assert isinstance(rej_cd, Reject)
    assert rej_cd.reason == RejectReason.COOLDOWN


def test_happy_path_auto_start_poll_fetch_outputs_and_auto_stop_order(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "train.py").write_text("print('ok')\n", encoding="utf-8")
    dest_dir = tmp_path / "outputs"

    vm_status = {"value": "TERMINATED"}
    ssh_ready_attempts = {"count": 0}
    poll_count = {"count": 0}
    captured_payload: dict[str, Any] = {}
    stop_calls: list[list[str]] = []

    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout=f"{vm_status['value']}\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            vm_status["value"] = "RUNNING"
            return CommandResult(0, stdout="Started\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            vm_status["value"] = "TERMINATED"
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            assert "--tunnel-through-iap" in cmd
            remote_cmd = cmd[-1]
            if remote_cmd == "echo ready":
                ssh_ready_attempts["count"] += 1
                if ssh_ready_attempts["count"] == 1:
                    return CommandResult(255, stderr="Connection refused")
                return CommandResult(0, stdout="ready\n")
            if input_text is not None:
                captured_payload.update(json.loads(input_text))
                return CommandResult(0, stdout=json.dumps({"pid": 43210}))
            if "_REMOTE_POLL_PY" in remote_cmd or ".exit_code" in remote_cmd:
                poll_count["count"] += 1
                if poll_count["count"] == 1:
                    return CommandResult(
                        0,
                        stdout=json.dumps(
                            {
                                "exit_code": None,
                                "alive": True,
                                "pid": 43210,
                                "telemetry": {"gpu_util_avg": 72.5, "vram_peak_gb": 11.2, "cpu_util_avg": 45.0},
                                "log_tail": "epoch 1/2",
                            }
                        ),
                    )
                return CommandResult(
                    0,
                    stdout=json.dumps(
                        {
                            "exit_code": 0,
                            "alive": False,
                            "pid": 43210,
                            "telemetry": {"gpu_util_avg": 81.0, "vram_peak_gb": 14.5, "cpu_util_avg": 52.0},
                            "log_tail": "epoch 1/2\nepoch 2/2\ndone",
                        }
                    ),
                )
            if "tail -n" in remote_cmd:
                return CommandResult(0, stdout="epoch 1/2\n")
            if "fnmatch" in remote_cmd:
                files = {
                    "metrics.json": base64.b64encode(b'{"loss": 0.12}').decode("ascii"),
                    "sub/model.txt": base64.b64encode(b"weights").decode("ascii"),
                    "ignored.bin": base64.b64encode(b"skip").decode("ascii"),
                    "../escape.json": base64.b64encode(b"evil").decode("ascii"),
                    "/etc/passwd": base64.b64encode(b"evil").decode("ascii"),
                }
                return CommandResult(0, stdout=json.dumps(files))
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    sleeps: list[float] = []
    provider = GcpVmProvider(
        runner=runner,
        sleep_fn=sleeps.append,
        ssh_poll_interval_sec=0.01,
    )
    spec = _make_spec(
        code_uri=str(workspace),
        extra={
            "env": {"FOO": "bar baz"},
            "rclone_conf": "[gdrive]\ntype = drive\n",
            "pull_globs": ["*.json", "sub/*.txt"],
        },
    )

    handle = provider.launch(spec)
    assert vm_status["value"] == "RUNNING"
    assert ssh_ready_attempts["count"] == 2
    assert len(sleeps) == 1
    assert captured_payload["code_bundle_b64"]
    assert captured_payload["rclone_conf_b64"]
    assert "export FOO='bar baz'" in captured_payload["script_body"]
    assert ".gpupie_telemetry.json" in captured_payload["script_body"]
    assert ".exit_code" in captured_payload["script_body"]
    assert handle.extra["pid"] == 43210

    st1 = provider.poll(handle)
    assert st1.state == AttemptState.RUNNING
    assert st1.telemetry["gpu_util_avg"] == pytest.approx(72.5)
    assert stop_calls == []

    assert "epoch 1/2" in provider.logs(handle, tail=50)

    st2 = provider.poll(handle)
    assert st2.state == AttemptState.SUCCEEDED
    assert st2.exit_code == 0
    assert st2.telemetry == {"gpu_util_avg": 81.0, "vram_peak_gb": 14.5, "cpu_util_avg": 52.0}
    assert stop_calls == []
    assert vm_status["value"] == "RUNNING"

    assert provider.reap_orphans() == []
    assert stop_calls == []

    artifacts = provider.fetch_outputs(handle, str(dest_dir))
    assert artifacts == ["metrics.json", "sub/model.txt"]
    assert (dest_dir / "metrics.json").read_text(encoding="utf-8") == '{"loss": 0.12}'
    assert (dest_dir / "sub" / "model.txt").read_text(encoding="utf-8") == "weights"
    assert not (dest_dir / "ignored.bin").exists()
    assert not (tmp_path / "escape.json").exists()

    assert len(stop_calls) == 1
    assert vm_status["value"] == "TERMINATED"

    ssh_calls_before = len(runner.calls)
    cached_logs = provider.logs(handle, tail=2)
    assert cached_logs == "epoch 2/2\ndone"
    assert len(runner.calls) == ssh_calls_before


def test_fetch_outputs_still_auto_stops_vm_on_ssh_error(tmp_path: Path) -> None:
    stop_calls: list[list[str]] = []

    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout="RUNNING\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if input_text is not None:
                return CommandResult(0, stdout=json.dumps({"pid": 111}))
            if ".exit_code" in cmd[-1]:
                return CommandResult(
                    0,
                    stdout=json.dumps({"exit_code": 0, "alive": False, "pid": 111, "telemetry": {}, "log_tail": "ok"}),
                )
            if "fnmatch" in cmd[-1]:
                return CommandResult(255, stderr="ssh connection dropped")
        raise AssertionError(f"Unexpected command: {cmd}")

    provider = GcpVmProvider(runner=FakeCommandRunner(handler))
    handle = provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    st = provider.poll(handle)
    assert st.state == AttemptState.SUCCEEDED
    assert stop_calls == []

    with pytest.raises(InfraTransientError):
        provider.fetch_outputs(handle, str(tmp_path / "out"))
    assert len(stop_calls) == 1


def test_failure_poll_and_cancel_auto_stop_immediately() -> None:
    stop_calls: list[list[str]] = []
    kill_cmds: list[str] = []

    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout="RUNNING\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if input_text is not None:
                return CommandResult(0, stdout=json.dumps({"pid": 999}))
            if ".exit_code" in cmd[-1]:
                return CommandResult(
                    0,
                    stdout=json.dumps(
                        {
                            "exit_code": 1,
                            "alive": False,
                            "pid": 999,
                            "telemetry": {"cpu_util_avg": 12.0},
                            "log_tail": "Traceback: ValueError",
                        }
                    ),
                )
            if "kill -TERM" in cmd[-1]:
                kill_cmds.append(cmd[-1])
                return CommandResult(0, stdout="cancelled tail\n")
        raise AssertionError(f"Unexpected command: {cmd}")

    provider = GcpVmProvider(runner=FakeCommandRunner(handler))
    h_fail = provider.launch(_make_spec(job_id="job-fail", extra={"skip_code_bundle": True}))
    status = provider.poll(h_fail)
    assert status.state == AttemptState.FAILED
    assert status.exit_code == 1
    assert len(stop_calls) == 1
    assert provider.logs(h_fail) == "Traceback: ValueError"

    h_cancel = provider.launch(_make_spec(job_id="job-cancel", extra={"skip_code_bundle": True}))
    provider.cancel(h_cancel)
    assert len(kill_cmds) == 1
    assert "kill -TERM -999" in kill_cmds[0]
    assert len(stop_calls) == 2
    assert provider.logs(h_cancel) == "cancelled tail"


def test_reap_orphans_stops_idle_running_vm_and_preserves_active_job() -> None:
    vm_status = {"value": "RUNNING"}
    stop_calls: list[list[str]] = []

    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout=f"{vm_status['value']}\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            vm_status["value"] = "TERMINATED"
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"] and input_text is not None:
            return CommandResult(0, stdout=json.dumps({"pid": 555}))
        raise AssertionError(f"Unexpected command: {cmd}")

    provider = GcpVmProvider(runner=FakeCommandRunner(handler))
    reaped = provider.reap_orphans()
    assert reaped == ["my-gcp-project/us-central1-c/gpupie-l4"]
    assert len(stop_calls) == 1

    assert provider.reap_orphans() == []

    vm_status["value"] = "RUNNING"
    provider.launch(_make_spec(job_id="job-active", extra={"skip_code_bundle": True}))
    assert provider.reap_orphans() == []
    assert len(stop_calls) == 1


def test_reconcile_usage_healthy_auth_error_and_transient_error() -> None:
    provider_ok = GcpVmProvider(
        runner=lambda args, **_: CommandResult(0, stdout="TERMINATED\n"),
    )
    assert provider_ok.reconcile_usage() == []

    provider_auth = GcpVmProvider(
        runner=lambda args, **_: CommandResult(
            1,
            stderr="ERROR: (gcloud.compute.instances.describe) Reauthentication failed: invalid_grant",
        ),
    )
    with pytest.raises(AuthError) as auth_exc:
        provider_auth.reconcile_usage()
    assert auth_exc.value.failure_class == FailureClass.AUTH
    assert auth_exc.value.provider_signal.startswith("auth_")

    provider_transient = GcpVmProvider(
        runner=lambda args, **_: CommandResult(
            1,
            stderr="ERROR: (gcloud.compute.instances.describe) 503 Service Unavailable",
        ),
    )
    with pytest.raises(InfraTransientError) as transient_exc:
        provider_transient.reconcile_usage()
    assert transient_exc.value.failure_class == FailureClass.INFRA_TRANSIENT


def test_ssh_timeout_stops_started_vm_and_auto_stop_false_preserves_vm(tmp_path: Path) -> None:
    stop_calls: list[list[str]] = []
    now = {"t": 0.0}

    def fake_monotonic() -> float:
        return now["t"]

    def fake_sleep(sec: float) -> None:
        now["t"] += sec

    def timeout_handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout="TERMINATED\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            return CommandResult(0, stdout="Started\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            return CommandResult(255, stderr="Connection timed out")
        raise AssertionError(f"Unexpected command: {cmd}")

    provider_timeout = GcpVmProvider(
        runner=FakeCommandRunner(timeout_handler),
        ssh_ready_timeout_sec=4.0,
        ssh_poll_interval_sec=2.0,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_monotonic,
    )
    with pytest.raises(InfraTransientError):
        provider_timeout.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert len(stop_calls) == 1

    stop_calls.clear()

    def keep_running_handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout="RUNNING\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            stop_calls.append(cmd)
            return CommandResult(0, stdout="Stopped\n")
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if input_text is not None:
                return CommandResult(0, stdout=json.dumps({"pid": 777}))
            if ".exit_code" in cmd[-1]:
                return CommandResult(
                    0,
                    stdout=json.dumps({"exit_code": 0, "alive": False, "pid": 777, "telemetry": {}, "log_tail": "done"}),
                )
            if "fnmatch" in cmd[-1]:
                return CommandResult(0, stdout="{}")
        raise AssertionError(f"Unexpected command: {cmd}")

    provider_keep = GcpVmProvider(runner=FakeCommandRunner(keep_running_handler), auto_stop=False)
    h = provider_keep.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert provider_keep.poll(h).state == AttemptState.SUCCEEDED
    assert provider_keep.fetch_outputs(h, str(tmp_path / "out")) == []
    assert stop_calls == []

