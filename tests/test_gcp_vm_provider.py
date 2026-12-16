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
    GCP_VM_US_L4_ZONES,
    GcpVmProvider,
    GcpVmProviderError,
    InfraTransientError,
    _parse_candidate_zones,
    _resolve_provisioning_model,
    is_stockout_error,
    parse_zones_available,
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


def test_reap_orphans_stops_idle_running_vm_and_preserves_active_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GPUPIE_GCP_ZONE", raising=False)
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


def _instance_list(
    zone: str = "us-west1-a", status: str = "RUNNING", model: str = "STANDARD"
) -> CommandResult:
    return CommandResult(
        0,
        stdout=json.dumps([
            {
                "name": "gpupie-l4",
                "zone": f"https://www.googleapis.com/compute/v1/projects/my-gcp-project/zones/{zone}",
                "status": status,
                "scheduling": {"provisioningModel": model},
            }
        ]),
    )


def _command_zone(cmd: list[str]) -> str:
    if "--zone" in cmd:
        return cmd[cmd.index("--zone") + 1]
    return next(arg.split("=", 1)[1] for arg in cmd if arg.startswith("--zone="))


@pytest.mark.parametrize("status", ["RUNNING", "TERMINATED", "STAGING"])
def test_roaming_discovers_existing_vm_and_keeps_run_zone(status: str) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            assert cmd[4:] == ["--project=my-gcp-project", "--filter=name=gpupie-l4", "--format=json"]
            return _instance_list(status=status)
        assert _command_zone(cmd) == "us-west1-a"
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            assert status == "TERMINATED"
            return CommandResult(0)
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            return CommandResult(0)
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if cmd[-1] == "echo ready":
                assert status != "RUNNING"
                return CommandResult(0, stdout="ready")
            if input_text is not None:
                return CommandResult(0, stdout='{"pid": 123}')
            if "kill -TERM" in cmd[-1]:
                return CommandResult(0, stdout="cancelled")
            if "tail -n" in cmd[-1]:
                return CommandResult(0, stdout="running")
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(runner=runner, enable_roaming=True, project="my-gcp-project")
    handle = provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert provider.zone == handle.extra["zone"] == "us-west1-a"
    assert provider._runs[handle.remote_id].zone == "us-west1-a"
    provider.zone = "us-central1-b"
    handle.extra["zone"] = "us-east1-b"
    assert provider.logs(handle) == "running"
    provider.cancel(handle)
    assert sum(cmd[3] == "start" for cmd, _ in runner.calls) == (status == "TERMINATED")
    assert runner.calls[-1][0][3] == "stop"


def test_roaming_stockout_hint_create_poll_fetch_and_stop(tmp_path: Path) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return _instance_list("us-central1-b", "TERMINATED")
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            assert _command_zone(cmd) == "us-central1-b"
            return CommandResult(1, stdout='zonesAvailable: ["us-east1-b"]', stderr="ZONE_RESOURCE_POOL_EXHAUSTED")
        if cmd[:4] == ["gcloud", "compute", "instances", "delete"]:
            assert _command_zone(cmd) == "us-central1-b"
            assert "--project=my-gcp-project" in cmd
            assert "--quiet" in cmd
            return CommandResult(0)
        assert _command_zone(cmd) == "us-east1-b"
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            assert set(cmd[5:]) == {
                "--project=my-gcp-project",
                "--zone=us-east1-b",
                "--source-snapshot=gpupie-l4-base-snap",
                "--machine-type=g2-standard-4",
                "--accelerator=type=nvidia-l4,count=1",
                "--maintenance-policy=TERMINATE",
                "--provisioning-model=STANDARD",
                "--boot-disk-type=pd-balanced",
                "--boot-disk-size=100GB",
                "--scopes=https://www.googleapis.com/auth/cloud-platform",
                "--quiet",
            }
            return CommandResult(0)
        if cmd[:4] == ["gcloud", "compute", "instances", "stop"]:
            return CommandResult(0)
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if cmd[-1] == "echo ready":
                return CommandResult(0, stdout="ready")
            if input_text is not None:
                return CommandResult(0, stdout='{"pid": 123}')
            if ".exit_code" in cmd[-1]:
                return CommandResult(0, stdout='{"exit_code": 0, "alive": false, "log_tail": "done"}')
            if "fnmatch" in cmd[-1]:
                return CommandResult(0, stdout=json.dumps({"result.txt": base64.b64encode(b"result").decode()}))
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(
        runner=runner,
        enable_roaming=True,
        project="my-gcp-project",
        zone="us-central1-b",
        candidate_zones=["us-west1-a", "us-central1-b", "us-east1-b"],
    )
    handle = provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert provider.zone == handle.extra["zone"] == "us-east1-b"
    assert [cmd[3] for cmd, _ in runner.calls[:4]] == ["list", "start", "delete", "create"]
    provider.zone = "us-west1-a"
    assert provider.poll(handle).state == AttemptState.SUCCEEDED
    assert provider.logs(handle) == "done"
    assert not any(cmd[3] == "stop" for cmd, _ in runner.calls)
    assert provider.fetch_outputs(handle, str(tmp_path)) == ["result.txt"]
    assert (tmp_path / "result.txt").read_text() == "result"
    assert runner.calls[-1][0][3] == "stop"


@pytest.mark.parametrize("model,existing_model", [("SPOT", None), ("STANDARD", "SPOT")])
def test_roaming_provisioning_model_and_mismatch(model: str, existing_model: str | None) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return _instance_list(model=existing_model) if existing_model else CommandResult(0, stdout="[]")
        assert _command_zone(cmd) == "us-west1-a"
        if cmd[:4] == ["gcloud", "compute", "instances", "delete"]:
            assert existing_model == "SPOT"
            return CommandResult(0)
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            assert f"--provisioning-model={model}" in cmd
            assert ("--instance-termination-action=STOP" in cmd) == (model == "SPOT")
            return CommandResult(0)
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            return CommandResult(0, stdout="ready" if input_text is None else '{"pid": 123}')
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(
        runner=runner,
        enable_roaming=True,
        zone="us-west1-a",
        candidate_zones=["us-west1-a"],
        provisioning_model=model,
    )
    provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    actions = [cmd[3] for cmd, _ in runner.calls if cmd[2] == "instances"]
    assert actions == (["list", "delete", "create"] if existing_model else ["list", "create"])


def test_roaming_exhausts_candidate_zones_and_reorders_create_hints() -> None:
    candidates = ["us-west1-a", "us-west1-b", "us-east1-b"]

    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return CommandResult(0, stdout="[]")
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            return CommandResult(
                1,
                stderr="L4 currently unavailable in the zone. zonesAvailable: [us-east1-b, us-west1-a]",
            )
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(
        runner=runner, enable_roaming=True, zone=candidates[0], candidate_zones=candidates
    )
    with pytest.raises(GcpVmProviderError, match="3 zones tried") as exc:
        provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert exc.value.failure_class == FailureClass.CAPACITY
    assert exc.value.provider_signal == "capacity_gcp_vm"
    assert [_command_zone(cmd) for cmd, _ in runner.calls[1:]] == [
        "us-west1-a", "us-east1-b", "us-west1-b"
    ]


@pytest.mark.parametrize("marker", ["already exists", "failed to start", "broken", "partially"])
@pytest.mark.parametrize("stockout", [True, False])
def test_roaming_cleans_partial_create_and_stops_on_noncapacity_error(marker: str, stockout: bool) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[3] == "list":
            return CommandResult(0, stdout="[]")
        if cmd[3] == "create":
            return CommandResult(1, stdout=marker, stderr="stockout" if stockout else "quota exceeded")
        if cmd[3] == "delete":
            return CommandResult(0)
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(
        runner=runner, enable_roaming=True, candidate_zones=["us-west1-a", "us-east1-b"]
    )
    with pytest.raises(GcpVmProviderError) as exc:
        provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    expected = FailureClass.CAPACITY if stockout else FailureClass.QUOTA_EXHAUSTED
    assert exc.value.failure_class == expected
    assert [cmd[3] for cmd, _ in runner.calls] == ["list"] + ["create", "delete"] * (2 if stockout else 1)
    for create, delete in zip(runner.calls[1::2], runner.calls[2::2]):
        assert _command_zone(create[0]) == _command_zone(delete[0])


@pytest.mark.parametrize("operation", ["reap_orphans", "reconcile_usage"])
@pytest.mark.parametrize("discovery", ["running", "absent", "unknown"])
def test_roaming_maintenance_discovers_active_zone(operation: str, discovery: str) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[3] == "list":
            if discovery == "absent":
                return CommandResult(0, stdout="[]")
            if discovery == "unknown":
                return CommandResult(1, stderr="503 unavailable")
            return _instance_list()
        assert _command_zone(cmd) == ("us-west1-a" if discovery == "running" else "us-central1-b")
        if cmd[3] == "describe":
            assert discovery == "unknown"
            return CommandResult(0, stdout="RUNNING")
        if cmd[3] == "stop":
            assert operation == "reap_orphans"
            return CommandResult(0)
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(
        runner=runner, enable_roaming=True, zone="us-central1-b", project="my-gcp-project", enable_billing_api=False
    )
    result = getattr(provider, operation)()
    expected_zone = "us-west1-a" if discovery == "running" else "us-central1-b"
    assert provider.zone == expected_zone
    assert result == (
        [f"my-gcp-project/{expected_zone}/gpupie-l4"]
        if operation == "reap_orphans" and discovery != "absent"
        else []
    )


def test_roaming_reap_preserves_active_and_pending_output_runs() -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return _instance_list()
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            if input_text is not None:
                return CommandResult(0, stdout='{"pid": 123}')
            if ".exit_code" in cmd[-1]:
                return CommandResult(0, stdout='{"exit_code": 0}')
        raise AssertionError(f"Unexpected command: {cmd}")

    provider = GcpVmProvider(runner=FakeCommandRunner(handler), enable_roaming=True)
    handle = provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert provider.reap_orphans() == []
    assert provider.poll(handle).state == AttemptState.SUCCEEDED
    assert provider.reap_orphans() == []


@pytest.mark.parametrize("start_error", ["was not found", "not found", "404"])
def test_roaming_unknown_discovery_and_missing_start_creates_elsewhere(start_error: str) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return CommandResult(1, stderr="503 unavailable")
        if cmd[:4] == ["gcloud", "compute", "instances", "start"]:
            assert _command_zone(cmd) == "us-central1-b"
            return CommandResult(1, stderr=start_error)
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            assert _command_zone(cmd) == "us-east1-b"
            return CommandResult(0)
        if cmd[:3] == ["gcloud", "compute", "ssh"]:
            assert _command_zone(cmd) == "us-east1-b"
            return CommandResult(0, stdout="ready" if input_text is None else '{"pid": 123}')
        raise AssertionError(f"Unexpected command: {cmd}")

    provider = GcpVmProvider(
        runner=FakeCommandRunner(handler), enable_roaming=True, zone="us-central1-b",
        candidate_zones=["us-central1-b", "us-east1-b"],
    )
    assert provider.launch(_make_spec(extra={"skip_code_bundle": True})).extra["zone"] == "us-east1-b"


@pytest.mark.parametrize("action", ["list", "start", "create"])
def test_roaming_auth_errors_do_not_try_other_zones(action: str) -> None:
    def handler(cmd: list[str], input_text: str | None) -> CommandResult:
        if cmd[3] == action:
            return CommandResult(1, stderr="403 permission denied")
        if cmd[3] == "list":
            return _instance_list(status="TERMINATED") if action == "start" else CommandResult(0, stdout="[]")
        raise AssertionError(f"Unexpected command: {cmd}")

    runner = FakeCommandRunner(handler)
    provider = GcpVmProvider(runner=runner, enable_roaming=True)
    with pytest.raises(AuthError):
        provider.launch(_make_spec(extra={"skip_code_bundle": True}))
    assert [cmd[3] for cmd, _ in runner.calls] == (["list"] if action == "list" else ["list", action])


@pytest.mark.parametrize(
    "text,expected",
    [
        ('zonesAvailable: ["us-east1-b", "us-west1-a", "us-east1-b"]', ["us-east1-b", "us-west1-a"]),
        ("zonesAvailable:\n  - us-east1-b\n  - 'us-west1-a'\nother: us-east4-a", ["us-east1-b", "us-west1-a"]),
        ("'zonesAvailable': us-east1-b, us-west1-a\nzone: us-east4-a", ["us-east1-b", "us-west1-a"]),
        ("Consider trying your request in the (us-east1-b or us-west1-a) zones.", ["us-east1-b", "us-west1-a"]),
        ('"zonesAvailable": ["US-EAST1-B", "europe-west1-a", "us-west1-a-extra"]', ["us-east1-b"]),
        ("stockout in us-west1-a; unrelated zone us-east1-b", []),
    ],
)
def test_parse_roaming_zone_hints(text: str, expected: list[str]) -> None:
    assert parse_zones_available(text) == expected
    assert parse_zones_available(text, allowed_zones=["us-east1-b"]) == [z for z in expected if z == "us-east1-b"]


@pytest.mark.parametrize("marker", [
    "STOCKOUT", "ZONE_RESOURCE_POOL_EXHAUSTED", "RESOURCE_POOL_EXHAUSTED",
    "does not have enough resources", "currently unavailable in the",
])
def test_roaming_stockout_markers(marker: str) -> None:
    assert is_stockout_error(marker)
    assert not is_stockout_error("quota exceeded")


@pytest.mark.parametrize("raw", ["STANDARD", "standard", "ONDEMAND", "on_demand", "on-demand", " STANDARD "])
def test_roaming_provisioning_model_aliases(raw: str) -> None:
    assert _resolve_provisioning_model(raw) == "STANDARD"


def test_roaming_configuration_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("ROAMING", "CANDIDATE_ZONES", "BASE_SNAPSHOT", "PROVISIONING_MODEL"):
        monkeypatch.delenv(f"GPUPIE_GCP_{key}", raising=False)
    runner = FakeCommandRunner(lambda cmd, text: CommandResult(0))
    provider = GcpVmProvider()
    assert provider.enable_roaming is True
    assert GcpVmProvider(runner=runner).enable_roaming is False
    assert provider.candidate_zones == GCP_VM_US_L4_ZONES
    assert provider.base_snapshot == "gpupie-l4-base-snap"
    assert provider.provisioning_model == "STANDARD"
    assert _parse_candidate_zones([]) == GCP_VM_US_L4_ZONES
    assert _parse_candidate_zones(" us-east1-b,us-west1-a,us-east1-b, ") == ("us-east1-b", "us-west1-a")

    monkeypatch.setenv("GPUPIE_GCP_ROAMING", "1")
    monkeypatch.setenv("GPUPIE_GCP_CANDIDATE_ZONES", " us-east1-b,us-west1-a,us-east1-b,, ")
    monkeypatch.setenv("GPUPIE_GCP_BASE_SNAPSHOT", " custom-snapshot ")
    monkeypatch.setenv("GPUPIE_GCP_PROVISIONING_MODEL", " spot ")
    provider = GcpVmProvider(runner=runner)
    assert provider.enable_roaming is True
    assert provider.candidate_zones == ("us-east1-b", "us-west1-a")
    assert provider.base_snapshot == "custom-snapshot"
    assert provider.provisioning_model == "SPOT"
    assert _resolve_provisioning_model(" ") == "SPOT"

    provider = GcpVmProvider(
        runner=runner, enable_roaming=False, candidate_zones=[" us-west4-a ", "us-west4-a"],
        base_snapshot="explicit-snapshot", provisioning_model="ON_DEMAND",
        machine_type="g2-standard-8", accelerator_spec="type=nvidia-l4,count=2",
        boot_disk_type="pd-ssd", boot_disk_size="200GB",
    )
    assert provider.enable_roaming is False
    assert provider.candidate_zones == ("us-west4-a",)
    assert provider.base_snapshot == "explicit-snapshot"
    assert provider.provisioning_model == "STANDARD"
    assert set(provider._build_create_cmd("us-west4-a")) >= {
        "--machine-type=g2-standard-8", "--accelerator=type=nvidia-l4,count=2",
        "--boot-disk-type=pd-ssd", "--boot-disk-size=200GB", "--source-snapshot=explicit-snapshot",
    }
    monkeypatch.setenv("GPUPIE_GCP_ROAMING", "false")
    assert GcpVmProvider().enable_roaming is False
    assert GcpVmProvider(runner=runner, enable_roaming=True).enable_roaming is True
    monkeypatch.setenv("GPUPIE_GCP_ROAMING", " ")
    assert GcpVmProvider().enable_roaming is True
    assert GcpVmProvider(runner=runner).enable_roaming is False
    monkeypatch.setenv("GPUPIE_GCP_ROAMING", "unrecognized")
    assert GcpVmProvider(runner=runner).enable_roaming is True
    monkeypatch.setenv("GPUPIE_GCP_PROVISIONING_MODEL", "invalid")
    with pytest.raises(ValueError, match="Invalid.*provisioning model"):
        GcpVmProvider()
    with pytest.raises(ValueError, match="Invalid.*provisioning model"):
        GcpVmProvider(provisioning_model="preemptible")


def test_remote_fetch_outputs_includes_code_dir_pull_globs(tmp_path: Path) -> None:
    import subprocess
    import sys
    from gpupie.providers._shared.ssh_runtime import _REMOTE_FETCH_OUTPUTS_PY, fetch_file_outputs

    out_dir = tmp_path / "out"
    code_dir = tmp_path / "code"
    (out_dir / "sub").mkdir(parents=True)
    (code_dir / "results" / "runs").mkdir(parents=True)
    (out_dir / "sub" / "from_out.json").write_text('{"src": "out"}', encoding="utf-8")
    (code_dir / "results" / "runs" / "meta_stack.json").write_text('{"src": "code"}', encoding="utf-8")
    (code_dir / "ignored.txt").write_text("ignore", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _REMOTE_FETCH_OUTPUTS_PY,
            str(out_dir),
            '["sub/*.json", "results/runs/*.json"]',
            str(code_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dest = tmp_path / "dest"
    written = fetch_file_outputs(json.loads(proc.stdout), str(dest), ["sub/*.json", "results/runs/*.json"])
    assert sorted(written) == ["results/runs/meta_stack.json", "sub/from_out.json"]
    assert (dest / "results" / "runs" / "meta_stack.json").read_text(encoding="utf-8") == '{"src": "code"}'

