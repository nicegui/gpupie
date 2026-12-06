from __future__ import annotations

import base64
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpupie.classifier import classify_failure
from gpupie.ledger import PROVIDER_COOLDOWN_SKU, Ledger
from gpupie.models import (
    AttemptState,
    CodeRef,
    Cooldown,
    FailureClass,
    Handle,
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
from gpupie.providers import SshHostProvider
from gpupie.providers.gcp_vm import CommandResult
from gpupie.providers.ssh_host import (
    SshAuthError,
    SshHostProviderError,
    SshInfraTransientError,
    _REMOTE_BOOTSTRAP_PY,
    _REMOTE_POLL_PY,
    _REMOTE_REAP_PY,
    classify_ssh_error,
)
from gpupie.runtime import build_runtime


class FakeCommandRunner:
    def __init__(self, *responses: CommandResult) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[str], str | None]] = []

    def run(self, args, *, env=None, input_text=None, timeout_sec=None) -> CommandResult:
        self.calls.append((list(args), input_text))
        assert self.responses, f"Unexpected command: {args}"
        return self.responses.pop(0)


class LocalCommandRunner:
    def run(self, args, *, env=None, input_text=None, timeout_sec=None) -> CommandResult:
        result = subprocess.run(
            ["bash", "-c", args[-1]], input=input_text, capture_output=True,
            text=True, timeout=timeout_sec, env={**os.environ, **(env or {}), "COPYFILE_DISABLE": "1"},
        )
        return CommandResult(result.returncode, result.stdout, result.stderr)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("GPUPIE_SSH_") or key in {"GPUPIE_RCLONE_CONFIG", "RCLONE_CONFIG", "GPUPIE_POOLS"}:
            monkeypatch.delenv(key)


def make_spec(**kwargs) -> JobSpec:
    values = {"job_id": "ssh-job", "entry": ["python3", "train.py"], "code": CodeRef(uri="/nonexistent/workspace")}
    values.update(kwargs)
    return JobSpec(**values)


def free_state(**kwargs) -> QuotaState:
    return QuotaState(
        pools={"ssh-free": Pool(name="ssh-free", provider="ssh_host", unit="none", granted=0)},
        **kwargs,
    )


def make_handle(**extra) -> Handle:
    return Handle(
        provider="ssh_host", sku="ssh-gpu", pool="ssh-free", job_id="ssh-job", attempt=1,
        remote_id="win3060:ssh-job:attempt-1", workdir="/tmp/gpupie_runs/ssh-job/attempt-1",
        extra=extra,
    )


def launch_response() -> CommandResult:
    return CommandResult(0, json.dumps({"pid": 12345}))


def make_archive(entries: list[tuple[str, bytes | str, bytes]]) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content, kind in entries:
            member = tarfile.TarInfo(name)
            member.type = kind
            member.mode = 0o755
            if kind == tarfile.REGTYPE:
                assert isinstance(content, bytes)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            else:
                member.linkname = str(content)
                archive.addfile(member)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_capabilities_defaults_and_protocol():
    provider = SshHostProvider()
    assert isinstance(provider, Provider)
    caps = provider.capabilities()
    assert caps.provider == "ssh_host"
    assert caps.trust_class == "private"
    assert caps.supports_checkpoint
    assert caps.max_slots == 1
    assert caps.extra == {"host": "", "port": None}
    assert caps.skus[0].model_dump() == {
        "sku": "ssh-gpu", "pool": "ssh-free", "gpu": "rtx3060", "vram_gb": 12,
        "gpus": 1, "cpu_cores": 8.0, "mem_gb": 16.0, "max_runtime_minutes": 1440,
        "units_per_hour": 0.0, "setup_sec": 5, "speed_factor": 0.8,
        "extra": {"host": "", "port": None},
    }


def test_capabilities_env_and_explicit_overrides(monkeypatch):
    overrides = {
        "HOST": " user@100.1.2.3 ", "PORT": "2222", "POOL": "lab", "SKU": "lab-gpu",
        "GPU": "a10g", "VRAM_GB": "24", "CPU_CORES": "12.5", "MEM_GB": "48.5", "MAX_SLOTS": "3",
    }
    for key, value in overrides.items():
        monkeypatch.setenv(f"GPUPIE_SSH_{key}", value)
    provider = SshHostProvider()
    caps = provider.capabilities()
    sku = caps.skus[0]
    assert caps.extra == sku.extra == {"host": "user@100.1.2.3", "port": 2222}
    assert (sku.pool, sku.sku, sku.gpu, sku.vram_gb) == ("lab", "lab-gpu", "a10g", 24)
    assert (sku.cpu_cores, sku.mem_gb, caps.max_slots) == (12.5, 48.5, 3)
    explicit = SshHostProvider(
        host="other", port=22, pool_name="explicit", sku_name="explicit-sku", gpu="l4",
        vram_gb=20, gpus=2, cpu_cores=0, mem_gb=0, max_slots=0,
        units_per_hour=0.5, setup_sec=10, speed_factor=2, max_runtime_minutes=100,
    ).capabilities()
    assert explicit.extra == {"host": "other", "port": 22}
    assert explicit.max_slots == 0
    assert explicit.skus[0].model_dump() == {
        "sku": "explicit-sku", "pool": "explicit", "gpu": "l4", "vram_gb": 20,
        "gpus": 2, "cpu_cores": 0.0, "mem_gb": 0.0, "max_runtime_minutes": 100,
        "units_per_hour": 0.5, "setup_sec": 10, "speed_factor": 2.0,
        "extra": {"host": "other", "port": 22},
    }
    assert SshHostProvider(host="").host == ""


@pytest.mark.parametrize("port", ["0", "-1", "abc", "2.5"])
def test_invalid_port_env_rejected(monkeypatch, port):
    monkeypatch.setenv("GPUPIE_SSH_PORT", port)
    with pytest.raises(ValueError):
        SshHostProvider()
    assert SshHostProvider(port=22).port == 22


def test_missing_host_and_option_injection():
    with pytest.raises(SshInfraTransientError, match="GPUPIE_SSH_HOST is not configured") as error:
        SshHostProvider()._build_ssh_cmd("true")
    assert error.value.provider_signal == "transient_ssh_host_missing"
    with pytest.raises(ValueError):
        SshHostProvider(host="-oProxyCommand=bad")


@pytest.mark.parametrize("state", [free_state(), QuotaState()])
@pytest.mark.parametrize("urgency,alpha", [("batch", 0.0001), ("interactive", 0.001)])
def test_quote_free_pool_and_untracked_free_pool(state, urgency, alpha):
    quote = SshHostProvider().quote(make_spec(est_minutes=10, urgency=urgency), state)
    assert isinstance(quote, Quote)
    assert quote.shadow_cost_usd == quote.est_cash_usd == quote.est_cost_units == 0
    assert quote.est_run_sec == 750
    assert quote.est_start_sec == 5
    assert quote.score == pytest.approx(755 * alpha)
    if not state.pools:
        assert quote.reasons == ["untracked free ssh pool (lambda=0)"]


@pytest.mark.parametrize("resources,reason", [
    ({"min_vram_gb": 13}, RejectReason.VRAM),
    ({"cpu": 9}, RejectReason.INSUFFICIENT_CPU),
    ({"mem_gb": 17}, RejectReason.INSUFFICIENT_MEM),
    ({"gpu": "l4"}, RejectReason.UNSUPPORTED),
    ({"gpu": "none"}, RejectReason.UNSUPPORTED),
    ({"gpus": 2}, RejectReason.UNSUPPORTED),
])
def test_quote_resource_rejections(resources, reason):
    result = SshHostProvider().quote(make_spec(resources=ResourceReq(**resources)), free_state())
    assert isinstance(result, Reject)
    assert result.reason == reason


def test_quote_gpu_compatibility_and_resource_boundaries():
    result = SshHostProvider(gpu="a10g").quote(
        make_spec(resources=ResourceReq(gpu="a10", min_vram_gb=12, cpu=8, mem_gb=16)), free_state()
    )
    assert isinstance(result, Quote)


@pytest.mark.parametrize("active,limit", [(1, 1), (0, 0), (0, -1)])
def test_quote_slot_rejections(active, limit):
    state = free_state(slots={"ssh_host": SlotState(provider="ssh_host", active=active, limit=limit)})
    assert SshHostProvider().quote(make_spec(), state).reason == RejectReason.NO_SLOT
    assert SshHostProvider(max_slots=0).quote(make_spec(), free_state()).reason == RejectReason.NO_SLOT


@pytest.mark.parametrize("sku", [PROVIDER_COOLDOWN_SKU, "ssh-gpu"])
def test_quote_cooldown_and_expiry(sku):
    now = utc_now()
    cooldown = Cooldown(provider="ssh_host", sku=sku, until=now + timedelta(minutes=1))
    state = free_state(cooldowns={("ssh_host", sku): cooldown})
    provider = SshHostProvider()
    assert provider.quote(make_spec(), state, now=now).reason == RejectReason.COOLDOWN
    assert isinstance(provider.quote(make_spec(), state, now=cooldown.until), Quote)


def test_quote_circuit_broken():
    result = SshHostProvider().quote(make_spec(), free_state(circuit_broken={"ssh_host"}))
    assert result.reason == RejectReason.COOLDOWN
    assert "circuit-broken" in result.detail


def test_quote_exhausted_pool_and_expiry():
    now = utc_now()
    state = free_state()
    state.pools["ssh-free"].exhausted_until = now + timedelta(minutes=1)
    provider = SshHostProvider()
    assert provider.quote(make_spec(), state, now=now).reason == RejectReason.POOL_EMPTY
    assert isinstance(provider.quote(make_spec(), state, now=now + timedelta(minutes=1)), Quote)


def test_quote_metered_pool_margin_cash_and_shadow_cost():
    provider = SshHostProvider(units_per_hour=2, speed_factor=1, setup_sec=0)
    state = free_state()
    pool = Pool(
        name="ssh-free", provider="ssh_host", unit="hour", granted=2.4,
        safety_cap_ratio=1, cash_equiv_rate=3, is_cash=True,
    )
    state.pools[pool.name] = pool
    spec = make_spec(max_cash_usd=6)
    assert provider.quote(spec, QuotaState()).reason == RejectReason.POOL_EMPTY
    assert provider.quote(spec, state).reason == RejectReason.POOL_EMPTY
    pool.granted = 2.5
    quote = provider.quote(spec, state)
    assert isinstance(quote, Quote)
    assert quote.est_cash_usd == quote.shadow_cost_usd == 6
    assert quote.est_cost_units == 2
    assert provider.quote(make_spec(max_cash_usd=5.99), state).reason == RejectReason.CASH_CAP
    pool.is_cash = False
    pool.est_demand_per_day = 0
    quote = provider.quote(make_spec(), state)
    assert isinstance(quote, Quote)
    assert quote.est_cash_usd == quote.shadow_cost_usd == 0
    pool.granted = 0
    assert SshHostProvider().quote(make_spec(), state).reason == RejectReason.POOL_EMPTY


@pytest.mark.parametrize("checkpointable,minutes,accepted", [
    (False, 80, True), (False, 81, False), (True, 100, True), (True, 101, False),
])
def test_quote_runtime_cap(checkpointable, minutes, accepted):
    result = SshHostProvider(max_runtime_minutes=100).quote(
        make_spec(checkpointable=checkpointable, max_minutes=minutes), free_state()
    )
    if accepted:
        assert isinstance(result, Quote)
    else:
        assert result.reason == RejectReason.RUNTIME_LIMIT


def test_launch_flags_bundle_config_script_and_handle(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "train.py").write_text("print('training')\n")
    (workspace / ".env").write_text("SECRET=value")
    config = tmp_path / "rclone.conf"
    config.write_text("[remote]\ntype = local\n")
    runner = FakeCommandRunner(launch_response())
    provider = SshHostProvider(host="user@100.1.2.3", port=2222, runner=runner, rclone_config_path=config)
    handle = provider.launch(make_spec(
        code=CodeRef(uri=str(workspace)),
        extra={"_attempt": 2, "env": {"CUSTOM": "value with 'quotes'"}, "pull_globs": ["*.json"]},
    ))
    cmd, stdin = runner.calls[0]
    assert cmd[:-1] == [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null", "-p", "2222", "user@100.1.2.3",
    ]
    assert shlex.split(cmd[-1]) == ["python3", "-c", _REMOTE_BOOTSTRAP_PY]
    payload = json.loads(stdin)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(payload["code_bundle_b64"])), mode="r:gz") as archive:
        assert archive.getnames() == ["train.py"]
        assert archive.extractfile("train.py").read() == b"print('training')\n"
    assert base64.b64decode(payload["rclone_conf_b64"]) == config.read_bytes()
    script = payload["script_body"]
    for value in ["MAGPIE_IN", "MAGPIE_OUT", "MAGPIE_CKPT", "MAGPIE_JOB_ID", "MAGPIE_ATTEMPT",
                  "MAGPIE_DEADLINE", "RCLONE_CONFIG", "PYTHONPATH", "CUSTOM", "rc.json", "/outputs",
                  ".exit_code", ".gpupie_telemetry.json", "run.log", "mv ", "rm -f"]:
        assert value in script
    assert handle.provider == "ssh_host"
    assert handle.sku == "ssh-gpu"
    assert handle.pool == "ssh-free"
    assert handle.job_id == "ssh-job"
    assert handle.attempt == 2
    assert handle.remote_id == "user@100.1.2.3:ssh-job:attempt-2"
    assert handle.workdir == payload["run_dir"] == "/tmp/gpupie_runs/ssh-job/attempt-2"
    assert handle.extra["pid"] == 12345
    assert handle.extra["code_staged"] and handle.extra["rclone_staged"]
    assert handle.extra["pull_globs"] == ["*.json"]


@pytest.mark.parametrize("location", ["spec", "code"])
def test_launch_skip_bundle_and_callable_runner(tmp_path, location):
    (tmp_path / "train.py").write_text("pass")
    runner = Mock(spec=[], return_value=launch_response())
    spec = make_spec(code=CodeRef(uri=str(tmp_path)))
    (spec.extra if location == "spec" else spec.code.extra)["skip_code_bundle"] = True
    provider = SshHostProvider(host="alias", runner=runner, ssh_bin="custom-ssh")
    provider.launch(spec)
    assert runner.call_args.args[0][0] == "custom-ssh"
    assert "-p" not in runner.call_args.args[0]
    payload = json.loads(runner.call_args.kwargs["input_text"])
    assert not payload["code_bundle_b64"]
    assert not payload["rclone_conf_b64"]
    assert "export PYTHONPATH=" not in payload["script_body"]


def test_launch_includes_remote_path_prefix(monkeypatch):
    monkeypatch.setenv("GPUPIE_SSH_PATH_PREFIX", "/opt/envs/ml/.venv/bin:/opt/homebrew/bin")
    runner = FakeCommandRunner(launch_response())
    provider = SshHostProvider(host="gpu-box", runner=runner)
    provider.launch(make_spec())
    payload = json.loads(runner.calls[0][1])
    assert (
        'export PATH=/opt/envs/ml/.venv/bin:/opt/homebrew/bin:"${PATH:-}"'
        in payload["script_body"]
    )


@pytest.mark.parametrize("text", [
    "Permission denied (publickey)", "PUBLICKEY", "Authentication failed", "Host key verification failed",
    "Too many authentication failures",
])
def test_auth_classification(text):
    assert classify_ssh_error(text) == (FailureClass.AUTH, "auth_ssh_rejected")


@pytest.mark.parametrize("text", [
    "Connection refused", "Connection timed out", "Operation timed out", "timed out", "No route to host",
    "Could not resolve hostname", "Name or service not known", "Network is unreachable", "Connection reset",
    "Broken pipe", "kex_exchange_identification", "Connection closed by remote host", "unrecognized failure",
])
def test_transient_classification(text):
    assert classify_ssh_error(text) == (FailureClass.INFRA_TRANSIENT, "transient_ssh_error")


@pytest.mark.parametrize("operation", ["launch", "fetch_outputs"])
@pytest.mark.parametrize("text,error_type,failure", [
    ("Permission denied (publickey)", SshAuthError, FailureClass.AUTH),
    ("Connection refused", SshInfraTransientError, FailureClass.INFRA_TRANSIENT),
])
def test_ssh_operation_errors(tmp_path, operation, text, error_type, failure):
    provider = SshHostProvider(host="win3060", runner=FakeCommandRunner(CommandResult(255, stderr=text)))
    with pytest.raises(error_type) as error:
        if operation == "launch":
            provider.launch(make_spec())
        else:
            provider.fetch_outputs(make_handle(), str(tmp_path))
    assert isinstance(error.value, SshHostProviderError)
    assert error.value.failure_class == failure
    assert classify_failure(None, "", error.value.provider_signal) == failure


@pytest.mark.parametrize("response", ["not json", "[]", '{}', '{"pid": true}', '{"pid": 0}'])
def test_launch_invalid_response(response):
    provider = SshHostProvider(host="alias", runner=FakeCommandRunner(CommandResult(0, response)))
    with pytest.raises(SshInfraTransientError):
        provider.launch(make_spec())


@pytest.mark.parametrize("rc,alive,expected,signal_value", [
    (None, True, AttemptState.RUNNING, None),
    (0, True, AttemptState.SUCCEEDED, None),
    (2, False, AttemptState.FAILED, None),
    (None, False, AttemptState.FAILED, "preempted"),
])
def test_poll_states_telemetry_and_cache(rc, alive, expected, signal_value):
    payload = {"exit_code": rc, "alive": alive, "log_tail": "first\nlast", "telemetry": {"gpu_util_avg": 45}}
    runner = FakeCommandRunner(launch_response(), CommandResult(0, json.dumps(payload)))
    provider = SshHostProvider(host="win3060", runner=runner)
    handle = provider.launch(make_spec())
    status = provider.poll(handle)
    assert status.state == expected
    assert status.provider_signal == signal_value
    assert status.exit_code == (1 if signal_value else rc)
    assert status.elapsed_sec >= 0
    assert status.telemetry == {"gpu_util_avg": 45.0}
    assert provider._runs[handle.remote_id].active == (expected == AttemptState.RUNNING)
    if expected != AttemptState.RUNNING:
        assert provider.logs(handle, tail=1) == "last"
        assert len(runner.calls) == 2
    if rc == 2:
        assert classify_failure(status.exit_code, "", status.provider_signal) == FailureClass.USER_ERROR
    if signal_value:
        assert classify_failure(status.exit_code, "", status.provider_signal) == FailureClass.PREEMPTED


@pytest.mark.parametrize("message,failure", [
    ("Connection refused", FailureClass.INFRA_TRANSIENT),
    ("Connection timed out", FailureClass.INFRA_TRANSIENT),
    ("No route to host", FailureClass.INFRA_TRANSIENT),
    ("Could not resolve hostname", FailureClass.INFRA_TRANSIENT),
    ("Permission denied (publickey)", FailureClass.AUTH),
])
def test_poll_ssh_failures(message, failure):
    provider = SshHostProvider(host="win3060", runner=FakeCommandRunner(CommandResult(255, stderr=message)))
    status = provider.poll(make_handle())
    assert status.state == AttemptState.FAILED
    assert status.exit_code is None
    assert message in status.message
    assert classify_failure(status.exit_code, "", status.provider_signal) == failure


@pytest.mark.parametrize("payload", ["bad json", "[]"])
def test_poll_malformed_response_is_transient(payload):
    provider = SshHostProvider(host="alias", runner=FakeCommandRunner(CommandResult(0, payload)))
    status = provider.poll(make_handle())
    assert classify_failure(status.exit_code, "", status.provider_signal) == FailureClass.INFRA_TRANSIENT


@pytest.mark.parametrize("rc_json,exit_code,expected", [
    ('{"exit_code": 0}', "2", 0),
    (None, "3", 3),
    ("broken", "4", 4),
    ('{"exit_code": true}', "5", 5),
    (None, None, None),
])
def test_remote_poll_reads_files_and_pid(tmp_path, rc_json, exit_code, expected):
    if rc_json is not None:
        (tmp_path / "rc.json").write_text(rc_json)
    if exit_code is not None:
        (tmp_path / ".exit_code").write_text(exit_code)
    (tmp_path / ".pid").write_text(str(os.getpid()))
    (tmp_path / ".gpupie_telemetry.json").write_text('{"cpu_util_avg": 12}')
    (tmp_path / "run.log").write_text("a\nb\nc\n")
    result = subprocess.run(
        [sys.executable, "-c", _REMOTE_POLL_PY, str(tmp_path), "2"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout) == {
        "exit_code": expected, "alive": True, "telemetry": {"cpu_util_avg": 12}, "log_tail": "b\nc",
    }


def test_logs_remote_tail_cached_fallback_and_uncached_handle():
    runner = FakeCommandRunner(
        launch_response(), CommandResult(0, "a\nb\nc\n"), CommandResult(255, stderr="Connection refused"),
    )
    provider = SshHostProvider(host="win3060", runner=runner)
    handle = provider.launch(make_spec())
    assert provider.logs(handle, tail=2) == "b\nc"
    assert "tail -n 2" in runner.calls[-1][0][-1]
    assert provider.logs(handle, tail=1) == "c"
    uncached = SshHostProvider(host="win3060", runner=FakeCommandRunner(CommandResult(0, "a\nb\n")))
    assert uncached.logs(handle, tail=0) == "a\nb"


@pytest.mark.parametrize("globs,expected", [
    ([], ["a.json", "sub/b.txt", "sub/c.bin"]),
    (["*.json", "sub/*.txt"], ["a.json", "sub/b.txt"]),
    (["*.txt"], ["sub/b.txt"]),
])
def test_fetch_outputs_archive_and_filter(tmp_path, globs, expected):
    encoded = make_archive([
        ("./sub/c.bin", b"\x00\xff", tarfile.REGTYPE),
        ("./a.json", b"{}", tarfile.REGTYPE),
        ("./sub/b.txt", b"text", tarfile.REGTYPE),
    ])
    runner = FakeCommandRunner(CommandResult(0, encoded))
    provider = SshHostProvider(host="win3060", runner=runner)
    assert provider.fetch_outputs(make_handle(pull_globs=globs), str(tmp_path)) == expected
    assert sorted(path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()) == expected
    assert (tmp_path / expected[0]).is_file()
    assert "tar -C" in runner.calls[0][0][-1]
    assert "-czf - . | base64" in runner.calls[0][0][-1]


def unsafe_entries():
    return [
        ("safe.txt", b"safe", tarfile.REGTYPE),
        ("symlink", "safe.txt", tarfile.SYMTYPE),
        ("hardlink", "safe.txt", tarfile.LNKTYPE),
        ("../escape.txt", b"bad", tarfile.REGTYPE),
        ("/etc/passwd", b"bad", tarfile.REGTYPE),
        ("sub/../../escape.txt", b"bad", tarfile.REGTYPE),
        ("..\\escape.txt", b"bad", tarfile.REGTYPE),
        ("fifo", "", tarfile.FIFOTYPE),
        ("device", "", tarfile.CHRTYPE),
        ("directory", "", tarfile.DIRTYPE),
    ]


def test_fetch_outputs_rejects_links_traversal_and_special_files(tmp_path):
    destination = tmp_path / "outputs"
    destination.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (destination / "existing").symlink_to(outside, target_is_directory=True)
    entries = unsafe_entries() + [("existing/escape.txt", b"bad", tarfile.REGTYPE)]
    provider = SshHostProvider(host="alias", runner=FakeCommandRunner(CommandResult(0, make_archive(entries))))
    assert provider.fetch_outputs(make_handle(), str(destination)) == ["safe.txt"]
    assert sorted(path.name for path in destination.iterdir()) == ["existing", "safe.txt"]
    assert not list(outside.iterdir())
    assert not (tmp_path / "escape.txt").exists()


def test_fetch_outputs_missing_directory(tmp_path):
    provider = SshHostProvider(host="alias", runner=FakeCommandRunner(CommandResult(0)))
    assert provider.fetch_outputs(make_handle(), str(tmp_path)) == []


def test_bootstrap_safely_extracts_and_stages_files(tmp_path, monkeypatch, capsys):
    run_dir = tmp_path / "job" / "attempt-1"
    code_dir = run_dir / "code"
    code_dir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (code_dir / "existing").symlink_to(outside, target_is_directory=True)
    payload = {
        "run_dir": str(run_dir),
        "code_bundle_b64": make_archive(unsafe_entries() + [("existing/escape.txt", b"bad", tarfile.REGTYPE)]),
        "rclone_conf_b64": base64.b64encode(b"config").decode(),
        "script_body": "true\n",
    }
    def start_process(*args, **kwargs):
        assert json.loads((run_dir / ".gpupie_telemetry.json").read_text()) == {}
        return Mock(pid=12345)

    popen = Mock(side_effect=start_process)
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    exec(compile(_REMOTE_BOOTSTRAP_PY, "<bootstrap>", "exec"), {})
    assert json.loads(capsys.readouterr().out) == {"pid": 12345}
    assert sorted(path.name for path in code_dir.iterdir()) == ["directory", "existing", "safe.txt"]
    assert not list(outside.iterdir())
    assert not (run_dir / "escape.txt").exists()
    assert (code_dir / "safe.txt").read_bytes() == b"safe"
    assert (code_dir / "safe.txt").stat().st_mode & 0o777 == 0o755
    assert (run_dir / ".rclone.conf").read_bytes() == b"config"
    assert (run_dir / ".rclone.conf").stat().st_mode & 0o777 == 0o600
    assert (run_dir / "launch.sh").stat().st_mode & 0o777 == 0o700
    assert (run_dir / ".pid").read_text() == "12345"
    assert all((run_dir / name).is_dir() for name in ["code", "in", "outputs", "ckpt"])
    assert popen.call_args.kwargs["start_new_session"] is True
    assert popen.call_args.kwargs["cwd"] == str(code_dir)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_launch_script_executes_and_records_exit_code(tmp_path, exit_code):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "train.py").write_text(
        "import json, os, pathlib, sys\n"
        "pathlib.Path(os.environ['MAGPIE_OUT'], 'env.json').write_text(json.dumps(dict(os.environ)))\n"
        "print('training finished', flush=True)\n"
        f"sys.exit({exit_code})\n"
    )
    config = tmp_path / "config"
    config.write_text("[local]\ntype = local\n")
    provider = SshHostProvider(
        host="local-test", remote_runs_root=str(tmp_path / "runs with spaces"),
        rclone_config_path=config, runner=LocalCommandRunner(),
    )
    handle = provider.launch(make_spec(code=CodeRef(uri=str(workspace)), extra={"env": {"CUSTOM": "literal ' $value"}}))
    run_dir = Path(handle.workdir)
    try:
        deadline = time.monotonic() + 10
        while not (run_dir / "rc.json").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert json.loads((run_dir / "rc.json").read_text()) == {"exit_code": exit_code}
        assert (run_dir / ".exit_code").read_text().strip() == str(exit_code)
        assert not (run_dir / "rc.json.tmp").exists()
        assert not (run_dir / ".rclone.conf").exists()
        assert (run_dir / ".gpupie_telemetry.json").exists()
        status = provider.poll(handle)
        assert status.exit_code == exit_code
        assert status.state == (AttemptState.SUCCEEDED if exit_code == 0 else AttemptState.FAILED)
        assert status.provider_signal is None
        assert provider.logs(handle) == "training finished"
        output = tmp_path / "download"
        assert provider.fetch_outputs(handle, str(output)) == ["env.json"]
        env = json.loads((output / "env.json").read_text())
        assert env["CUSTOM"] == "literal ' $value"
        assert env["MAGPIE_OUT"] == str(run_dir / "outputs")
        assert env["MAGPIE_IN"] == str(run_dir / "in")
        assert env["MAGPIE_CKPT"] == str(run_dir / "ckpt")
        assert env["MAGPIE_JOB_ID"] == "ssh-job"
        assert env["MAGPIE_ATTEMPT"] == "1"
        assert int(env["MAGPIE_DEADLINE"]) > time.time()
        assert env["PYTHONPATH"].startswith(str(run_dir / "code"))
    finally:
        try:
            os.killpg(handle.extra["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_cancel_marks_inactive_and_caches_logs():
    runner = FakeCommandRunner(launch_response(), CommandResult(0, "cancelled output\n"))
    provider = SshHostProvider(host="alias", runner=runner)
    handle = provider.launch(make_spec())
    provider.cancel(handle)
    command = shlex.split(runner.calls[-1][0][-1])[-1]
    assert "p=12345" in command
    assert "kill -TERM" in command and "kill -KILL" in command and "sleep 1" in command
    assert '-- -"$p"' in command
    assert not provider._runs[handle.remote_id].active
    assert provider.logs(handle) == "cancelled output"


@pytest.mark.parametrize("pid_in_handle", [False, True])
def test_cancel_kills_real_remote_process_group(tmp_path, pid_in_handle):
    process = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
    )
    (tmp_path / ".pid").write_text(str(process.pid))
    provider = SshHostProvider(host="local-test", runner=LocalCommandRunner())
    handle = make_handle(run_dir=str(tmp_path), **({"pid": process.pid} if pid_in_handle else {}))
    try:
        provider.cancel(handle)
        assert process.wait(timeout=3) == -signal.SIGTERM
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=3)


def test_reap_passes_active_runs_and_returns_remote_identifiers(tmp_path):
    runner = FakeCommandRunner(launch_response(), CommandResult(0, '["alias:orphan:attempt-1"]'))
    provider = SshHostProvider(host="alias", runner=runner, remote_runs_root=str(tmp_path))
    handle = provider.launch(make_spec())
    assert provider.reap_orphans() == ["alias:orphan:attempt-1"]
    args = shlex.split(runner.calls[-1][0][-1])
    assert args[:3] == ["python3", "-c", _REMOTE_REAP_PY]
    assert args[3] == str(tmp_path)
    assert json.loads(args[4]) == [handle.workdir]
    assert args[5] == "alias"


def test_remote_reaper_kills_only_alive_untracked_runs(tmp_path, monkeypatch, capsys):
    cases = {"active": 101, "orphan": 102, "finished": 103, "fallback": 104, "dead": 105, "invalid": 0}
    for name, pid in cases.items():
        run_dir = tmp_path / name / "attempt-1"
        run_dir.mkdir(parents=True)
        (run_dir / ".pid").write_text(str(pid))
    (tmp_path / "finished" / "attempt-1" / "rc.json").write_text('{"exit_code": 0}')
    (tmp_path / "fallback" / "attempt-1" / ".exit_code").write_text("0")
    kill = Mock(side_effect=lambda pid, sig: (_ for _ in ()).throw(ProcessLookupError()) if pid == 105 else None)
    killpg = Mock()
    monkeypatch.setattr(os, "kill", kill)
    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(time, "sleep", Mock())
    monkeypatch.setattr(sys, "argv", [
        "reap", str(tmp_path), json.dumps([str(tmp_path / "active" / "attempt-1")]), "alias",
    ])
    exec(compile(_REMOTE_REAP_PY, "<reap>", "exec"), {})
    assert json.loads(capsys.readouterr().out) == ["alias:orphan:attempt-1"]
    assert killpg.call_args_list == [((102, signal.SIGTERM),), ((102, signal.SIGKILL),)]
    assert {call.args[0] for call in kill.call_args_list} == {102, 105}


def test_reconcile_usage_does_not_call_ssh():
    assert SshHostProvider(runner=FakeCommandRunner()).reconcile_usage() == []


@pytest.mark.parametrize("host,registered", [(None, False), ("", False), ("   ", False), ("win3060", True)])
def test_runtime_opt_in_and_default_pool(tmp_path, monkeypatch, host, registered):
    if host is not None:
        monkeypatch.setenv("GPUPIE_SSH_HOST", host)
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db", pools_yaml=tmp_path / "missing.yaml",
        runs_root=tmp_path / "runs", outputs_root=tmp_path / "outputs",
    )
    ssh_providers = [provider for provider in runtime.providers if provider.name == "ssh_host"]
    assert len(ssh_providers) == int(registered)
    pool = runtime.ledger.get_pool("ssh-free")
    if registered:
        assert isinstance(ssh_providers[0], SshHostProvider)
        assert pool.provider == "ssh_host"
        assert pool.unit == "none" and pool.granted == 0 and pool.cash_equiv_rate == 0
        assert pool.safety_cap_ratio == 1
        assert isinstance(ssh_providers[0].quote(make_spec(), runtime.ledger.get_quota_state()), Quote)
        plan = runtime.router.plan(make_spec(allow=["ssh_host"]))
        assert plan.selected.provider == "ssh_host"
    else:
        assert pool is None


def test_runtime_explicit_providers_prevent_registration(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUPIE_SSH_HOST", "alias")
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db", pools_yaml=tmp_path / "missing.yaml", providers=[],
    )
    assert runtime.providers == []
    assert runtime.ledger.get_pool("ssh-free") is None


def test_runtime_preserves_existing_pool_and_applies_slots_and_config(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUPIE_SSH_HOST", "alias")
    monkeypatch.setenv("GPUPIE_SSH_POOL", "custom")
    monkeypatch.setenv("GPUPIE_SSH_MAX_SLOTS", "2")
    monkeypatch.setenv("GPUPIE_RCLONE_CONFIG", str(tmp_path / "config"))
    database = tmp_path / "ledger.db"
    ledger = Ledger(db_path=database)
    original = Pool(name="custom", provider="ssh_host", unit="hour", granted=100, used_metered=7)
    ledger.upsert_pool(original)
    pools = tmp_path / "pools.yaml"
    pools.write_text("pools: []\nslots:\n  ssh_host: 4\n")
    runtime = build_runtime(db_path=database, pools_yaml=pools, runs_root=tmp_path / "runs")
    provider = runtime.router.get_provider("ssh_host")
    assert provider.max_slots == 4
    assert provider.rclone_config_path == str(tmp_path / "config")
    assert runtime.ledger.get_pool("custom") == original
    assert runtime.ledger.get_pool("ssh-free") is None
