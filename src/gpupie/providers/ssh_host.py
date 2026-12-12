from __future__ import annotations

import json
import os
import shlex
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from gpupie.models import (
    AttemptState, AttemptStatus, FailureClass, Handle, JobSpec, Lease,
    ProviderCaps, QuotaState, Quote, Reject, SkuSpec, StoreURI, UsageEvent, utc_now,
)
from gpupie.providers._shared import ssh_runtime
from gpupie.providers._shared.command import CommandResult, CommandRunner, SubprocessCommandRunner
from gpupie.providers._shared.quoting import evaluate_provider_quote
from gpupie.providers._shared.ssh_runtime import (
    _REMOTE_BOOTSTRAP_PY, _REMOTE_HOST_POLL_PY as _REMOTE_POLL_PY, _REMOTE_REAP_PY, TrackedSshRun,
)
from gpupie.telemetry import parse_colab_telemetry

_AUTH_MARKERS = (
    "permission denied", "publickey", "authentication failed",
    "host key verification failed", "too many authentication failures",
)


class SshHostProviderError(RuntimeError):
    def __init__(
        self, message: str, *, failure_class: FailureClass = FailureClass.INFRA_TRANSIENT,
        provider_signal: str = "transient_ssh_error",
    ) -> None:
        super().__init__(message)
        self.failure_class = failure_class
        self.provider_signal = provider_signal


class SshAuthError(SshHostProviderError):
    def __init__(self, message: str, *, provider_signal: str = "auth_ssh_rejected") -> None:
        super().__init__(message, failure_class=FailureClass.AUTH, provider_signal=provider_signal)


class SshInfraTransientError(SshHostProviderError):
    def __init__(self, message: str, *, provider_signal: str = "transient_ssh_error") -> None:
        super().__init__(message, failure_class=FailureClass.INFRA_TRANSIENT, provider_signal=provider_signal)


def classify_ssh_error(text: str) -> tuple[FailureClass, str]:
    if any(marker in text.lower() for marker in _AUTH_MARKERS):
        return FailureClass.AUTH, "auth_ssh_rejected"
    return FailureClass.INFRA_TRANSIENT, "transient_ssh_error"


def _check_ssh_result(res: CommandResult) -> None:
    if res.returncode == 0:
        return
    detail = f"{res.stderr}\n{res.stdout}".strip() or f"exit code {res.returncode}"
    failure_class, signal = classify_ssh_error(detail)
    error = SshAuthError if failure_class == FailureClass.AUTH else SshInfraTransientError
    raise error(f"ssh failed: {detail}", provider_signal=signal)


class SshHostProvider:
    name = "ssh_host"
    provider_type = "ssh_host"

    def __init__(
        self, host: str | None = None, port: int | None = None,
        pool_name: str | None = None, sku_name: str | None = None,
        gpu: str | None = None, vram_gb: int | None = None, gpus: int = 1,
        cpu_cores: float | None = None, mem_gb: float | None = None,
        max_slots: int | None = None, units_per_hour: float = 0.0,
        setup_sec: int = 5, speed_factor: float = 0.8,
        max_runtime_minutes: int = 1440, remote_runs_root: str = "/tmp/gpupie_runs",
        remote_path_prefix: str | None = None, rclone_config_path: str | Path | None = None,
        ssh_bin: str = "ssh", runner: CommandRunner | Callable[..., CommandResult] | None = None,
        name: str = "ssh_host",
    ) -> None:
        self.name = name
        self.host = (host if host is not None else os.environ.get("GPUPIE_SSH_HOST", "")).strip()
        raw_port = port if port is not None else os.environ.get("GPUPIE_SSH_PORT", "").strip()
        self.port = int(raw_port) if raw_port != "" else None
        if self.port is not None and self.port <= 0:
            raise ValueError("SSH port must be a positive integer")
        if self.host.startswith("-"):
            raise ValueError("SSH host must not start with '-'")
        self.pool_name = pool_name if pool_name is not None else (os.environ.get("GPUPIE_SSH_POOL", "").strip() or "ssh-free")
        self.sku_name = sku_name if sku_name is not None else (os.environ.get("GPUPIE_SSH_SKU", "").strip() or "ssh-gpu")
        self.gpu = gpu if gpu is not None else (os.environ.get("GPUPIE_SSH_GPU", "").strip() or "rtx3060")
        self.vram_gb = vram_gb if vram_gb is not None else int(os.environ.get("GPUPIE_SSH_VRAM_GB", "").strip() or "12")
        self.gpus = gpus
        self.cpu_cores = cpu_cores if cpu_cores is not None else float(os.environ.get("GPUPIE_SSH_CPU_CORES", "").strip() or "8.0")
        self.mem_gb = mem_gb if mem_gb is not None else float(os.environ.get("GPUPIE_SSH_MEM_GB", "").strip() or "16.0")
        self.max_slots = max_slots if max_slots is not None else int(os.environ.get("GPUPIE_SSH_MAX_SLOTS", "").strip() or "1")
        self.units_per_hour = units_per_hour
        self.setup_sec = setup_sec
        self.speed_factor = speed_factor
        self.max_runtime_minutes = max_runtime_minutes
        self.remote_runs_root = remote_runs_root.rstrip("/") or "/"
        self.remote_path_prefix = (remote_path_prefix if remote_path_prefix is not None else os.environ.get("GPUPIE_SSH_PATH_PREFIX", "")).strip()
        self.rclone_config_path = rclone_config_path if rclone_config_path is not None else os.environ.get("GPUPIE_RCLONE_CONFIG") or os.environ.get("RCLONE_CONFIG")
        self.ssh_bin = ssh_bin
        self.runner = runner if runner is not None else SubprocessCommandRunner()
        self._runs: dict[str, TrackedSshRun] = {}
        self._lock = threading.Lock()

    def _build_ssh_cmd(self, remote_command: str) -> list[str]:
        if not self.host:
            raise SshInfraTransientError("GPUPIE_SSH_HOST is not configured", provider_signal="transient_ssh_host_missing")
        cmd = [
            self.ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        ]
        if self.port is not None:
            cmd.extend(["-p", str(self.port)])
        return [*cmd, self.host, remote_command]

    def _run_ssh(
        self, remote_command: str, *, input_text: str | None = None, timeout_sec: float = 30.0,
    ) -> CommandResult:
        cmd = self._build_ssh_cmd(remote_command)
        if isinstance(self.runner, CommandRunner):
            return self.runner.run(cmd, env=None, input_text=input_text, timeout_sec=timeout_sec)
        return self.runner(cmd, env=None, input_text=input_text, timeout_sec=timeout_sec)

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name, trust_class="private", max_slots=self.max_slots,
            skus=[SkuSpec(
                sku=self.sku_name, pool=self.pool_name, gpu=self.gpu, vram_gb=self.vram_gb,
                gpus=self.gpus, cpu_cores=self.cpu_cores, mem_gb=self.mem_gb,
                max_runtime_minutes=self.max_runtime_minutes, units_per_hour=self.units_per_hour,
                setup_sec=self.setup_sec, speed_factor=self.speed_factor,
                extra={"host": self.host, "port": self.port},
            )], supports_checkpoint=True,
            extra={
                **({"provider_type": self.provider_type} if self.name != self.provider_type else {}),
                "host": self.host,
                "port": self.port,
            },
        )

    def quote(self, spec: JobSpec, state: QuotaState, now: datetime | None = None) -> Quote | Reject:
        return evaluate_provider_quote(self, spec, state, now=now)

    untracked_reason = "untracked free ssh pool (lambda=0)"
    include_est_total_reason = False

    def quote_extra(self, sku: SkuSpec, spec: JobSpec) -> dict[str, object]:
        return {"host": self.host, "port": self.port}

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        safe_job = ssh_runtime.safe_job_name(spec.job_id)
        run_dir = f"{self.remote_runs_root}/{safe_job}/attempt-{attempt}"
        launch = ssh_runtime.build_launch(
            spec, run_dir=run_dir, attempt=attempt,
            deadline=int(utc_now().timestamp()) + spec.max_minutes * 60,
            rclone_config_path=self.rclone_config_path, out_dir_name="outputs",
            validate_names=True, path_prefix=self.remote_path_prefix,
        )
        res = self._run_ssh(ssh_runtime.bootstrap_command(), input_text=json.dumps(launch.data), timeout_sec=120.0)
        _check_ssh_result(res)
        pid = ssh_runtime.parse_launch_pid(res.stdout, min_pid=2)
        if pid is None:
            raise SshInfraTransientError("Invalid SSH launch response")
        remote_id = f"{self.host}:{safe_job}:attempt-{attempt}"
        handle = Handle(
            provider=self.name, sku=self.sku_name, pool=self.pool_name,
            job_id=spec.job_id, attempt=attempt, remote_id=remote_id, workdir=run_dir,
            extra={
                "host": self.host, "port": self.port, "run_dir": run_dir, "pid": pid,
                "out_dir": f"{run_dir}/outputs", "log_path": f"{run_dir}/run.log",
                "pull_globs": list(spec.extra.get("pull_globs") or []),
                "code_staged": launch.code_staged, "rclone_staged": launch.rclone_staged,
            },
        )
        with self._lock:
            self._runs[remote_id] = TrackedSshRun(run_dir=run_dir, pid=pid)
        return handle

    def _resolve_run_dir(self, h: Handle) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                return tracked.run_dir
        return str(h.extra.get("run_dir") or h.workdir or "")

    def poll(self, h: Handle) -> AttemptStatus:
        elapsed = max(0.0, (utc_now() - h.started_at).total_seconds())
        try:
            res = self._run_ssh(ssh_runtime.poll_command(self._resolve_run_dir(h), script=_REMOTE_POLL_PY))
            _check_ssh_result(res)
            payload = json.loads(res.stdout)
            if not isinstance(payload, dict):
                raise ValueError("expected poll object")
        except SshHostProviderError as exc:
            return AttemptStatus(state=AttemptState.FAILED, provider_signal=exc.provider_signal, elapsed_sec=elapsed, message=str(exc))
        except ValueError:
            return AttemptStatus(state=AttemptState.FAILED, provider_signal="transient_ssh_error", elapsed_sec=elapsed, message="Invalid SSH poll response")
        rc, alive, log_tail = ssh_runtime.poll_result(payload)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.log_tail = log_tail
                tracked.active = rc is None and alive
        telemetry = parse_colab_telemetry(payload.get("telemetry"))
        if rc is not None:
            return AttemptStatus(state=AttemptState.SUCCEEDED if rc == 0 else AttemptState.FAILED, exit_code=rc, elapsed_sec=elapsed, telemetry=telemetry)
        if alive:
            return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed, telemetry=telemetry)
        return AttemptStatus(state=AttemptState.FAILED, exit_code=1, provider_signal="preempted", elapsed_sec=elapsed, telemetry=telemetry, message="remote process exited without recording exit code")

    def logs(self, h: Handle, tail: int = 200) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            active = tracked.active if tracked else False
            text = tracked.log_tail if tracked else ""
        if active or not text:
            try:
                res = self._run_ssh(ssh_runtime.log_command(self._resolve_run_dir(h), tail))
                if res.returncode == 0 and res.stdout:
                    text = res.stdout
                    with self._lock:
                        if tracked is not None:
                            tracked.log_tail = text
            except SshHostProviderError:
                pass
        return ssh_runtime.tail_text(text, tail)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        out_dir = shlex.quote(f"{self._resolve_run_dir(h)}/outputs")
        res = self._run_ssh(f"if [ -d {out_dir} ]; then tar -C {out_dir} -czf - . | base64; fi", timeout_sec=120.0)
        _check_ssh_result(res)
        return ssh_runtime.fetch_tar_outputs(res, dest, h.extra.get("pull_globs") or [])

    def cancel(self, h: Handle) -> None:
        run_dir = self._resolve_run_dir(h)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            pid = tracked.pid if tracked else h.extra.get("pid")
        res = self._run_ssh(ssh_runtime.host_cancel_command(run_dir, pid))
        _check_ssh_result(res)
        with self._lock:
            if tracked is not None:
                tracked.active = False
                if res.stdout:
                    tracked.log_tail = res.stdout

    def reap_orphans(self) -> list[str]:
        with self._lock:
            active = [run.run_dir for run in self._runs.values() if run.active]
        res = self._run_ssh(ssh_runtime.reap_command(self.remote_runs_root, active, self.host), timeout_sec=120.0)
        _check_ssh_result(res)
        try:
            reaped = json.loads(res.stdout)
            if not isinstance(reaped, list) or any(not isinstance(item, str) for item in reaped):
                raise ValueError("expected run identifiers")
        except ValueError as exc:
            raise SshInfraTransientError("Invalid SSH orphan response") from exc
        return reaped

    def reconcile_usage(self) -> list[UsageEvent]:
        return []
