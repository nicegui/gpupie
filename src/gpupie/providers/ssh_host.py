from __future__ import annotations

import base64
import fnmatch
import io
import json
import os
import re
import shlex
import tarfile
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from gpupie.bundle import pack_workspace_bundle
from gpupie.ledger import PROVIDER_COOLDOWN_SKU
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    Lease,
    ProviderCaps,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)
from gpupie.providers.gcp_vm import CommandResult, CommandRunner, SubprocessCommandRunner
from gpupie.router import compute_shadow_rate, gpu_matches
from gpupie.telemetry import build_colab_telemetry_wrapper, parse_colab_telemetry

_URGENCY_ALPHA = {"batch": 0.0001, "interactive": 0.001}
_AUTH_MARKERS = (
    "permission denied",
    "publickey",
    "authentication failed",
    "host key verification failed",
    "too many authentication failures",
)

_REMOTE_BOOTSTRAP_PY = """
import base64, io, json, os, pathlib, subprocess, sys, tarfile

payload = json.load(sys.stdin)
run_dir = pathlib.Path(payload["run_dir"]).resolve()
code_dir = run_dir / "code"
for directory in (run_dir, code_dir, run_dir / "in", run_dir / "outputs", run_dir / "ckpt"):
    directory.mkdir(parents=True, exist_ok=True)
bundle = payload.get("code_bundle_b64")
if bundle:
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle)), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.replace("\\\\", "/")
            rel = pathlib.PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or member.issym() or member.islnk():
                continue
            target = (code_dir / rel).resolve()
            if not target.is_relative_to(code_dir):
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                source = archive.extractfile(member)
                if source is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read())
                    target.chmod(member.mode & 0o777)
if payload.get("rclone_conf_b64"):
    config = run_dir / ".rclone.conf"
    with os.fdopen(os.open(config, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        os.chmod(config, 0o600)
        stream.write(base64.b64decode(payload["rclone_conf_b64"]))
script = run_dir / "launch.sh"
script.write_text(payload["script_body"], encoding="utf-8")
script.chmod(0o700)
(run_dir / ".gpupie_telemetry.json").write_text("{}", encoding="utf-8")
proc = subprocess.Popen(
    ["bash", str(script)],
    cwd=str(code_dir if bundle else run_dir),
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
(run_dir / ".pid").write_text(str(proc.pid), encoding="utf-8")
print(json.dumps({"pid": proc.pid}))
""".strip()

_REMOTE_POLL_PY = """
import json, os, pathlib, sys

run_dir = pathlib.Path(sys.argv[1])
tail = int(sys.argv[2])
rc = None
try:
    value = json.loads((run_dir / "rc.json").read_text())["exit_code"]
    if isinstance(value, int) and not isinstance(value, bool):
        rc = value
except (OSError, ValueError, KeyError, TypeError):
    pass
if rc is None:
    try:
        rc = int((run_dir / ".exit_code").read_text().strip())
    except (OSError, ValueError):
        pass
alive = False
try:
    pid = int((run_dir / ".pid").read_text().strip())
    if pid > 1:
        try:
            os.kill(pid, 0)
            alive = True
        except PermissionError:
            alive = True
except (OSError, ValueError):
    pass
telemetry = {}
try:
    telemetry = json.loads((run_dir / ".gpupie_telemetry.json").read_text())
except (OSError, ValueError):
    pass
log_tail = ""
try:
    lines = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    log_tail = "\\n".join(lines[-tail:] if tail > 0 else lines)
except OSError:
    pass
print(json.dumps({"exit_code": rc, "alive": alive, "telemetry": telemetry, "log_tail": log_tail}))
""".strip()

_REMOTE_REAP_PY = """
import json, os, pathlib, signal, sys, time

root = pathlib.Path(sys.argv[1])
active = {pathlib.Path(path).resolve() for path in json.loads(sys.argv[2])}
host = sys.argv[3]
reaped = []
for pid_path in sorted(root.glob("*/*/.pid")):
    run_dir = pid_path.parent
    if run_dir.resolve() in active or (run_dir / "rc.json").exists() or (run_dir / ".exit_code").exists():
        continue
    try:
        pid = int(pid_path.read_text().strip())
        if pid <= 1:
            continue
        os.kill(pid, 0)
        os.killpg(pid, signal.SIGTERM)
    except (OSError, ValueError):
        continue
    time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    reaped.append(f"{host}:{run_dir.parent.name}:{run_dir.name}")
print(json.dumps(reaped))
""".strip()


class SshHostProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        failure_class: FailureClass = FailureClass.INFRA_TRANSIENT,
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


@dataclass
class _TrackedSshRun:
    run_dir: str
    pid: int
    active: bool = True
    log_tail: str = ""


class SshHostProvider:
    name = "ssh_host"

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        pool_name: str | None = None,
        sku_name: str | None = None,
        gpu: str | None = None,
        vram_gb: int | None = None,
        gpus: int = 1,
        cpu_cores: float | None = None,
        mem_gb: float | None = None,
        max_slots: int | None = None,
        units_per_hour: float = 0.0,
        setup_sec: int = 5,
        speed_factor: float = 0.8,
        max_runtime_minutes: int = 1440,
        remote_runs_root: str = "/tmp/gpupie_runs",
        remote_path_prefix: str | None = None,
        rclone_config_path: str | Path | None = None,
        ssh_bin: str = "ssh",
        runner: CommandRunner | Callable[..., CommandResult] | None = None,
    ) -> None:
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
        self.remote_path_prefix = (
            remote_path_prefix
            if remote_path_prefix is not None
            else os.environ.get("GPUPIE_SSH_PATH_PREFIX", "")
        ).strip()
        self.rclone_config_path = (
            rclone_config_path if rclone_config_path is not None
            else os.environ.get("GPUPIE_RCLONE_CONFIG") or os.environ.get("RCLONE_CONFIG")
        )
        self.ssh_bin = ssh_bin
        self.runner = runner if runner is not None else SubprocessCommandRunner()
        self._runs: dict[str, _TrackedSshRun] = {}
        self._lock = threading.Lock()

    def _build_ssh_cmd(self, remote_command: str) -> list[str]:
        if not self.host:
            raise SshInfraTransientError(
                "GPUPIE_SSH_HOST is not configured", provider_signal="transient_ssh_host_missing"
            )
        cmd = [
            self.ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        ]
        if self.port is not None:
            cmd.extend(["-p", str(self.port)])
        return [*cmd, self.host, remote_command]

    def _run_ssh(
        self, remote_command: str, *, input_text: str | None = None, timeout_sec: float = 30.0
    ) -> CommandResult:
        cmd = self._build_ssh_cmd(remote_command)
        if isinstance(self.runner, CommandRunner):
            return self.runner.run(cmd, env=None, input_text=input_text, timeout_sec=timeout_sec)
        return self.runner(cmd, env=None, input_text=input_text, timeout_sec=timeout_sec)

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[SkuSpec(
                sku=self.sku_name,
                pool=self.pool_name,
                gpu=self.gpu,
                vram_gb=self.vram_gb,
                gpus=self.gpus,
                cpu_cores=self.cpu_cores,
                mem_gb=self.mem_gb,
                max_runtime_minutes=self.max_runtime_minutes,
                units_per_hour=self.units_per_hour,
                setup_sec=self.setup_sec,
                speed_factor=self.speed_factor,
                extra={"host": self.host, "port": self.port},
            )],
            supports_checkpoint=True,
            extra={"host": self.host, "port": self.port},
        )

    def quote(self, spec: JobSpec, state: QuotaState, now: datetime | None = None) -> Quote | Reject:
        ts = now or utc_now()

        def reject(reason: RejectReason, detail: str) -> Reject:
            return Reject(provider=self.name, sku=self.sku_name, pool=self.pool_name, reason=reason, detail=detail)

        if self.name in state.circuit_broken:
            return reject(RejectReason.COOLDOWN, "provider circuit-broken after auth failure")
        for sku in (PROVIDER_COOLDOWN_SKU, self.sku_name):
            cooldown = state.cooldowns.get((self.name, sku))
            if cooldown is not None and cooldown.until > ts:
                return reject(RejectReason.COOLDOWN, f"cooldown until {cooldown.until.isoformat()}")
        slot = state.slots.get(self.name)
        active, limit = (slot.active, slot.limit) if slot is not None else (0, self.max_slots)
        if limit <= 0 or active >= limit:
            return reject(RejectReason.NO_SLOT, f"slots full ({active}/{limit})")
        if not gpu_matches(spec.resources.gpu, self.gpu):
            return reject(RejectReason.UNSUPPORTED, f"requested gpu={spec.resources.gpu}, sku has {self.gpu}")
        if self.gpus < spec.resources.gpus:
            return reject(RejectReason.UNSUPPORTED, f"requested {spec.resources.gpus} GPUs, sku has {self.gpus}")
        if self.vram_gb < spec.resources.min_vram_gb:
            return reject(RejectReason.VRAM, f"sku vram {self.vram_gb}GB < {spec.resources.min_vram_gb}GB")
        if self.cpu_cores > 0 and self.cpu_cores < spec.resources.cpu:
            return reject(RejectReason.INSUFFICIENT_CPU, f"sku cpu_cores {self.cpu_cores} < {spec.resources.cpu}")
        if self.mem_gb > 0 and self.mem_gb < spec.resources.mem_gb:
            return reject(RejectReason.INSUFFICIENT_MEM, f"sku mem_gb {self.mem_gb}GB < {spec.resources.mem_gb}GB")
        runtime_cap = self.max_runtime_minutes * (1.0 if spec.checkpointable else 0.8)
        if spec.max_minutes > runtime_cap:
            return reject(RejectReason.RUNTIME_LIMIT, f"max_minutes {spec.max_minutes} > cap {runtime_cap}")
        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        est_run_sec = max(1, int(est_minutes * 60 / max(self.speed_factor, 0.05)))
        est_start_sec = max(0, self.setup_sec)
        est_cost_units = round((est_start_sec + est_run_sec) / 3600 * self.units_per_hour, 6)
        est_cash_usd = 0.0
        pool = state.pools.get(self.pool_name)
        if pool is not None:
            if pool.exhausted_until is not None and pool.exhausted_until > ts:
                return reject(RejectReason.POOL_EMPTY, f"pool exhausted until {pool.exhausted_until.isoformat()}")
            if pool.unit != "none" and pool.remaining <= est_cost_units * 1.2:
                return reject(RejectReason.POOL_EMPTY, f"remaining {pool.remaining} <= required {est_cost_units * 1.2}")
            if pool.is_cash:
                cash_rate = pool.cash_equiv_rate if pool.cash_equiv_rate > 0 else (1.0 if pool.unit == "usd" else 0.0)
                est_cash_usd = round(est_cost_units * cash_rate, 6)
                if est_cash_usd > spec.max_cash_usd:
                    return reject(RejectReason.CASH_CAP, f"est_cash_usd {est_cash_usd} > max_cash_usd {spec.max_cash_usd}")
            shadow_rate, rate_reason = compute_shadow_rate(pool, ts)
            shadow_cost_usd = round(est_cost_units * shadow_rate, 6)
        else:
            if self.units_per_hour > 0:
                return reject(RejectReason.POOL_EMPTY, "metered ssh pool is not configured")
            shadow_cost_usd = 0.0
            rate_reason = "untracked free ssh pool (lambda=0)"
        return Quote(
            provider=self.name,
            sku=self.sku_name,
            pool=self.pool_name,
            est_cost_units=est_cost_units,
            shadow_cost_usd=shadow_cost_usd,
            est_cash_usd=est_cash_usd,
            est_start_sec=est_start_sec,
            est_run_sec=est_run_sec,
            score=shadow_cost_usd + _URGENCY_ALPHA[spec.urgency] * (est_start_sec + est_run_sec),
            vram_gb=self.vram_gb,
            reasons=[rate_reason],
            extra={"host": self.host, "port": self.port},
        )

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        safe_job = re.sub(r"[^A-Za-z0-9._-]+", "-", spec.job_id).strip("-.") or "job"
        run_dir = f"{self.remote_runs_root}/{safe_job}/attempt-{attempt}"
        code_dir = f"{run_dir}/code"
        rclone_path = f"{run_dir}/.rclone.conf"
        code_bundle_b64 = ""
        code_path = Path(spec.code.uri).expanduser()
        if not (spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle")) and code_path.is_dir():
            bundle = pack_workspace_bundle(
                code_path,
                extra_packages=spec.code.extra.get("extra_packages"),
                include_paths=spec.code.extra.get("include_paths"),
                extra_exclude_dirs=spec.code.extra.get("exclude_dirs"),
                exclude_globs=spec.code.extra.get("exclude_globs"),
            )
            code_bundle_b64 = base64.b64encode(bundle).decode("ascii")
        env = spec.extra.get("env")
        env_vars = {str(key): str(value) for key, value in env.items()} if isinstance(env, Mapping) else {}
        if any(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) is None for key in env_vars):
            raise ValueError("Invalid environment variable name")
        env_vars.update({
            "MAGPIE_IN": f"{run_dir}/in",
            "MAGPIE_OUT": f"{run_dir}/outputs",
            "MAGPIE_CKPT": f"{run_dir}/ckpt",
            "MAGPIE_JOB_ID": spec.job_id,
            "MAGPIE_ATTEMPT": str(attempt),
            "MAGPIE_DEADLINE": str(int(utc_now().timestamp()) + spec.max_minutes * 60),
        })
        rclone_bytes = b""
        if self.rclone_config_path:
            rclone_candidate = Path(self.rclone_config_path).expanduser()
            if rclone_candidate.is_file():
                rclone_bytes = rclone_candidate.read_bytes()
        if rclone_bytes:
            env_vars["RCLONE_CONFIG"] = rclone_path
        exports = [f"export {key}={shlex.quote(value)}" for key, value in sorted(env_vars.items())]
        if self.remote_path_prefix:
            exports.append(f'export PATH={shlex.quote(self.remote_path_prefix)}:"${{PATH:-}}"')
        if code_bundle_b64:
            exports.append(f'export PYTHONPATH={shlex.quote(code_dir)}:"${{PYTHONPATH:-}}"')
        wrapped = build_colab_telemetry_wrapper(
            shlex.join(spec.entry),
            telemetry_path=f"{run_dir}/.gpupie_telemetry.json",
            log_path=f"{run_dir}/run.log",
            rc_path=f"{run_dir}/.exit_code",
            cleanup_path=rclone_path if rclone_bytes else None,
        )
        rc_tmp = shlex.quote(f"{run_dir}/rc.json.tmp")
        script = "\n".join([
            "set -u",
            *exports,
            f"cd {shlex.quote(code_dir if code_bundle_b64 else run_dir)}",
            wrapped,
            f"printf '{{\"exit_code\": %s}}\\n' \"$rc\" > {rc_tmp}",
            f"mv {rc_tmp} {shlex.quote(f'{run_dir}/rc.json')}",
            "",
        ])
        payload = {
            "run_dir": run_dir,
            "code_bundle_b64": code_bundle_b64,
            "rclone_conf_b64": base64.b64encode(rclone_bytes).decode("ascii"),
            "script_body": script,
        }
        res = self._run_ssh(
            f"python3 -c {shlex.quote(_REMOTE_BOOTSTRAP_PY)}",
            input_text=json.dumps(payload),
            timeout_sec=120.0,
        )
        _check_ssh_result(res)
        try:
            pid = json.loads(res.stdout)["pid"]
            if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
                raise ValueError("invalid pid")
        except (ValueError, KeyError, TypeError) as exc:
            raise SshInfraTransientError("Invalid SSH launch response") from exc
        remote_id = f"{self.host}:{safe_job}:attempt-{attempt}"
        handle = Handle(
            provider=self.name, sku=self.sku_name, pool=self.pool_name,
            job_id=spec.job_id, attempt=attempt, remote_id=remote_id, workdir=run_dir,
            extra={
                "host": self.host, "port": self.port, "run_dir": run_dir, "pid": pid,
                "out_dir": f"{run_dir}/outputs", "log_path": f"{run_dir}/run.log",
                "pull_globs": list(spec.extra.get("pull_globs") or []),
                "code_staged": bool(code_bundle_b64), "rclone_staged": bool(rclone_bytes),
            },
        )
        with self._lock:
            self._runs[remote_id] = _TrackedSshRun(run_dir=run_dir, pid=pid)
        return handle

    def _resolve_run_dir(self, h: Handle) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                return tracked.run_dir
        return str(h.extra.get("run_dir") or h.workdir or "")

    def poll(self, h: Handle) -> AttemptStatus:
        elapsed = max(0.0, (utc_now() - h.started_at).total_seconds())
        command = f"python3 -c {shlex.quote(_REMOTE_POLL_PY)} {shlex.quote(self._resolve_run_dir(h))} 200"
        try:
            res = self._run_ssh(command)
            _check_ssh_result(res)
            payload = json.loads(res.stdout)
            if not isinstance(payload, dict):
                raise ValueError("expected poll object")
        except SshHostProviderError as exc:
            return AttemptStatus(
                state=AttemptState.FAILED, provider_signal=exc.provider_signal,
                elapsed_sec=elapsed, message=str(exc),
            )
        except ValueError:
            return AttemptStatus(
                state=AttemptState.FAILED, provider_signal="transient_ssh_error",
                elapsed_sec=elapsed, message="Invalid SSH poll response",
            )
        rc = payload.get("exit_code")
        if not isinstance(rc, int) or isinstance(rc, bool):
            rc = None
        alive = bool(payload.get("alive"))
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.log_tail = str(payload.get("log_tail") or "")
                tracked.active = rc is None and alive
        telemetry = parse_colab_telemetry(payload.get("telemetry"))
        if rc is not None:
            return AttemptStatus(
                state=AttemptState.SUCCEEDED if rc == 0 else AttemptState.FAILED,
                exit_code=rc, elapsed_sec=elapsed, telemetry=telemetry,
            )
        if alive:
            return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed, telemetry=telemetry)
        return AttemptStatus(
            state=AttemptState.FAILED, exit_code=1, provider_signal="preempted",
            elapsed_sec=elapsed, telemetry=telemetry,
            message="remote process exited without recording exit code",
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            active = tracked.active if tracked else False
            text = tracked.log_tail if tracked else ""
        if active or not text:
            path = shlex.quote(f"{self._resolve_run_dir(h)}/run.log")
            read_cmd = f"tail -n {int(tail)} {path}" if tail > 0 else f"cat {path}"
            try:
                res = self._run_ssh(f"if [ -f {path} ]; then {read_cmd}; fi")
                if res.returncode == 0 and res.stdout:
                    text = res.stdout
                    with self._lock:
                        if tracked is not None:
                            tracked.log_tail = text
            except SshHostProviderError:
                pass
        lines = text.splitlines()
        return "\n".join(lines[-tail:] if tail > 0 else lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        out_dir = shlex.quote(f"{self._resolve_run_dir(h)}/outputs")
        res = self._run_ssh(
            f"if [ -d {out_dir} ]; then tar -C {out_dir} -czf - . | base64; fi",
            timeout_sec=120.0,
        )
        _check_ssh_result(res)
        if not res.stdout.strip():
            return []
        raw = base64.b64decode(res.stdout)
        dest_dir = Path(dest).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        pull_globs = h.extra.get("pull_globs") or []
        written: set[str] = set()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
            for member in archive.getmembers():
                rel = PurePosixPath(member.name.replace("\\", "/"))
                if member.issym() or member.islnk() or not member.isfile():
                    continue
                if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                    continue
                target = (dest_dir / rel).resolve()
                if not target.is_relative_to(dest_dir):
                    continue
                name = rel.as_posix()
                if pull_globs and not any(
                    fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel.name, pattern)
                    for pattern in pull_globs
                ):
                    continue
                source = archive.extractfile(member)
                if source is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read())
                    written.add(name)
        return sorted(written)

    def cancel(self, h: Handle) -> None:
        run_dir = self._resolve_run_dir(h)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            pid = tracked.pid if tracked else h.extra.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1:
            load_pid = f"p={pid}"
        else:
            load_pid = f"p=$(cat {shlex.quote(f'{run_dir}/.pid')} 2>/dev/null)"
        log_path = shlex.quote(f"{run_dir}/run.log")
        command = (
            f"{load_pid}; case $p in ''|*[!0-9]*) ;; *) "
            'if [ "$p" -gt 1 ]; then kill -TERM -- -"$p" 2>/dev/null || true; '
            'sleep 1; kill -KILL -- -"$p" 2>/dev/null || true; fi ;; esac; '
            f"if [ -f {log_path} ]; then tail -n 200 {log_path}; fi"
        )
        res = self._run_ssh(f"bash -c {shlex.quote(command)}")
        _check_ssh_result(res)
        with self._lock:
            if tracked is not None:
                tracked.active = False
                if res.stdout:
                    tracked.log_tail = res.stdout

    def reap_orphans(self) -> list[str]:
        with self._lock:
            active = [run.run_dir for run in self._runs.values() if run.active]
        command = shlex.join([
            "python3", "-c", _REMOTE_REAP_PY, self.remote_runs_root,
            json.dumps(active), self.host,
        ])
        res = self._run_ssh(command, timeout_sec=120.0)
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
