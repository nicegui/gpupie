from __future__ import annotations

import base64
import fnmatch
import json
import os
import re
import shlex
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from gpupie.bundle import pack_workspace_bundle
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
from gpupie.router import compute_shadow_rate
from gpupie.telemetry import build_colab_telemetry_wrapper, parse_colab_telemetry

GCP_VM_DEFAULT_PROJECT = "my-gcp-project"
GCP_VM_DEFAULT_ZONE = "us-central1-c"
GCP_VM_DEFAULT_INSTANCE = "gpupie-l4"
GCP_VM_DEFAULT_POOL_NAME = "gcp-cash"
GCP_VM_DEFAULT_SKU_NAME = "gcp-l4"
GCP_VM_DEFAULT_GPU = "l4"
GCP_VM_DEFAULT_VRAM_GB = 24
GCP_VM_DEFAULT_GPUS = 1
GCP_VM_DEFAULT_CPU_CORES = 4.0
GCP_VM_DEFAULT_MEM_GB = 16.0
GCP_VM_DEFAULT_UNITS_PER_HOUR = 0.71
GCP_VM_DEFAULT_SETUP_SEC = 75
GCP_VM_DEFAULT_MAX_RUNTIME_MINUTES = 1440
GCP_VM_DEFAULT_MAX_SLOTS = 1
GCP_VM_DEFAULT_SSH_READY_TIMEOUT_SEC = 120.0
GCP_VM_DEFAULT_SSH_POLL_INTERVAL_SEC = 2.0
GCP_VM_REMOTE_RUNS_ROOT = "/tmp/gpupie_runs"

_URGENCY_ALPHA: dict[str, float] = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_STOPPED_VM_STATES: frozenset[str] = frozenset({"TERMINATED", "STOPPED", "SUSPENDED"})
_TRANSITION_VM_STATES: frozenset[str] = frozenset({"PROVISIONING", "STAGING", "STOPPING", "SUSPENDING"})

_AUTH_ERROR_MARKERS: tuple[str, ...] = (
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "unauthenticated",
    "reauth",
    "invalid_grant",
    "gcloud auth login",
    "do not have permission",
    "permission denied",
    "could not load the default credentials",
    "no active account",
)

_QUOTA_ERROR_MARKERS: tuple[str, ...] = (
    "quota",
    "billing",
    "limit exceeded",
    "insufficient_credits",
)

_CAPACITY_ERROR_MARKERS: tuple[str, ...] = (
    "zone_resource_pool_exhausted",
    "resource_pool_exhausted",
    "stockout",
    "does not have enough resources",
)

_PREEMPT_ERROR_MARKERS: tuple[str, ...] = (
    "preempt",
    "evict",
    "reclaimed",
)

_REMOTE_BOOTSTRAP_PY = """
import base64, io, json, os, pathlib, subprocess, sys, tarfile

def _safe_rel(raw):
    cleaned = str(raw).strip().replace("\\\\", "/").lstrip("/")
    if not cleaned:
        return None
    parts = pathlib.Path(cleaned).parts
    if any(p in ("", ".", "..") for p in parts):
        return None
    return pathlib.Path(*parts).as_posix()

payload = json.loads(sys.stdin.read())
run_dir = pathlib.Path(payload["run_dir"]).resolve()
code_dir = run_dir / "code"
in_dir = run_dir / "in"
out_dir = run_dir / "out"
ckpt_dir = run_dir / "ckpt"
for d in (run_dir, code_dir, in_dir, out_dir, ckpt_dir):
    d.mkdir(parents=True, exist_ok=True)

bundle_b64 = payload.get("code_bundle_b64") or ""
if bundle_b64:
    raw = base64.b64decode(bundle_b64.encode("ascii"))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        for member in tf.getmembers():
            rel = _safe_rel(member.name)
            if not rel:
                continue
            target = (code_dir / rel).resolve()
            try:
                target.relative_to(code_dir)
            except ValueError:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    target.write_bytes(src.read())
                    os.chmod(target, member.mode & 0o777)

rclone_b64 = payload.get("rclone_conf_b64") or ""
if rclone_b64:
    rclone_path = pathlib.Path(payload["rclone_path"])
    rclone_path.write_bytes(base64.b64decode(rclone_b64.encode("ascii")))
    os.chmod(rclone_path, 0o600)

launch_script = pathlib.Path(payload["launch_script_path"])
launch_script.write_text(payload["script_body"], encoding="utf-8")
os.chmod(launch_script, 0o700)

proc = subprocess.Popen(
    ["bash", str(launch_script)],
    cwd=str(code_dir if bundle_b64 else run_dir),
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path(payload["pid_path"]).write_text(str(proc.pid), encoding="utf-8")
print(json.dumps({"pid": proc.pid}))
""".strip()

_REMOTE_POLL_PY = """
import json, os, pathlib, sys

run_dir = pathlib.Path(sys.argv[1])
tail_n = int(sys.argv[2])
rc_path = run_dir / ".exit_code"
pid_path = run_dir / ".pid"
telemetry_path = run_dir / ".gpupie_telemetry.json"
log_path = run_dir / "run.log"

rc = None
if rc_path.is_file():
    raw_rc = rc_path.read_text(encoding="utf-8", errors="replace").strip()
    if raw_rc.lstrip("-").isdigit():
        rc = int(raw_rc)

alive = False
pid = None
if pid_path.is_file():
    raw_pid = pid_path.read_text(encoding="utf-8", errors="replace").strip()
    if raw_pid.isdigit():
        pid = int(raw_pid)
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False

telemetry = {}
if telemetry_path.is_file():
    try:
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        telemetry = {}

log_tail = ""
if log_path.is_file():
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    log_tail = "\\n".join(lines[-tail_n:]) if tail_n > 0 else "\\n".join(lines)

print(json.dumps({
    "exit_code": rc,
    "alive": alive,
    "pid": pid,
    "telemetry": telemetry,
    "log_tail": log_tail,
}))
""".strip()

_REMOTE_FETCH_OUTPUTS_PY = """
import base64, fnmatch, json, os, pathlib, sys

out_root = pathlib.Path(sys.argv[1]).resolve()
globs = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else []
files = {}
if out_root.is_dir():
    for dp, dns, fns in os.walk(out_root):
        dns.sort()
        for fn in sorted(fns):
            fp = pathlib.Path(dp) / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(out_root).as_posix()
            if globs and not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fn, pat) for pat in globs):
                continue
            files[rel] = base64.b64encode(fp.read_bytes()).decode("ascii")
print(json.dumps(files))
""".strip()


class GcpVmProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        failure_class: FailureClass = FailureClass.INFRA_TRANSIENT,
        provider_signal: str | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_class = failure_class
        self.provider_signal = provider_signal or failure_class.value.lower()


class AuthError(GcpVmProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider_signal: str = "auth_gcloud_rejected",
    ) -> None:
        super().__init__(message, failure_class=FailureClass.AUTH, provider_signal=provider_signal)


class InfraTransientError(GcpVmProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider_signal: str = "transient_gcloud_error",
    ) -> None:
        super().__init__(
            message,
            failure_class=FailureClass.INFRA_TRANSIENT,
            provider_signal=provider_signal,
        )


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


@runtime_checkable
class CommandRunner(Protocol):
    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        try:
            proc = subprocess.run(
                list(args),
                env=merged_env,
                input=input_text,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
            )
        except FileNotFoundError as exc:
            return CommandResult(returncode=127, stdout="", stderr=f"CLI not found: {exc}")
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CommandResult(returncode=124, stdout=stdout, stderr=stderr or "gcloud command timed out")


def _parse_bool_env(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    cleaned = raw.strip().lower()
    if cleaned in ("0", "false", "no", "off"):
        return False
    if cleaned in ("1", "true", "yes", "on"):
        return True
    return default


def _sanitize_path_segment(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw).strip()).strip("-.")
    return cleaned or "job"


def _safe_rel_output_path(raw: str) -> str | None:
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = Path(cleaned).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return Path(*parts).as_posix()


def _read_rclone_conf(rclone_config_path: str | Path | None) -> bytes | None:
    if not rclone_config_path:
        return None
    candidate = Path(rclone_config_path).expanduser()
    if not candidate.is_file():
        return None
    try:
        data = candidate.read_bytes()
    except OSError:
        return None
    return data if data else None


def _classify_gcloud_error(text: str) -> tuple[FailureClass, str]:
    lower = text.lower()
    if any(marker in lower for marker in _AUTH_ERROR_MARKERS):
        return FailureClass.AUTH, "auth_gcloud_rejected"
    if any(marker in lower for marker in _QUOTA_ERROR_MARKERS):
        return FailureClass.QUOTA_EXHAUSTED, "quota_gcloud_rejected"
    if any(marker in lower for marker in _CAPACITY_ERROR_MARKERS):
        return FailureClass.CAPACITY, "capacity_gcloud_rejected"
    if any(marker in lower for marker in _PREEMPT_ERROR_MARKERS):
        return FailureClass.PREEMPTED, "preempted"
    return FailureClass.INFRA_TRANSIENT, "transient_gcloud_error"


def _raise_for_gcloud_error(action: str, detail: str) -> None:
    failure_class, signal = _classify_gcloud_error(detail)
    message = f"gcloud {action} failed: {detail}"
    if failure_class == FailureClass.AUTH:
        raise AuthError(message, provider_signal=signal)
    if failure_class == FailureClass.INFRA_TRANSIENT:
        raise InfraTransientError(message, provider_signal=signal)
    raise GcpVmProviderError(message, failure_class=failure_class, provider_signal=signal)


@dataclass
class _TrackedVmRun:
    handle: Handle
    run_dir: str
    pid: int | None = None
    pull_globs: tuple[str, ...] = ()
    log_tail: str = ""
    active: bool = True
    pending_auto_stop: bool = False


class GcpVmProvider:
    name = "gcp_vm"

    def __init__(
        self,
        *,
        project: str | None = None,
        zone: str | None = None,
        instance: str | None = None,
        pool_name: str = GCP_VM_DEFAULT_POOL_NAME,
        sku_name: str = GCP_VM_DEFAULT_SKU_NAME,
        gpu: str = GCP_VM_DEFAULT_GPU,
        vram_gb: int = GCP_VM_DEFAULT_VRAM_GB,
        gpus: int = GCP_VM_DEFAULT_GPUS,
        cpu_cores: float = GCP_VM_DEFAULT_CPU_CORES,
        mem_gb: float = GCP_VM_DEFAULT_MEM_GB,
        units_per_hour: float = GCP_VM_DEFAULT_UNITS_PER_HOUR,
        setup_sec: int = GCP_VM_DEFAULT_SETUP_SEC,
        speed_factor: float = 1.0,
        max_runtime_minutes: int = GCP_VM_DEFAULT_MAX_RUNTIME_MINUTES,
        max_slots: int = GCP_VM_DEFAULT_MAX_SLOTS,
        use_iap: bool = True,
        auto_stop: bool | None = None,
        ssh_ready_timeout_sec: float = GCP_VM_DEFAULT_SSH_READY_TIMEOUT_SEC,
        ssh_poll_interval_sec: float = GCP_VM_DEFAULT_SSH_POLL_INTERVAL_SEC,
        gcloud_bin: str = "gcloud",
        rclone_config_path: str | Path | None = None,
        remote_runs_root: str = GCP_VM_REMOTE_RUNS_ROOT,
        runner: CommandRunner | Callable[..., CommandResult] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.project = (
            project
            if project is not None
            else (os.environ.get("GPUPIE_GCP_PROJECT", "").strip() or GCP_VM_DEFAULT_PROJECT)
        )
        self.zone = (
            zone
            if zone is not None
            else (os.environ.get("GPUPIE_GCP_ZONE", "").strip() or GCP_VM_DEFAULT_ZONE)
        )
        self.instance = (
            instance
            if instance is not None
            else (os.environ.get("GPUPIE_GCP_INSTANCE", "").strip() or GCP_VM_DEFAULT_INSTANCE)
        )
        self.pool_name = pool_name
        self.sku_name = sku_name
        self.gpu = gpu
        self.vram_gb = int(vram_gb)
        self.gpus = int(gpus)
        self.cpu_cores = float(cpu_cores)
        self.mem_gb = float(mem_gb)
        self.units_per_hour = float(units_per_hour)
        self.setup_sec = int(setup_sec)
        self.speed_factor = float(speed_factor)
        self.max_runtime_minutes = int(max_runtime_minutes)
        self.max_slots = int(max_slots)
        self.use_iap = bool(use_iap)
        self.auto_stop = (
            bool(auto_stop)
            if auto_stop is not None
            else _parse_bool_env(os.environ.get("GPUPIE_GCP_AUTO_STOP"), True)
        )
        self.ssh_ready_timeout_sec = float(ssh_ready_timeout_sec)
        self.ssh_poll_interval_sec = float(ssh_poll_interval_sec)
        self.gcloud_bin = gcloud_bin
        self.rclone_config_path = rclone_config_path
        self.remote_runs_root = remote_runs_root.rstrip("/") or GCP_VM_REMOTE_RUNS_ROOT
        self.runner: CommandRunner | Callable[..., CommandResult] = (
            runner if runner is not None else SubprocessCommandRunner()
        )
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._lock = threading.Lock()
        self._runs: dict[str, _TrackedVmRun] = {}

    def capabilities(self) -> ProviderCaps:
        sku = SkuSpec(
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
            extra={
                "unit": "usd",
                "preemptible": False,
                "project": self.project,
                "zone": self.zone,
                "instance": self.instance,
            },
        )
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[sku],
            supports_checkpoint=True,
            extra={
                "project": self.project,
                "zone": self.zone,
                "instance": self.instance,
                "auto_stop": self.auto_stop,
            },
        )

    def quote(self, spec: JobSpec, state: QuotaState, now: datetime | None = None) -> Quote | Reject:
        ts = now or utc_now()
        if self.name in state.circuit_broken:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.COOLDOWN,
                detail="provider circuit-broken after auth failure",
            )

        slot = state.slots.get(self.name)
        active_slots = slot.active if slot is not None else 0
        slot_limit = slot.limit if slot is not None else self.max_slots
        if slot_limit <= 0 or active_slots >= slot_limit:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.NO_SLOT,
                detail=f"slots full ({active_slots}/{slot_limit})",
            )

        req_gpu = spec.resources.gpu
        if req_gpu is not None and req_gpu not in ("none", self.gpu):
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested gpu={req_gpu}, sku has {self.gpu}",
            )

        if self.gpus < spec.resources.gpus:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested {spec.resources.gpus} GPUs, sku has {self.gpus}",
            )

        if self.vram_gb < spec.resources.min_vram_gb:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.VRAM,
                detail=f"sku vram {self.vram_gb}GB < min_vram_gb {spec.resources.min_vram_gb}GB",
            )

        if self.cpu_cores > 0 and spec.resources.cpu > self.cpu_cores:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.INSUFFICIENT_CPU,
                detail=f"sku cpu_cores {self.cpu_cores} < requested cpu {spec.resources.cpu}",
            )

        if self.mem_gb > 0 and spec.resources.mem_gb > self.mem_gb:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.INSUFFICIENT_MEM,
                detail=f"sku mem_gb {self.mem_gb}GB < requested mem_gb {spec.resources.mem_gb}GB",
            )

        if not spec.checkpointable and spec.max_minutes > self.max_runtime_minutes * 0.8:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} > 80% of cap {self.max_runtime_minutes}",
            )
        if spec.checkpointable and spec.max_minutes > self.max_runtime_minutes:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} > cap {self.max_runtime_minutes}",
            )

        cooldown = state.cooldowns.get((self.name, self.sku_name))
        if cooldown is not None and cooldown.until > ts:
            return Reject(
                provider=self.name,
                sku=self.sku_name,
                pool=self.pool_name,
                reason=RejectReason.COOLDOWN,
                detail=f"cooldown until {cooldown.until.isoformat()} ({cooldown.reason})",
            )

        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        est_run_sec = max(1, int((est_minutes * 60) / max(self.speed_factor, 0.05)))
        est_start_sec = max(0, self.setup_sec)
        est_cost_units = round(((est_run_sec + est_start_sec) / 3600.0) * self.units_per_hour, 6)

        pool = state.pools.get(self.pool_name)
        reasons: list[str] = []
        est_cash_usd = 0.0

        if pool is not None:
            if pool.exhausted_until is not None and pool.exhausted_until > ts:
                return Reject(
                    provider=self.name,
                    sku=self.sku_name,
                    pool=self.pool_name,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool exhausted until {pool.exhausted_until.isoformat()}",
                )

            if pool.unit != "none":
                required_with_margin = est_cost_units * 1.2
                if required_with_margin > 0 and pool.remaining <= required_with_margin:
                    return Reject(
                        provider=self.name,
                        sku=self.sku_name,
                        pool=self.pool_name,
                        reason=RejectReason.POOL_EMPTY,
                        detail=f"remaining {pool.remaining:.3f} {pool.unit} <= required {required_with_margin:.3f}",
                    )

            if pool.is_cash:
                cash_rate = pool.cash_equiv_rate if pool.cash_equiv_rate > 0 else (1.0 if pool.unit == "usd" else 0.0)
                est_cash_usd = round(est_cost_units * cash_rate, 6)
                if est_cash_usd > spec.max_cash_usd:
                    return Reject(
                        provider=self.name,
                        sku=self.sku_name,
                        pool=self.pool_name,
                        reason=RejectReason.CASH_CAP,
                        detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                    )

            shadow_rate, rate_reason = compute_shadow_rate(pool, ts)
            if pool.is_cash and shadow_rate == 0.0 and pool.unit == "usd":
                shadow_rate = 1.0
            shadow_cost_usd = round(est_cost_units * shadow_rate, 6)
            reasons.append(rate_reason)
        else:
            est_cash_usd = est_cost_units
            if est_cash_usd > spec.max_cash_usd:
                return Reject(
                    provider=self.name,
                    sku=self.sku_name,
                    pool=self.pool_name,
                    reason=RejectReason.CASH_CAP,
                    detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                )
            shadow_cost_usd = est_cash_usd
            reasons.append("cash overflow default (lambda=1.0000)")

        alpha = _URGENCY_ALPHA[spec.urgency]
        score = shadow_cost_usd + alpha * (est_start_sec + est_run_sec)
        reasons.append(f"rate=${self.units_per_hour:.2f}/h")
        reasons.append(f"instance={self.project}/{self.zone}/{self.instance}")
        reasons.append(f"est_total_sec={est_start_sec + est_run_sec}")

        return Quote(
            provider=self.name,
            sku=self.sku_name,
            pool=self.pool_name,
            est_cost_units=est_cost_units,
            shadow_cost_usd=shadow_cost_usd,
            est_cash_usd=est_cash_usd,
            est_start_sec=est_start_sec,
            est_run_sec=est_run_sec,
            score=score,
            vram_gb=self.vram_gb,
            reasons=reasons,
            extra={
                "project": self.project,
                "zone": self.zone,
                "instance": self.instance,
                "hourly_rate_usd": self.units_per_hour,
            },
        )

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        started_vm = self._ensure_vm_running()

        safe_job = _sanitize_path_segment(spec.job_id)
        run_dir = f"{self.remote_runs_root}/{safe_job}/attempt-{attempt}"
        code_dir = f"{run_dir}/code"
        in_dir = f"{run_dir}/in"
        out_dir = f"{run_dir}/out"
        ckpt_dir = f"{run_dir}/ckpt"
        log_path = f"{run_dir}/run.log"
        rc_path = f"{run_dir}/.exit_code"
        telemetry_path = f"{run_dir}/.gpupie_telemetry.json"
        pid_path = f"{run_dir}/.pid"
        rclone_path = f"{run_dir}/.rclone.conf"
        launch_script_path = f"{run_dir}/launch.sh"

        deadline_ts = int(time.time() + max(1, int(spec.max_minutes)) * 60)
        env_vars: dict[str, str] = {}
        extra_env = spec.extra.get("env")
        if isinstance(extra_env, Mapping):
            for key, value in extra_env.items():
                env_vars[str(key)] = str(value)
        env_vars.update(
            {
                "MAGPIE_IN": str(spec.extra.get("magpie_in") or in_dir),
                "MAGPIE_OUT": str(spec.extra.get("magpie_out") or out_dir),
                "MAGPIE_CKPT": str(spec.extra.get("magpie_ckpt") or ckpt_dir),
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
        )

        code_bundle_b64 = ""
        skip_code_bundle = bool(
            spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle")
        )
        code_uri = (spec.code.uri or "").strip()
        if not skip_code_bundle and code_uri:
            code_path = Path(code_uri).expanduser()
            if code_path.is_dir():
                raw_extra_packages = spec.code.extra.get("extra_packages")
                extra_packages = (
                    raw_extra_packages if isinstance(raw_extra_packages, Mapping) else None
                )
                raw_include_paths = spec.code.extra.get("include_paths")
                include_paths = (
                    list(raw_include_paths)
                    if isinstance(raw_include_paths, (list, tuple))
                    else None
                )
                raw_exclude_dirs = spec.code.extra.get("exclude_dirs")
                extra_exclude_dirs = (
                    list(raw_exclude_dirs)
                    if isinstance(raw_exclude_dirs, (list, tuple))
                    else None
                )
                raw_exclude_globs = spec.code.extra.get("exclude_globs")
                exclude_globs = (
                    list(raw_exclude_globs)
                    if isinstance(raw_exclude_globs, (list, tuple))
                    else None
                )
                bundle_bytes = pack_workspace_bundle(
                    code_path,
                    extra_packages=extra_packages,
                    include_paths=include_paths,
                    extra_exclude_dirs=extra_exclude_dirs,
                    exclude_globs=exclude_globs,
                )
                code_bundle_b64 = base64.b64encode(bundle_bytes).decode("ascii")

        rclone_conf_b64 = ""
        rclone_override = (
            spec.extra.get("rclone_config_path")
            or spec.extra.get("rclone_config")
            or spec.extra.get("rclone_conf_path")
        )
        rclone_cfg_path = rclone_override if rclone_override is not None else self.rclone_config_path
        raw_rclone_conf = spec.extra.get("rclone_conf")
        rclone_bytes: bytes | None = None
        if isinstance(raw_rclone_conf, bytes) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf
        elif isinstance(raw_rclone_conf, str) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf.encode("utf-8")
        else:
            rclone_bytes = _read_rclone_conf(rclone_cfg_path)
        if rclone_bytes:
            rclone_conf_b64 = base64.b64encode(rclone_bytes).decode("ascii")
            env_vars["RCLONE_CONFIG"] = rclone_path

        export_lines = [f"export {key}={shlex.quote(val)}" for key, val in sorted(env_vars.items())]
        if code_bundle_b64:
            export_lines.append(f'export PYTHONPATH={shlex.quote(code_dir)}:"${{PYTHONPATH:-}}"')
        inner_cmd = shlex.join(list(spec.entry))
        wrapped_cmd = build_colab_telemetry_wrapper(
            inner_cmd,
            telemetry_path=telemetry_path,
            log_path=log_path,
            rc_path=rc_path,
            cleanup_path=rclone_path if rclone_conf_b64 else None,
        )
        script_body = "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -u",
                *export_lines,
                f"cd {shlex.quote(code_dir if code_bundle_b64 else run_dir)}",
                wrapped_cmd,
                "",
            ]
        )

        payload = json.dumps(
            {
                "run_dir": run_dir,
                "code_bundle_b64": code_bundle_b64,
                "rclone_conf_b64": rclone_conf_b64,
                "rclone_path": rclone_path,
                "launch_script_path": launch_script_path,
                "script_body": script_body,
                "pid_path": pid_path,
            },
            separators=(",", ":"),
        )

        try:
            ssh_res = self._run_ssh(
                f"python3 -c {shlex.quote(_REMOTE_BOOTSTRAP_PY)}",
                input_text=payload,
                timeout_sec=120.0,
            )
            if ssh_res.returncode != 0:
                detail = (ssh_res.stderr or ssh_res.stdout or f"exit code {ssh_res.returncode}").strip()
                _raise_for_gcloud_error("ssh launch", detail)
        except Exception:
            if started_vm:
                self._maybe_stop_vm()
            raise

        pid = self._parse_launch_pid(ssh_res.stdout)
        pull_globs = tuple(str(g).strip() for g in (spec.extra.get("pull_globs") or []) if str(g).strip())
        remote_id = f"{self.project}/{self.zone}/{self.instance}:{safe_job}:a{attempt}"
        handle = Handle(
            provider=self.name,
            sku=self.sku_name,
            pool=self.pool_name,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=remote_id,
            started_at=utc_now(),
            workdir=run_dir,
            extra={
                "project": self.project,
                "zone": self.zone,
                "instance": self.instance,
                "run_dir": run_dir,
                "pid": pid,
                "pull_globs": list(pull_globs),
                "code_staged": bool(code_bundle_b64),
                "rclone_staged": bool(rclone_conf_b64),
            },
        )
        with self._lock:
            self._runs[remote_id] = _TrackedVmRun(
                handle=handle,
                run_dir=run_dir,
                pid=pid,
                pull_globs=pull_globs,
                active=True,
                pending_auto_stop=False,
            )
        return handle

    def poll(self, h: Handle) -> AttemptStatus:
        run_dir = self._resolve_run_dir(h)
        elapsed_sec = max(0.0, (utc_now() - h.started_at).total_seconds())
        remote_cmd = f"python3 -c {shlex.quote(_REMOTE_POLL_PY)} {shlex.quote(run_dir)} 200"
        res = self._run_ssh(remote_cmd, timeout_sec=30.0)
        if res.returncode != 0:
            vm_status = self._describe_vm_status_safe()
            if vm_status in _STOPPED_VM_STATES:
                with self._lock:
                    tracked = self._runs.get(h.remote_id)
                    if tracked is not None:
                        tracked.active = False
                        tracked.pending_auto_stop = False
                return AttemptStatus(
                    state=AttemptState.FAILED,
                    exit_code=None,
                    provider_signal="preempted",
                    elapsed_sec=elapsed_sec,
                    message=f"GCP VM {self.instance} stopped unexpectedly ({vm_status})",
                )
            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            _, signal = _classify_gcloud_error(detail)
            with self._lock:
                tracked = self._runs.get(h.remote_id)
                if tracked is not None:
                    tracked.active = False
                    tracked.pending_auto_stop = False
            self._maybe_stop_vm()
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal=signal,
                elapsed_sec=elapsed_sec,
                message=f"gcloud ssh poll failed: {detail}",
            )

        payload = self._parse_json_object(res.stdout)
        raw_rc = payload.get("exit_code")
        alive = bool(payload.get("alive"))
        telemetry = parse_colab_telemetry(payload.get("telemetry"))
        log_tail = str(payload.get("log_tail") or "")

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and log_tail:
                tracked.log_tail = log_tail

        if isinstance(raw_rc, int) and not isinstance(raw_rc, bool):
            if raw_rc == 0:
                with self._lock:
                    tracked = self._runs.get(h.remote_id)
                    if tracked is not None:
                        tracked.active = False
                        tracked.pending_auto_stop = True
                return AttemptStatus(
                    state=AttemptState.SUCCEEDED,
                    exit_code=0,
                    elapsed_sec=elapsed_sec,
                    telemetry=telemetry,
                )

            with self._lock:
                tracked = self._runs.get(h.remote_id)
                if tracked is not None:
                    tracked.active = False
                    tracked.pending_auto_stop = False
            self._maybe_stop_vm()
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=raw_rc,
                elapsed_sec=elapsed_sec,
                message=f"remote command exited with code {raw_rc}",
                telemetry=telemetry,
            )

        if alive:
            return AttemptStatus(
                state=AttemptState.RUNNING,
                elapsed_sec=elapsed_sec,
                telemetry=telemetry,
            )

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.active = False
                tracked.pending_auto_stop = False
        self._maybe_stop_vm()
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=1,
            provider_signal="preempted",
            elapsed_sec=elapsed_sec,
            message="remote process exited without recording exit code",
            telemetry=telemetry,
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            is_active = tracked.active if tracked is not None else False
            cached = tracked.log_tail if tracked is not None else ""

        text = cached
        if is_active:
            run_dir = self._resolve_run_dir(h)
            log_path = f"{run_dir}/run.log"
            cmd = (
                f"if [ -f {shlex.quote(log_path)} ]; then tail -n {int(tail)} {shlex.quote(log_path)}; fi"
                if tail > 0
                else f"if [ -f {shlex.quote(log_path)} ]; then cat {shlex.quote(log_path)}; fi"
            )
            res = self._run_ssh(cmd, timeout_sec=30.0)
            if res.returncode == 0 and res.stdout:
                text = res.stdout
                with self._lock:
                    tracked = self._runs.get(h.remote_id)
                    if tracked is not None:
                        tracked.log_tail = text

        if not text:
            return ""
        lines = text.splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        run_dir = self._resolve_run_dir(h)
        out_dir = f"{run_dir}/out"
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            pull_globs = (
                list(tracked.pull_globs)
                if tracked is not None and tracked.pull_globs
                else [str(g).strip() for g in (h.extra.get("pull_globs") or []) if str(g).strip()]
            )

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        written: list[str] = []

        try:
            remote_cmd = (
                f"python3 -c {shlex.quote(_REMOTE_FETCH_OUTPUTS_PY)} "
                f"{shlex.quote(out_dir)} {shlex.quote(json.dumps(pull_globs))}"
            )
            res = self._run_ssh(remote_cmd, timeout_sec=120.0)
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
                _raise_for_gcloud_error("ssh fetch_outputs", detail)

            files_map = self._parse_json_object(res.stdout)
            for raw_rel in sorted(files_map):
                b64_val = files_map[raw_rel]
                if not isinstance(b64_val, str):
                    continue
                safe_rel = _safe_rel_output_path(str(raw_rel))
                if not safe_rel:
                    continue
                if pull_globs and not any(
                    fnmatch.fnmatch(safe_rel, pat) or fnmatch.fnmatch(Path(safe_rel).name, pat)
                    for pat in pull_globs
                ):
                    continue
                target = (dest_resolved / safe_rel).resolve()
                try:
                    target.relative_to(dest_resolved)
                except ValueError:
                    continue
                try:
                    content = base64.b64decode(b64_val.encode("ascii"), validate=True)
                except Exception:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                written.append(safe_rel)
            return written
        finally:
            with self._lock:
                tracked = self._runs.get(h.remote_id)
                if tracked is not None:
                    tracked.active = False
                    tracked.pending_auto_stop = False
            self._maybe_stop_vm()

    def cancel(self, h: Handle) -> None:
        run_dir = self._resolve_run_dir(h)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            pid = tracked.pid if tracked is not None else h.extra.get("pid")

        log_path = f"{run_dir}/run.log"
        pid_path = f"{run_dir}/.pid"
        kill_parts: list[str] = []
        if isinstance(pid, int) and pid > 0:
            kill_parts.append(
                f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null || true; "
                f"sleep 1; kill -KILL -{pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null || true"
            )
        else:
            kill_parts.append(
                f"if [ -f {shlex.quote(pid_path)} ]; then "
                f"p=$(cat {shlex.quote(pid_path)}); "
                f"kill -TERM -$p 2>/dev/null || kill -TERM $p 2>/dev/null || true; "
                f"sleep 1; kill -KILL -$p 2>/dev/null || kill -KILL $p 2>/dev/null || true; fi"
            )
        kill_parts.append(
            f"if [ -f {shlex.quote(log_path)} ]; then tail -n 200 {shlex.quote(log_path)}; fi"
        )
        res = self._run_ssh("; ".join(kill_parts), timeout_sec=30.0)

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                if res.returncode == 0 and res.stdout:
                    tracked.log_tail = res.stdout
                tracked.active = False
                tracked.pending_auto_stop = False

        self._maybe_stop_vm()

    def reap_orphans(self) -> list[str]:
        status = self._describe_vm_status()
        if status != "RUNNING":
            return []
        with self._lock:
            has_tracked = any(run.active or run.pending_auto_stop for run in self._runs.values())
        if has_tracked:
            return []
        stop_res = self._run_cmd(
            [
                self.gcloud_bin,
                "compute",
                "instances",
                "stop",
                self.instance,
                "--project",
                self.project,
                "--zone",
                self.zone,
                "--quiet",
            ],
            timeout_sec=180.0,
        )
        if stop_res.returncode == 0:
            return [f"{self.project}/{self.zone}/{self.instance}"]
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        status = self._describe_vm_status()
        if not status:
            raise InfraTransientError(
                f"gcloud instances describe returned empty status for {self.instance}",
                provider_signal="transient_empty_status",
            )
        return []

    def _run_cmd(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        if isinstance(self.runner, CommandRunner):
            return self.runner.run(args, env=env, input_text=input_text, timeout_sec=timeout_sec)
        return self.runner(list(args), env=env, input_text=input_text, timeout_sec=timeout_sec)

    def _run_ssh(
        self,
        remote_command: str,
        *,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        cmd: list[str] = [
            self.gcloud_bin,
            "compute",
            "ssh",
            self.instance,
            "--project",
            self.project,
            "--zone",
            self.zone,
        ]
        if self.use_iap:
            cmd.append("--tunnel-through-iap")
        cmd.extend(["--command", remote_command])
        return self._run_cmd(cmd, input_text=input_text, timeout_sec=timeout_sec)

    def _describe_vm_status(self) -> str:
        res = self._run_cmd(
            [
                self.gcloud_bin,
                "compute",
                "instances",
                "describe",
                self.instance,
                "--project",
                self.project,
                "--zone",
                self.zone,
                "--format=value(status)",
            ],
            timeout_sec=30.0,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            _raise_for_gcloud_error("compute instances describe", detail)
        return res.stdout.strip().upper()

    def _describe_vm_status_safe(self) -> str:
        try:
            return self._describe_vm_status()
        except Exception:
            return ""

    def _ensure_vm_running(self) -> bool:
        status = self._describe_vm_status()
        if status == "RUNNING":
            return False

        if status in _STOPPED_VM_STATES:
            start_res = self._run_cmd(
                [
                    self.gcloud_bin,
                    "compute",
                    "instances",
                    "start",
                    self.instance,
                    "--project",
                    self.project,
                    "--zone",
                    self.zone,
                    "--quiet",
                ],
                timeout_sec=180.0,
            )
            if start_res.returncode != 0:
                detail = (start_res.stderr or start_res.stdout or f"exit code {start_res.returncode}").strip()
                _raise_for_gcloud_error("compute instances start", detail)
            self._wait_for_ssh_ready(stop_on_timeout=True)
            return True

        if status in _TRANSITION_VM_STATES:
            self._wait_for_ssh_ready(stop_on_timeout=False)
            return False

        raise InfraTransientError(
            f"Unexpected GCP VM status for {self.instance}: {status or 'UNKNOWN'}",
            provider_signal="transient_unexpected_vm_status",
        )

    def _wait_for_ssh_ready(self, *, stop_on_timeout: bool) -> None:
        deadline = self._monotonic() + max(0.0, self.ssh_ready_timeout_sec)
        last_detail = ""
        while True:
            res = self._run_ssh("echo ready", timeout_sec=20.0)
            if res.returncode == 0 and "ready" in res.stdout:
                return
            last_detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            if self._monotonic() >= deadline:
                if stop_on_timeout:
                    self._maybe_stop_vm()
                raise InfraTransientError(
                    f"SSH did not become ready for {self.instance} within {self.ssh_ready_timeout_sec}s: {last_detail}",
                    provider_signal="transient_ssh_timeout",
                )
            self._sleep(self.ssh_poll_interval_sec)

    def _maybe_stop_vm(self) -> bool:
        if not self.auto_stop:
            return False
        with self._lock:
            has_tracked = any(run.active or run.pending_auto_stop for run in self._runs.values())
        if has_tracked:
            return False
        stop_res = self._run_cmd(
            [
                self.gcloud_bin,
                "compute",
                "instances",
                "stop",
                self.instance,
                "--project",
                self.project,
                "--zone",
                self.zone,
                "--quiet",
            ],
            timeout_sec=180.0,
        )
        return stop_res.returncode == 0

    def _resolve_run_dir(self, h: Handle) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                return tracked.run_dir
        if h.workdir:
            return h.workdir
        extra_dir = str(h.extra.get("run_dir") or "").strip()
        if extra_dir:
            return extra_dir
        return f"{self.remote_runs_root}/{_sanitize_path_segment(h.job_id)}/attempt-{h.attempt}"

    @staticmethod
    def _parse_json_object(stdout: str) -> dict[str, Any]:
        text = stdout.strip()
        if not text:
            return {}
        for candidate in (text, *(reversed(text.splitlines()))):
            stripped = candidate.strip()
            if not stripped.startswith("{"):
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        return {}

    @classmethod
    def _parse_launch_pid(cls, stdout: str) -> int | None:
        payload = cls._parse_json_object(stdout)
        pid = payload.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            return pid
        return None
