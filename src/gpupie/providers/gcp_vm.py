from __future__ import annotations

import base64
import fnmatch
import json
import math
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
GCP_VM_US_L4_ZONES: tuple[str, ...] = (
    "us-west1-a",
    "us-west1-b",
    "us-west1-c",
    "us-west4-a",
    "us-west4-c",
    "us-central1-a",
    "us-central1-b",
    "us-central1-c",
    "us-east1-b",
    "us-east1-c",
    "us-east1-d",
    "us-east4-a",
    "us-east4-c",
)
GCP_VM_DEFAULT_BASE_SNAPSHOT = "gpupie-l4-base-snap"
GCP_VM_DEFAULT_PROVISIONING_MODEL = "STANDARD"
GCP_VM_VALID_PROVISIONING_MODELS: tuple[str, ...] = ("STANDARD", "SPOT")
GCP_VM_DEFAULT_MACHINE_TYPE = "g2-standard-4"
GCP_VM_DEFAULT_ACCELERATOR_SPEC = "type=nvidia-l4,count=1"
GCP_VM_DEFAULT_BOOT_DISK_TYPE = "pd-balanced"
GCP_VM_DEFAULT_BOOT_DISK_SIZE = "100GB"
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
GCP_VM_DEFAULT_SSH_READY_TIMEOUT_SEC = 240.0
GCP_VM_DEFAULT_CREATE_TIMEOUT_SEC = 600.0
GCP_VM_DEFAULT_SSH_POLL_INTERVAL_SEC = 2.0
GCP_VM_REMOTE_RUNS_ROOT = "/tmp/gpupie_runs"

_URGENCY_ALPHA: dict[str, float] = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_STOPPED_VM_STATES: frozenset[str] = frozenset({"TERMINATED", "STOPPED", "SUSPENDED"})
_TRANSITION_VM_STATES: frozenset[str] = frozenset({"PROVISIONING", "STAGING", "STOPPING", "SUSPENDING"})

_BQ_TABLE_RE = re.compile(r"^[A-Za-z0-9_-]+(\.[A-Za-z0-9_$-]+){1,2}$")
_INVOICE_MONTH_RE = re.compile(r"^\d{4}(?:0[1-9]|1[0-2])$")
_GCP_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_GCP_SERVICE_DESC_RE = re.compile(r"^[A-Za-z0-9 _./&()+-]{1,128}$")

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
    "currently unavailable in the",
)

_PREEMPT_ERROR_MARKERS: tuple[str, ...] = (
    "preempt",
    "evict",
    "reclaimed",
)

_ZONE_RE = re.compile(r"^[a-z]+-[a-z0-9]+-[a-z]$")
_ZONE_TOKEN = r"(?<![\w-])[a-z]+-[a-z0-9]+-[a-z](?![\w-])"
_QUOTED_ZONE = rf"""['"]?{_ZONE_TOKEN}['"]?"""
_HINT_VALUES = re.compile(
    rf"""['"]?zonesAvailable['"]?[ \t]*:[ \t]*(?:"""
    rf"(?:\r?\n[ \t]*-[ \t]+{_QUOTED_ZONE}[ \t]*)+"
    rf"|\[[^\]]*\]"
    rf"|{_QUOTED_ZONE}(?:[ \t,]+{_QUOTED_ZONE})*)"
    rf"|Consider trying your request in the\s+\(?(?:{_ZONE_TOKEN}"
    rf"(?:[\s,]+(?:(?:or|and)\s+)?{_ZONE_TOKEN})*)\)?\s+zone(?:s|\(s\))?\b",
    re.IGNORECASE,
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


def is_stockout_error(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in _CAPACITY_ERROR_MARKERS)


def parse_zones_available(
    text: str, *, allowed_zones: Sequence[str] = GCP_VM_US_L4_ZONES
) -> list[str]:
    allowed = set(allowed_zones)
    zones = (
        zone.lower()
        for hint in _HINT_VALUES.finditer(text)
        for zone in re.findall(_ZONE_TOKEN, hint.group(), re.IGNORECASE)
    )
    return list(dict.fromkeys(zone for zone in zones if zone in allowed))


def _prioritize_zones(queue: list[str], hints: Sequence[str]) -> list[str]:
    return [zone for zone in hints if zone in queue] + [zone for zone in queue if zone not in hints]


def _is_not_found_error(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in ("was not found", "not found", "404"))


def _resolve_provisioning_model(raw: str | None) -> str:
    value = (raw or "").strip() or os.environ.get("GPUPIE_GCP_PROVISIONING_MODEL", "").strip()
    model = value.upper() or GCP_VM_DEFAULT_PROVISIONING_MODEL
    if model in {"ONDEMAND", "ON_DEMAND", "ON-DEMAND"}:
        return "STANDARD"
    if model not in GCP_VM_VALID_PROVISIONING_MODELS:
        raise ValueError(f"Invalid GCP VM provisioning model: {model}")
    return model


def _parse_candidate_zones(raw: Sequence[str] | str | None) -> tuple[str, ...]:
    if raw is None:
        raw = os.environ.get("GPUPIE_GCP_CANDIDATE_ZONES", "")
    zones = raw.split(",") if isinstance(raw, str) else raw
    return tuple(dict.fromkeys(zone.strip() for zone in zones if zone.strip())) or GCP_VM_US_L4_ZONES


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val):
        return None
    return val


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def build_gcp_billing_sql(
    bq_table: str,
    *,
    project_id: str | None = None,
    invoice_month: str | None = None,
    service_description: str | None = None,
) -> str:
    table = str(bq_table).strip()
    if not _BQ_TABLE_RE.fullmatch(table):
        raise ValueError(f"Invalid BigQuery billing table identifier: {bq_table!r}")

    month = utc_now().strftime("%Y%m") if invoice_month is None else str(invoice_month).strip()
    if not _INVOICE_MONTH_RE.fullmatch(month):
        raise ValueError(f"Invalid invoice_month (expected YYYYMM): {invoice_month!r}")

    where_clauses = [f"invoice.month = '{month}'"]

    if project_id is not None:
        pid = str(project_id).strip()
        if pid:
            if not _GCP_PROJECT_ID_RE.fullmatch(pid):
                raise ValueError(f"Invalid GCP project_id: {project_id!r}")
            where_clauses.append(f"project.id = '{pid}'")

    if service_description is not None:
        svc = str(service_description).strip()
        if svc:
            if not _GCP_SERVICE_DESC_RE.fullmatch(svc) or "--" in svc or "/*" in svc:
                raise ValueError(f"Invalid GCP service_description: {service_description!r}")
            where_clauses.append(f"service.description = '{svc}'")

    where_sql = " AND ".join(where_clauses)
    return (
        "SELECT "
        "COALESCE(SUM(cost), 0.0) AS gross_cost_usd, "
        "COALESCE(SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0.0)), 0.0) AS credits_usd, "
        "COALESCE(SUM(cost), 0.0) + COALESCE(SUM(IFNULL((SELECT SUM(c.amount) FROM UNNEST(credits) c), 0.0)), 0.0) AS net_cost_usd, "
        "COUNT(*) AS row_count, "
        "ANY_VALUE(currency) AS currency "
        f"FROM `{table}` "
        f"WHERE {where_sql}"
    )


def parse_gcp_billing_summary(
    raw: str | list[dict[str, Any]] | dict[str, Any],
) -> dict[str, Any] | None:
    parsed: Any
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
    else:
        parsed = raw

    if isinstance(parsed, list):
        if not parsed:
            return {
                "gross_cost_usd": 0.0,
                "credits_usd": 0.0,
                "net_cost_usd": 0.0,
                "row_count": 0,
                "currency": "USD",
            }
        row = parsed[0]
    elif isinstance(parsed, Mapping):
        row = parsed
    else:
        return None

    if not isinstance(row, Mapping):
        return None
    if not any(key in row for key in ("gross_cost_usd", "credits_usd", "net_cost_usd")):
        return None

    gross_raw = row.get("gross_cost_usd")
    if gross_raw is None:
        gross_cost = 0.0
    else:
        gross_parsed = _parse_optional_float(gross_raw)
        if gross_parsed is None:
            return None
        gross_cost = gross_parsed

    credits_raw = row.get("credits_usd")
    if credits_raw is None:
        credits_val = 0.0
    else:
        credits_parsed = _parse_optional_float(credits_raw)
        if credits_parsed is None:
            return None
        credits_val = credits_parsed

    net_raw = row.get("net_cost_usd")
    if net_raw is None:
        net_cost = gross_cost + credits_val
    else:
        net_parsed = _parse_optional_float(net_raw)
        if net_parsed is None:
            return None
        net_cost = net_parsed

    row_count_raw = row.get("row_count")
    row_count = 0 if row_count_raw is None else (_parse_optional_int(row_count_raw) or 0)
    currency = str(row.get("currency") or "USD").strip() or "USD"

    result: dict[str, Any] = {
        "gross_cost_usd": round(gross_cost, 6),
        "credits_usd": round(credits_val, 6),
        "net_cost_usd": round(net_cost, 6),
        "row_count": max(0, row_count),
        "currency": currency,
    }
    if row.get("period") is not None:
        result["period"] = str(row["period"]).strip()
    return result


def fetch_gcp_billing_summary(
    bq_table: str,
    *,
    bq_bin: str = "bq",
    project_id: str | None = None,
    invoice_month: str | None = None,
    service_description: str | None = None,
    runner: CommandRunner | Callable[..., CommandResult] | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, Any] | None:
    try:
        sql = build_gcp_billing_sql(
            bq_table,
            project_id=project_id,
            invoice_month=invoice_month,
            service_description=service_description,
        )
    except ValueError:
        return None

    table_parts = str(bq_table).strip().split(".")
    billing_project = table_parts[0] if len(table_parts) == 3 else (project_id.strip() if project_id else "")

    cmd: list[str] = [
        bq_bin,
        "query",
        "--use_legacy_sql=false",
        "--format=json",
        "--quiet",
    ]
    if billing_project:
        cmd.append(f"--project_id={billing_project}")
    cmd.append(sql)

    active_runner: CommandRunner | Callable[..., CommandResult] = (
        runner if runner is not None else SubprocessCommandRunner()
    )
    try:
        if isinstance(active_runner, CommandRunner):
            res = active_runner.run(cmd, timeout_sec=timeout_sec)
        else:
            res = active_runner(cmd, timeout_sec=timeout_sec)
    except Exception:
        return None

    if res.returncode != 0:
        return None
    return parse_gcp_billing_summary(res.stdout)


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
    zone: str = ""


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
        enable_roaming: bool | None = None,
        candidate_zones: Sequence[str] | None = None,
        base_snapshot: str | None = None,
        provisioning_model: str | None = None,
        machine_type: str = GCP_VM_DEFAULT_MACHINE_TYPE,
        accelerator_spec: str = GCP_VM_DEFAULT_ACCELERATOR_SPEC,
        boot_disk_type: str = GCP_VM_DEFAULT_BOOT_DISK_TYPE,
        boot_disk_size: str = GCP_VM_DEFAULT_BOOT_DISK_SIZE,
        ssh_ready_timeout_sec: float = GCP_VM_DEFAULT_SSH_READY_TIMEOUT_SEC,
        ssh_poll_interval_sec: float = GCP_VM_DEFAULT_SSH_POLL_INTERVAL_SEC,
        gcloud_bin: str = "gcloud",
        bq_bin: str = "bq",
        billing_bq_table: str | None = None,
        billing_service: str | None = None,
        billing_use_net_cost: bool | None = None,
        billing_fetcher: Callable[[], dict[str, Any] | None] | None = None,
        enable_billing_api: bool | None = None,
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
        roaming_env = os.environ.get("GPUPIE_GCP_ROAMING", "").strip()
        self.enable_roaming = (
            bool(enable_roaming)
            if enable_roaming is not None
            else (_parse_bool_env(roaming_env, True) if roaming_env else runner is None)
        )
        self.candidate_zones = _parse_candidate_zones(candidate_zones)
        self.base_snapshot = (
            (base_snapshot or "").strip()
            or os.environ.get("GPUPIE_GCP_BASE_SNAPSHOT", "").strip()
            or GCP_VM_DEFAULT_BASE_SNAPSHOT
        )
        self.provisioning_model = _resolve_provisioning_model(provisioning_model)
        self.machine_type = machine_type
        self.accelerator_spec = accelerator_spec
        self.boot_disk_type = boot_disk_type
        self.boot_disk_size = boot_disk_size
        self.ssh_ready_timeout_sec = float(ssh_ready_timeout_sec)
        self.ssh_poll_interval_sec = float(ssh_poll_interval_sec)
        self.gcloud_bin = gcloud_bin
        self.bq_bin = bq_bin
        raw_bq_table = (
            billing_bq_table
            if billing_bq_table is not None
            else os.environ.get("GPUPIE_GCP_BILLING_BQ_TABLE", "")
        )
        self.billing_bq_table: str | None = raw_bq_table.strip() or None
        raw_billing_service = (
            billing_service
            if billing_service is not None
            else os.environ.get("GPUPIE_GCP_BILLING_SERVICE", "")
        )
        self.billing_service: str | None = raw_billing_service.strip() or None
        self.billing_use_net_cost = (
            bool(billing_use_net_cost)
            if billing_use_net_cost is not None
            else _parse_bool_env(os.environ.get("GPUPIE_GCP_BILLING_USE_NET"), False)
        )
        self.billing_fetcher = billing_fetcher
        if enable_billing_api is None:
            self.enable_billing_api = bool(billing_fetcher is not None or self.billing_bq_table)
        else:
            self.enable_billing_api = bool(enable_billing_api)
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
                zone=self.zone,
            )
        return handle

    def poll(self, h: Handle) -> AttemptStatus:
        zone = self._resolve_zone(h)
        run_dir = self._resolve_run_dir(h)
        elapsed_sec = max(0.0, (utc_now() - h.started_at).total_seconds())
        remote_cmd = f"python3 -c {shlex.quote(_REMOTE_POLL_PY)} {shlex.quote(run_dir)} 200"
        res = self._run_ssh(remote_cmd, timeout_sec=30.0, zone=zone)
        if res.returncode != 0:
            vm_status = self._describe_vm_status_safe(zone=zone)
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
            self._maybe_stop_vm(zone=zone)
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
            self._maybe_stop_vm(zone=zone)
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
        self._maybe_stop_vm(zone=zone)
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
            res = self._run_ssh(cmd, timeout_sec=30.0, zone=self._resolve_zone(h))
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
        zone = self._resolve_zone(h)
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
            res = self._run_ssh(remote_cmd, timeout_sec=120.0, zone=zone)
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
            self._maybe_stop_vm(zone=zone)

    def cancel(self, h: Handle) -> None:
        zone = self._resolve_zone(h)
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
        res = self._run_ssh("; ".join(kill_parts), timeout_sec=30.0, zone=zone)

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                if res.returncode == 0 and res.stdout:
                    tracked.log_tail = res.stdout
                tracked.active = False
                tracked.pending_auto_stop = False

        self._maybe_stop_vm(zone=zone)

    def reap_orphans(self) -> list[str]:
        if self.enable_roaming:
            active_zone, status, _ = self._discover_existing_instance()
            if active_zone is not None:
                self.zone = active_zone
            if status is None:
                return []
            if status == "UNKNOWN":
                status = self._describe_vm_status()
        else:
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
        if self.enable_roaming:
            active_zone, status, _ = self._discover_existing_instance()
            if active_zone is not None:
                self.zone = active_zone
            if status == "UNKNOWN":
                status = self._describe_vm_status()
            if status is None:
                status = "ABSENT"
        else:
            status = self._describe_vm_status()
        if not status:
            raise InfraTransientError(
                f"gcloud instances describe returned empty status for {self.instance}",
                provider_signal="transient_empty_status",
            )
        if not self.enable_billing_api:
            return []
        invoice_month = utc_now().strftime("%Y%m")
        try:
            if self.billing_fetcher is not None:
                raw_summary = self.billing_fetcher()
                summary = parse_gcp_billing_summary(raw_summary) if raw_summary is not None else None
            elif self.billing_bq_table:
                summary = fetch_gcp_billing_summary(
                    self.billing_bq_table,
                    bq_bin=self.bq_bin,
                    project_id=self.project,
                    invoice_month=invoice_month,
                    service_description=self.billing_service,
                    runner=self.runner,
                )
            else:
                summary = None
        except Exception:
            return []
        if not isinstance(summary, Mapping):
            return []
        gross_cost = _parse_optional_float(summary.get("gross_cost_usd"))
        credits_val = _parse_optional_float(summary.get("credits_usd"))
        net_cost = _parse_optional_float(summary.get("net_cost_usd"))
        if gross_cost is None and net_cost is None:
            return []
        gross_val = gross_cost if gross_cost is not None else 0.0
        credits_num = credits_val if credits_val is not None else 0.0
        net_val = net_cost if net_cost is not None else (gross_val + credits_num)
        selected_cost_usd = net_val if self.billing_use_net_cost else gross_val
        period = str(summary.get("period") or invoice_month)
        currency = str(summary.get("currency") or "USD")
        return [
            UsageEvent(
                pool=self.pool_name,
                provider=self.name,
                sku="billing_summary",
                job_id=None,
                attempt=None,
                units=round(max(0.0, selected_cost_usd), 6),
                unit="usd",
                source="reconciled",
                recorded_at=utc_now(),
                extra={
                    "billing_source": "gcp_billing_bq",
                    "snapshot": True,
                    "period": period,
                    "gross_cost_usd": round(gross_val, 6),
                    "credits_usd": round(credits_num, 6),
                    "net_cost_usd": round(net_val, 6),
                    "billed_cost_usd": round(max(0.0, net_val), 6),
                    "currency": currency,
                    "bq_table": self.billing_bq_table,
                    "project": self.project,
                },
            )
        ]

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
        zone: str | None = None,
    ) -> CommandResult:
        cmd: list[str] = [
            self.gcloud_bin,
            "compute",
            "ssh",
            self.instance,
            "--project",
            self.project,
            "--zone",
            self.zone if zone is None else zone,
        ]
        if self.use_iap:
            cmd.append("--tunnel-through-iap")
        cmd.extend(
            [
                "--quiet",
                "--ssh-flag=-o StrictHostKeyChecking=no",
                "--ssh-flag=-o UserKnownHostsFile=/dev/null",
                "--command",
                remote_command,
            ]
        )
        return self._run_cmd(cmd, input_text=input_text, timeout_sec=timeout_sec)

    def _describe_vm_status(self, zone: str | None = None) -> str:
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
                self.zone if zone is None else zone,
                "--format=value(status)",
            ],
            timeout_sec=30.0,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            _raise_for_gcloud_error("compute instances describe", detail)
        return res.stdout.strip().upper()

    def _describe_vm_status_safe(self, zone: str | None = None) -> str:
        try:
            return self._describe_vm_status(zone=zone)
        except Exception:
            return ""

    def _discover_existing_instance(self) -> tuple[str | None, str | None, str | None]:
        res = self._run_cmd(
            [
                self.gcloud_bin,
                "compute",
                "instances",
                "list",
                f"--project={self.project}",
                f"--filter=name={self.instance}",
                "--format=json",
            ],
            timeout_sec=60.0,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
            if _classify_gcloud_error(detail)[0] == FailureClass.AUTH:
                _raise_for_gcloud_error("compute instances list", detail)
            return None, "UNKNOWN", None
        try:
            items = json.loads(res.stdout)
        except json.JSONDecodeError:
            return None, "UNKNOWN", None
        if not isinstance(items, list):
            return None, "UNKNOWN", None
        if not items:
            return None, None, None
        instances = [item for item in items if isinstance(item, dict)]
        if not instances:
            return None, "UNKNOWN", None
        item = next((item for item in instances if item.get("name") == self.instance), instances[0])
        raw_zone = str(item.get("zone") or "").rsplit("/", 1)[-1]
        zone = raw_zone if _ZONE_RE.fullmatch(raw_zone) else None
        status = str(item.get("status") or "UNKNOWN").upper()
        scheduling = item.get("scheduling")
        raw_model = scheduling.get("provisioningModel") if isinstance(scheduling, dict) else None
        model = str(raw_model or "").upper()
        return zone, status, model if model in GCP_VM_VALID_PROVISIONING_MODELS else None

    def _delete_instance(self, zone: str) -> CommandResult:
        return self._run_cmd(
            [
                self.gcloud_bin,
                "compute",
                "instances",
                "delete",
                self.instance,
                f"--project={self.project}",
                f"--zone={zone}",
                "--quiet",
            ],
            timeout_sec=300.0,
        )

    def _build_create_cmd(self, zone: str) -> list[str]:
        cmd = [
            self.gcloud_bin,
            "compute",
            "instances",
            "create",
            self.instance,
            f"--project={self.project}",
            f"--zone={zone}",
            f"--source-snapshot={self.base_snapshot}",
            f"--machine-type={self.machine_type}",
            f"--accelerator={self.accelerator_spec}",
            "--maintenance-policy=TERMINATE",
            f"--provisioning-model={self.provisioning_model}",
        ]
        if self.provisioning_model == "SPOT":
            cmd.append("--instance-termination-action=STOP")
        cmd.extend(
            [
                f"--boot-disk-type={self.boot_disk_type}",
                f"--boot-disk-size={self.boot_disk_size}",
                "--scopes=https://www.googleapis.com/auth/cloud-platform",
                "--quiet",
            ]
        )
        return cmd

    def _ensure_vm_running(self) -> bool:
        if self.enable_roaming:
            return self._ensure_roaming_vm_running()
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

    def _ensure_roaming_vm_running(self) -> bool:
        old_zone, status, existing_model = self._discover_existing_instance()
        model_mismatch = (
            old_zone is not None
            and existing_model is not None
            and existing_model != self.provisioning_model
        )
        if old_zone is not None and status == "RUNNING" and not model_mismatch:
            self.zone = old_zone
            return False
        if old_zone is not None and status in _TRANSITION_VM_STATES and not model_mismatch:
            self.zone = old_zone
            self._wait_for_ssh_ready(stop_on_timeout=False)
            return False

        skip_zones: set[str] = set()
        hints: list[str] = []
        tried_zones: set[str] = set()
        last_detail = ""
        if (old_zone is not None and not model_mismatch) or (
            old_zone is None and status == "UNKNOWN" and self.zone
        ):
            start_zone = old_zone or self.zone
            tried_zones.add(start_zone)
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
                    start_zone,
                    "--quiet",
                ],
                timeout_sec=180.0,
            )
            if start_res.returncode == 0:
                self.zone = start_zone
                self._wait_for_ssh_ready(stop_on_timeout=True)
                return True
            combined = f"{start_res.stdout}\n{start_res.stderr}"
            last_detail = (start_res.stderr or start_res.stdout or f"exit code {start_res.returncode}").strip()
            if is_stockout_error(combined) or _is_not_found_error(combined):
                hints = parse_zones_available(combined, allowed_zones=self.candidate_zones)
                skip_zones.add(start_zone)
                if _is_not_found_error(combined):
                    old_zone = None
            else:
                _raise_for_gcloud_error("compute instances start", last_detail)

        if old_zone is not None:
            self._delete_instance(old_zone)
        roam_zones = [zone for zone in self.candidate_zones if zone not in skip_zones]
        if (old_zone is None or model_mismatch) and self.zone in roam_zones:
            roam_zones.remove(self.zone)
            roam_zones.insert(0, self.zone)
        queue = _prioritize_zones(roam_zones, hints)
        if model_mismatch and old_zone in self.candidate_zones and old_zone not in queue:
            queue.append(old_zone)

        while queue:
            zone = queue.pop(0)
            tried_zones.add(zone)
            create_res = self._run_cmd(
                self._build_create_cmd(zone),
                timeout_sec=GCP_VM_DEFAULT_CREATE_TIMEOUT_SEC,
            )
            if create_res.returncode == 0:
                self.zone = zone
                self._wait_for_ssh_ready(stop_on_timeout=True)
                return True
            combined = f"{create_res.stdout}\n{create_res.stderr}"
            last_detail = (create_res.stderr or create_res.stdout or f"exit code {create_res.returncode}").strip()
            if any(marker in combined.lower() for marker in ("already exists", "failed to start", "broken", "partially")):
                self._delete_instance(zone)
            if is_stockout_error(combined):
                new_hints = parse_zones_available(combined, allowed_zones=self.candidate_zones)
                queue = _prioritize_zones(queue, new_hints)
            else:
                _raise_for_gcloud_error("compute instances create", last_detail)

        raise GcpVmProviderError(
            f"All candidate GCP L4 zones hit stockout for {self.instance} ({len(tried_zones)} zones tried): {last_detail}",
            failure_class=FailureClass.CAPACITY,
            provider_signal="capacity_gcp_vm",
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

    def _maybe_stop_vm(self, zone: str | None = None) -> bool:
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
                self.zone if zone is None else zone,
                "--quiet",
            ],
            timeout_sec=180.0,
        )
        return stop_res.returncode == 0

    def _resolve_zone(self, h: Handle) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and tracked.zone:
                return tracked.zone
        return str(h.extra.get("zone") or self.zone)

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
