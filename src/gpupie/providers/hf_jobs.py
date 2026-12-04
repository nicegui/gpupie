from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from gpupie.bundle import pack_workspace_bundle
from gpupie.models import (
    AttemptState,
    AttemptStatus,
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
from gpupie.router import compute_shadow_rate, gpu_matches

HF_JOBS_POOL_NAME = "hf-cash"
HF_JOBS_MAX_RUNTIME_MINUTES = 1440
HF_JOBS_MIN_RUNTIME_MINUTES = 1
HF_JOBS_DEFAULT_MAX_SLOTS = 4
HF_JOBS_DEFAULT_SETUP_SEC = 20
HF_JOBS_DEFAULT_IMAGE = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"
HF_JOBS_REMOTE_IN_DIR = "/workspace/in"
HF_JOBS_REMOTE_OUT_DIR = "/workspace/out"
HF_JOBS_REMOTE_CKPT_DIR = "/workspace/ckpt"
HF_JOBS_REMOTE_CODE_DIR = "/workspace/code"
HF_JOBS_REMOTE_RCLONE_CONF = "/tmp/.gpupie_hf_rclone.conf"
HF_JOBS_OUTPUT_MARKER_BEGIN = "__GPUPIE_HF_OUTPUTS_B64_BEGIN__"
HF_JOBS_OUTPUT_MARKER_END = "__GPUPIE_HF_OUTPUTS_B64_END__"
HF_JOBS_MAX_INLINE_OUTPUT_FILE_BYTES = 1 * 1024 * 1024
HF_JOBS_MAX_INLINE_OUTPUT_TOTAL_BYTES = 4 * 1024 * 1024
DEFAULT_HF_TOKEN_PATH = Path.home() / ".cache" / "huggingface" / "token"
_HF_GPU_EQUIV: frozenset[str] = frozenset({"a10", "a10g"})

_HF_JOB_WRAPPER_PY = """
import base64, glob, io, json, os, pathlib, subprocess, sys, tarfile

def _safe_rel(raw):
    cleaned = str(raw).strip().replace("\\\\", "/").lstrip("/")
    if not cleaned:
        return None
    parts = pathlib.Path(cleaned).parts
    if any(p in ("", ".", "..") for p in parts):
        return None
    return pathlib.Path(*parts).as_posix()

for env_key in ("MAGPIE_IN", "MAGPIE_OUT", "MAGPIE_CKPT"):
    d = os.environ.get(env_key, "").strip()
    if d:
        os.makedirs(d, exist_ok=True)

code_b64 = os.environ.get("GPUPIE_CODE_BUNDLE_B64", "").strip()
if code_b64:
    code_dir = pathlib.Path(os.environ.get("GPUPIE_CODE_DIR", "/workspace/code")).resolve()
    code_dir.mkdir(parents=True, exist_ok=True)
    raw = base64.b64decode(code_b64)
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
    os.chdir(str(code_dir))
    prev_pp = os.environ.get("PYTHONPATH", "").strip()
    os.environ["PYTHONPATH"] = f"{code_dir}:{prev_pp}" if prev_pp else str(code_dir)

rclone_path = ""
rclone_b64 = os.environ.get("GPUPIE_RCLONE_CONF_B64", "").strip()
if rclone_b64:
    rclone_path = os.environ.get("GPUPIE_RCLONE_CONF_PATH", "/tmp/.gpupie_hf_rclone.conf")
    with open(rclone_path, "wb") as fh:
        fh.write(base64.b64decode(rclone_b64))
    os.chmod(rclone_path, 0o600)
    os.environ["RCLONE_CONFIG"] = rclone_path

rc = 1
try:
    proc = subprocess.run(sys.argv[1:])
    rc = proc.returncode
finally:
    max_file = 1024 * 1024
    max_total = 4 * 1024 * 1024
    collected = {}
    total = 0

    def _add_file(rel_name, path_obj):
        global total
        rel = _safe_rel(rel_name)
        if not rel or rel in collected or not path_obj.is_file() or path_obj.is_symlink():
            return
        size = path_obj.stat().st_size
        if size > max_file or total + size > max_total:
            return
        collected[rel] = base64.b64encode(path_obj.read_bytes()).decode("ascii")
        total += size

    out_dir_raw = os.environ.get("MAGPIE_OUT", "").strip()
    if out_dir_raw:
        out_root = pathlib.Path(out_dir_raw)
        if out_root.is_dir():
            for dp, dns, fns in os.walk(out_root):
                dns.sort()
                for fn in sorted(fns):
                    fp = pathlib.Path(dp) / fn
                    _add_file(fp.relative_to(out_root).as_posix(), fp)

    globs_raw = os.environ.get("GPUPIE_PULL_GLOBS", "").strip()
    if globs_raw:
        try:
            patterns = json.loads(globs_raw)
        except Exception:
            patterns = []
        cwd = pathlib.Path.cwd().resolve()
        for pat in patterns:
            for match in sorted(glob.glob(str(pat), recursive=True)):
                fp = pathlib.Path(match).resolve()
                try:
                    rel = fp.relative_to(cwd).as_posix()
                except ValueError:
                    continue
                _add_file(rel, fp)

    if collected:
        payload = json.dumps(collected, separators=(",", ":"))
        sys.stdout.write(f"\\n__GPUPIE_HF_OUTPUTS_B64_BEGIN__{payload}__GPUPIE_HF_OUTPUTS_B64_END__\\n")
        sys.stdout.flush()

    if rclone_path and os.path.exists(rclone_path):
        try:
            os.remove(rclone_path)
        except OSError:
            pass

sys.exit(rc)
""".strip()

HF_JOBS_SKU_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "sku": "hf-t4",
        "gpu": "t4",
        "vram_gb": 16,
        "gpus": 1,
        "cpu_cores": 4.0,
        "mem_gb": 15.0,
        "units_per_hour": 0.40,
        "unit": "usd",
        "flavor": "t4-small",
        "speed_factor": 0.6,
    },
    {
        "sku": "hf-t4-medium",
        "gpu": "t4",
        "vram_gb": 16,
        "gpus": 1,
        "cpu_cores": 8.0,
        "mem_gb": 30.0,
        "units_per_hour": 0.60,
        "unit": "usd",
        "flavor": "t4-medium",
        "speed_factor": 0.65,
    },
    {
        "sku": "hf-l4",
        "gpu": "l4",
        "vram_gb": 24,
        "gpus": 1,
        "cpu_cores": 8.0,
        "mem_gb": 30.0,
        "units_per_hour": 0.80,
        "unit": "usd",
        "flavor": "l4x1",
        "speed_factor": 1.0,
    },
    {
        "sku": "hf-l4x4",
        "gpu": "l4",
        "vram_gb": 24,
        "gpus": 4,
        "cpu_cores": 48.0,
        "mem_gb": 186.0,
        "units_per_hour": 3.80,
        "unit": "usd",
        "flavor": "l4x4",
        "speed_factor": 1.0,
    },
    {
        "sku": "hf-a10g",
        "gpu": "a10",
        "vram_gb": 24,
        "gpus": 1,
        "cpu_cores": 4.0,
        "mem_gb": 15.0,
        "units_per_hour": 1.00,
        "unit": "usd",
        "flavor": "a10g-small",
        "speed_factor": 1.1,
    },
    {
        "sku": "hf-a10g-large",
        "gpu": "a10g",
        "vram_gb": 24,
        "gpus": 1,
        "cpu_cores": 12.0,
        "mem_gb": 46.0,
        "units_per_hour": 1.50,
        "unit": "usd",
        "flavor": "a10g-large",
        "speed_factor": 1.15,
    },
    {
        "sku": "hf-a10g-largex2",
        "gpu": "a10g",
        "vram_gb": 24,
        "gpus": 2,
        "cpu_cores": 24.0,
        "mem_gb": 92.0,
        "units_per_hour": 3.00,
        "unit": "usd",
        "flavor": "a10g-largex2",
        "speed_factor": 1.15,
    },
    {
        "sku": "hf-a10g-largex4",
        "gpu": "a10g",
        "vram_gb": 24,
        "gpus": 4,
        "cpu_cores": 48.0,
        "mem_gb": 184.0,
        "units_per_hour": 5.00,
        "unit": "usd",
        "flavor": "a10g-largex4",
        "speed_factor": 1.15,
    },
    {
        "sku": "hf-l40s",
        "gpu": "l40s",
        "vram_gb": 48,
        "gpus": 1,
        "cpu_cores": 8.0,
        "mem_gb": 62.0,
        "units_per_hour": 1.80,
        "unit": "usd",
        "flavor": "l40sx1",
        "speed_factor": 1.7,
    },
    {
        "sku": "hf-l40sx4",
        "gpu": "l40s",
        "vram_gb": 48,
        "gpus": 4,
        "cpu_cores": 48.0,
        "mem_gb": 384.0,
        "units_per_hour": 8.30,
        "unit": "usd",
        "flavor": "l40sx4",
        "speed_factor": 1.7,
    },
    {
        "sku": "hf-a100-large",
        "gpu": "a100-80",
        "vram_gb": 80,
        "gpus": 1,
        "cpu_cores": 12.0,
        "mem_gb": 142.0,
        "units_per_hour": 2.50,
        "unit": "usd",
        "flavor": "a100-large",
        "speed_factor": 2.5,
    },
)

HF_JOBS_SKU_FLAVORS: dict[str, str] = {
    item["sku"]: str(item["flavor"]) for item in HF_JOBS_SKU_DEFINITIONS
}

HF_JOBS_DEFAULT_RATES_USD_PER_HOUR: dict[str, float] = {
    item["sku"]: float(item["units_per_hour"]) for item in HF_JOBS_SKU_DEFINITIONS
}

_URGENCY_ALPHA = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_PENDING_STAGES = frozenset({"QUEUED", "PENDING", "INITIALIZING", "STARTING", "SCHEDULED", "CREATING"})
_RUNNING_STAGES = frozenset({"RUNNING", "IN_PROGRESS", "EXECUTING"})
_SUCCEEDED_STAGES = frozenset({"COMPLETED", "SUCCEEDED", "SUCCESS", "DONE"})
_CANCELLED_STAGES = frozenset({"CANCELED", "CANCELLED", "STOPPED", "DELETED", "ABORTED"})
_FAILED_STAGES = frozenset({"ERROR", "FAILED", "FAILURE", "TIMEOUT", "TIMED_OUT", "OOM", "PREEMPTED"})
_TERMINAL_STATES = frozenset({AttemptState.SUCCEEDED, AttemptState.FAILED, AttemptState.CANCELLED})

_JOB_ID_URL_RE = re.compile(r"/jobs/(?:[^/\s]+/)?([A-Za-z0-9._-]+)")
_JOB_ID_KV_RE = re.compile(r"(?:job[\s_-]*id|id)\s*[:=]\s*([A-Za-z0-9._-]+)", re.IGNORECASE)


class HFJobsProviderError(RuntimeError):
    def __init__(self, message: str, provider_signal: str) -> None:
        super().__init__(message)
        self.provider_signal = provider_signal


class HFJobsAuthError(HFJobsProviderError):
    def __init__(
        self,
        message: str = (
            "Hugging Face token not found in HF_TOKEN, HUGGING_FACE_HUB_TOKEN, "
            "or ~/.cache/huggingface/token"
        ),
        provider_signal: str = "auth_missing_credentials",
    ) -> None:
        super().__init__(message, provider_signal=provider_signal)


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


@runtime_checkable
class CommandRunner(Protocol):
    def run(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    def run(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        merged_env = dict(os.environ)
        if env:
            merged_env.update(env)
        try:
            proc = subprocess.run(
                args,
                env=merged_env,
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
            return CommandResult(returncode=124, stdout=stdout, stderr=stderr or "hf cli command timed out")


def compute_hf_timeout_minutes(max_minutes: int) -> int:
    return min(HF_JOBS_MAX_RUNTIME_MINUTES, max(HF_JOBS_MIN_RUNTIME_MINUTES, int(max_minutes)))


def compute_hf_cost_usd(elapsed_sec: float, hourly_rate_usd: float, *, overhead_sec: float = 0.0) -> float:
    billable_sec = max(0.0, float(elapsed_sec)) + max(0.0, float(overhead_sec))
    return round((billable_sec / 3600.0) * float(hourly_rate_usd), 6)


def resolve_hf_token(
    *,
    env: dict[str, str] | None = None,
    token_path: str | Path = DEFAULT_HF_TOKEN_PATH,
) -> str | None:
    source_env = os.environ if env is None else env
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = source_env.get(key, "").strip()
        if value:
            return value
    candidate = Path(token_path).expanduser()
    try:
        if candidate.is_file():
            raw = candidate.read_text(encoding="utf-8").strip()
            if raw:
                return raw
    except OSError:
        return None
    return None


def _classify_cli_error_signal(text: str) -> str:
    lower = text.lower()
    if any(tok in lower for tok in ("401", "403", "unauthorized", "forbidden", "invalid token", "not logged in", "auth")):
        return "auth_cli_rejected"
    if any(tok in lower for tok in ("quota", "billing", "insufficient", "payment", "credit", "limit exceeded")):
        return "quota_cli_rejected"
    if any(tok in lower for tok in ("capacity", "unavailable", "stockout", "no gpu", "resource_exhausted")):
        return "capacity_cli_rejected"
    if any(tok in lower for tok in ("timeout", "timed out", "deadline")):
        return "deadline_timeout"
    if any(tok in lower for tok in ("preempt", "evict", "reclaimed")):
        return "preempted"
    return "transient_cli_error"


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_job_id(stdout: str) -> str | None:
    text = stdout.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        for key in ("id", "job_id", "jobId"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(payload, list) and payload and isinstance(payload[0], dict):
        for key in ("id", "job_id", "jobId"):
            val = payload[0].get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()

    url_match = _JOB_ID_URL_RE.search(text)
    if url_match:
        return url_match.group(1)

    kv_match = _JOB_ID_KV_RE.search(text)
    if kv_match:
        return kv_match.group(1)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        last_tokens = lines[-1].split()
        if len(last_tokens) == 1:
            return last_tokens[0]
    return None


def _parse_inspect_payload(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}
    if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
        return parsed[0]
    if isinstance(parsed, dict):
        return parsed
    return {}


def _extract_stage(payload: dict[str, Any]) -> str:
    status_obj = payload.get("status")
    if isinstance(status_obj, dict):
        for key in ("stage", "state", "status"):
            val = status_obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().upper()
    elif isinstance(status_obj, str) and status_obj.strip():
        return status_obj.strip().upper()
    for key in ("stage", "state"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().upper()
    return ""


def _extract_message(payload: dict[str, Any]) -> str:
    status_obj = payload.get("status")
    if isinstance(status_obj, dict):
        for key in ("message", "error", "reason"):
            val = status_obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for key in ("message", "error", "reason"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_exit_code(payload: dict[str, Any]) -> int | None:
    candidates: list[Any] = []
    status_obj = payload.get("status")
    if isinstance(status_obj, dict):
        candidates.extend([status_obj.get("exit_code"), status_obj.get("exitCode")])
    candidates.extend([payload.get("exit_code"), payload.get("exitCode")])
    for val in candidates:
        if isinstance(val, bool):
            continue
        if isinstance(val, int):
            return val
        if isinstance(val, str) and val.strip().lstrip("-").isdigit():
            return int(val.strip())
    return None


def _extract_elapsed_sec(payload: dict[str, Any], handle: Handle) -> float:
    for key in ("elapsed_sec", "duration_sec", "duration"):
        val = payload.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return max(0.0, float(val))
    started = _parse_iso_timestamp(payload.get("started_at") or payload.get("startedAt") or payload.get("created_at") or payload.get("createdAt"))
    finished = _parse_iso_timestamp(payload.get("finished_at") or payload.get("finishedAt") or payload.get("completed_at") or payload.get("completedAt"))
    if started is not None and finished is not None:
        return max(0.0, (finished - started).total_seconds())
    if started is not None:
        return max(0.0, (utc_now() - started).total_seconds())
    return max(0.0, (utc_now() - handle.started_at).total_seconds())


def _parse_ps_active_jobs(stdout: str) -> list[str]:
    text = stdout.strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        items: list[Any]
        if isinstance(parsed, list):
            items = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("jobs"), list):
            items = parsed["jobs"]
        else:
            items = []
        active_ids: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            job_id = str(item.get("id") or item.get("job_id") or item.get("jobId") or "").strip()
            if not job_id:
                continue
            stage = _extract_stage(item)
            if not stage or stage in _PENDING_STAGES or stage in _RUNNING_STAGES:
                active_ids.append(job_id)
        return active_ids

    active_ids = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith(("JOB ID", "ID ", "ID\t", "---", "===")):
            continue
        tokens = line.split()
        if not tokens:
            continue
        job_id = tokens[0]
        row_stages = {tok.upper() for tok in tokens[1:]}
        if row_stages & (_SUCCEEDED_STAGES | _CANCELLED_STAGES | _FAILED_STAGES):
            continue
        active_ids.append(job_id)
    return active_ids


def _hf_gpu_matches(requested_gpu: str | None, sku_gpu: str | None) -> bool:
    if gpu_matches(requested_gpu, sku_gpu):
        return True
    if requested_gpu is not None and sku_gpu is not None:
        return requested_gpu in _HF_GPU_EQUIV and sku_gpu in _HF_GPU_EQUIV
    return False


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


def _safe_rel_output_path(raw: str) -> str | None:
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = Path(cleaned).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return Path(*parts).as_posix()


def _extract_inline_outputs_from_logs(log_text: str) -> dict[str, bytes]:
    if not log_text:
        return {}
    begin_idx = log_text.rfind(HF_JOBS_OUTPUT_MARKER_BEGIN)
    if begin_idx < 0:
        return {}
    payload_start = begin_idx + len(HF_JOBS_OUTPUT_MARKER_BEGIN)
    end_idx = log_text.find(HF_JOBS_OUTPUT_MARKER_END, payload_start)
    if end_idx < 0:
        return {}
    raw_json = log_text[payload_start:end_idx].strip()
    if not raw_json:
        return {}
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return {}
    if not isinstance(parsed, dict):
        return {}

    extracted: dict[str, bytes] = {}
    total_bytes = 0
    for raw_rel, b64_val in parsed.items():
        if not isinstance(b64_val, str):
            continue
        safe_rel = _safe_rel_output_path(str(raw_rel))
        if not safe_rel or safe_rel in extracted:
            continue
        try:
            content = base64.b64decode(b64_val.encode("ascii"), validate=True)
        except Exception:
            continue
        if len(content) > HF_JOBS_MAX_INLINE_OUTPUT_FILE_BYTES:
            continue
        if total_bytes + len(content) > HF_JOBS_MAX_INLINE_OUTPUT_TOTAL_BYTES:
            continue
        extracted[safe_rel] = content
        total_bytes += len(content)
    return extracted


@dataclass
class _TrackedRun:
    handle: Handle
    hourly_rate_usd: float
    setup_sec: int
    log_tail: str = ""
    outputs: dict[str, bytes] = field(default_factory=dict)
    rclone_out_remote: str | None = None
    rclone_config_path: str | None = None
    reconciled: bool = False
    active: bool = True


class HFJobsProvider:
    name = "hf_jobs"

    def __init__(
        self,
        *,
        pool_name: str = HF_JOBS_POOL_NAME,
        max_slots: int = HF_JOBS_DEFAULT_MAX_SLOTS,
        rates_usd_per_hour: dict[str, float] | None = None,
        default_image: str = HF_JOBS_DEFAULT_IMAGE,
        namespace: str | None = None,
        token_path: str | Path = DEFAULT_HF_TOKEN_PATH,
        cli_bin: str = "hf",
        rclone_bin: str = "rclone",
        rclone_config_path: str | Path | None = None,
        runner: CommandRunner | None = None,
    ) -> None:
        self.pool_name = pool_name
        self.max_slots = max_slots
        self.rates_usd_per_hour = dict(HF_JOBS_DEFAULT_RATES_USD_PER_HOUR)
        if rates_usd_per_hour:
            for sku, rate in rates_usd_per_hour.items():
                self.rates_usd_per_hour[sku] = float(rate)
        self.default_image = default_image
        self.namespace = namespace
        self.token_path = Path(token_path)
        self.cli_bin = cli_bin
        self.rclone_bin = rclone_bin
        self.rclone_config_path = rclone_config_path
        self.runner: CommandRunner = runner if runner is not None else SubprocessCommandRunner()
        self._lock = threading.Lock()
        self._runs: dict[str, _TrackedRun] = {}
        self._pending_usage: list[UsageEvent] = []

    def capabilities(self) -> ProviderCaps:
        skus = [
            SkuSpec(
                sku=item["sku"],
                pool=self.pool_name,
                gpu=item["gpu"],
                vram_gb=int(item["vram_gb"]),
                gpus=int(item.get("gpus", 1)),
                cpu_cores=float(item.get("cpu_cores", 0.0)),
                mem_gb=float(item.get("mem_gb", 0.0)),
                max_runtime_minutes=HF_JOBS_MAX_RUNTIME_MINUTES,
                units_per_hour=self.rates_usd_per_hour[item["sku"]],
                setup_sec=HF_JOBS_DEFAULT_SETUP_SEC,
                speed_factor=float(item["speed_factor"]),
                extra={
                    "flavor": item["flavor"],
                    "unit": item["unit"],
                },
            )
            for item in HF_JOBS_SKU_DEFINITIONS
        ]
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=skus,
            supports_checkpoint=True,
        )

    def quote(self, spec: JobSpec, state: QuotaState, now: datetime | None = None) -> Quote | Reject:
        ts = now or utc_now()
        if self.name in state.circuit_broken:
            return Reject(
                provider=self.name,
                pool=self.pool_name,
                reason=RejectReason.COOLDOWN,
                detail="provider circuit-broken after auth failure",
            )

        caps = self.capabilities()
        slot = state.slots.get(self.name)
        active_slots = slot.active if slot is not None else 0
        slot_limit = slot.limit if slot is not None else caps.max_slots
        if slot_limit <= 0 or active_slots >= slot_limit:
            return Reject(
                provider=self.name,
                pool=self.pool_name,
                reason=RejectReason.NO_SLOT,
                detail=f"slots full ({active_slots}/{slot_limit})",
            )

        quotes: list[Quote] = []
        rejects: list[Reject] = []
        for sku in caps.skus:
            outcome = self._evaluate_sku(sku, spec, state, ts)
            if isinstance(outcome, Quote):
                quotes.append(outcome)
            else:
                rejects.append(outcome)

        if quotes:
            quotes.sort(key=lambda q: (q.score, q.shadow_cost_usd, q.vram_gb, q.sku))
            return quotes[0]

        return self._pick_best_reject(rejects)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        token = self._require_token()
        sku_spec = self._select_sku_for_launch(spec)
        flavor = HF_JOBS_SKU_FLAVORS[sku_spec.sku]
        attempt = int(spec.extra.get("_attempt", 1))
        timeout_minutes = compute_hf_timeout_minutes(spec.max_minutes)
        deadline_ts = int(time.time() + timeout_minutes * 60)

        env_vars: dict[str, str] = {}
        extra_env = spec.extra.get("env")
        if isinstance(extra_env, dict):
            for key, value in extra_env.items():
                env_vars[str(key)] = str(value)
        env_vars.update(
            {
                "MAGPIE_IN": str(spec.extra.get("magpie_in") or HF_JOBS_REMOTE_IN_DIR),
                "MAGPIE_OUT": str(spec.extra.get("magpie_out") or HF_JOBS_REMOTE_OUT_DIR),
                "MAGPIE_CKPT": str(spec.extra.get("magpie_ckpt") or HF_JOBS_REMOTE_CKPT_DIR),
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
        )

        skip_code_bundle = bool(
            spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle")
        )
        code_staged = False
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
                env_vars["GPUPIE_CODE_BUNDLE_B64"] = base64.b64encode(bundle_bytes).decode("ascii")
                env_vars["GPUPIE_CODE_DIR"] = str(
                    spec.extra.get("magpie_code_dir") or HF_JOBS_REMOTE_CODE_DIR
                )
                code_staged = True

        rclone_override = (
            spec.extra.get("rclone_config_path")
            or spec.extra.get("rclone_config")
            or spec.extra.get("rclone_conf_path")
        )
        rclone_path = rclone_override if rclone_override is not None else self.rclone_config_path
        rclone_bytes: bytes | None = None
        raw_rclone_conf = spec.extra.get("rclone_conf")
        if isinstance(raw_rclone_conf, bytes) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf
        elif isinstance(raw_rclone_conf, str) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf.encode("utf-8")
        else:
            rclone_bytes = _read_rclone_conf(rclone_path)

        rclone_staged = False
        if rclone_bytes:
            env_vars["GPUPIE_RCLONE_CONF_B64"] = base64.b64encode(rclone_bytes).decode("ascii")
            env_vars["GPUPIE_RCLONE_CONF_PATH"] = HF_JOBS_REMOTE_RCLONE_CONF
            rclone_staged = True

        pull_globs = [str(g) for g in (spec.extra.get("pull_globs") or []) if str(g).strip()]
        if pull_globs:
            env_vars["GPUPIE_PULL_GLOBS"] = json.dumps(pull_globs, separators=(",", ":"))

        rclone_out_remote = str(spec.extra.get("rclone_out_remote") or "").strip() or None
        if rclone_out_remote:
            env_vars["GPUPIE_RCLONE_OUT_REMOTE"] = rclone_out_remote

        image = str(spec.env.extra.get("image") or spec.extra.get("image") or self.default_image)
        cmd: list[str] = [
            self.cli_bin,
            "jobs",
            "run",
            "--detach",
            "--flavor",
            flavor,
            "--timeout",
            f"{timeout_minutes}m",
        ]
        if self.namespace:
            cmd.extend(["--namespace", self.namespace])
        for key, value in env_vars.items():
            cmd.extend(["--env", f"{key}={value}"])
        cmd.append(image)
        if code_staged or rclone_staged or pull_globs or not spec.extra.get("raw_entry"):
            cmd.extend(["python3", "-c", _HF_JOB_WRAPPER_PY])
        cmd.extend(list(spec.entry))

        result = self.runner.run(cmd, env={"HF_TOKEN": token}, timeout_sec=60.0)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
            signal = _classify_cli_error_signal(detail)
            if signal.startswith("auth_"):
                raise HFJobsAuthError(f"hf jobs run failed: {detail}", provider_signal=signal)
            raise HFJobsProviderError(f"hf jobs run failed: {detail}", provider_signal=signal)

        remote_id = _parse_job_id(result.stdout)
        if not remote_id:
            raise HFJobsProviderError(
                f"Unable to parse HF job ID from output: {result.stdout!r}",
                provider_signal="transient_parse_error",
            )

        handle_extra: dict[str, Any] = {
            "flavor": flavor,
            "timeout_minutes": timeout_minutes,
            "image": image,
            "hourly_rate_usd": sku_spec.units_per_hour,
            "code_staged": code_staged,
            "rclone_staged": rclone_staged,
        }
        if rclone_out_remote:
            handle_extra["rclone_out_remote"] = rclone_out_remote

        handle = Handle(
            provider=self.name,
            sku=sku_spec.sku,
            pool=sku_spec.pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=remote_id,
            started_at=utc_now(),
            extra=handle_extra,
        )
        with self._lock:
            self._runs[remote_id] = _TrackedRun(
                handle=handle,
                hourly_rate_usd=sku_spec.units_per_hour,
                setup_sec=sku_spec.setup_sec,
                rclone_out_remote=rclone_out_remote,
                rclone_config_path=str(Path(rclone_path).expanduser()) if rclone_path else None,
            )
        return handle

    def poll(self, h: Handle) -> AttemptStatus:
        token = self._require_token()
        result = self.runner.run(
            [self.cli_bin, "jobs", "inspect", h.remote_id],
            env={"HF_TOKEN": token},
            timeout_sec=30.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or f"exit code {result.returncode}").strip()
            signal = _classify_cli_error_signal(detail)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal=signal,
                elapsed_sec=max(0.0, (utc_now() - h.started_at).total_seconds()),
                message=f"hf jobs inspect failed: {detail}",
            )

        payload = _parse_inspect_payload(result.stdout)
        stage = _extract_stage(payload)
        message = _extract_message(payload)
        exit_code = _extract_exit_code(payload)
        elapsed_sec = _extract_elapsed_sec(payload, h)
        provider_signal: str | None = None

        if stage in _PENDING_STAGES:
            state = AttemptState.PENDING
        elif stage in _RUNNING_STAGES:
            state = AttemptState.RUNNING
        elif stage in _SUCCEEDED_STAGES:
            state = AttemptState.SUCCEEDED
            if exit_code is None:
                exit_code = 0
        elif stage in _CANCELLED_STAGES:
            state = AttemptState.CANCELLED
        elif stage in _FAILED_STAGES:
            state = AttemptState.FAILED
            if stage in ("TIMEOUT", "TIMED_OUT"):
                provider_signal = "deadline_timeout"
                if exit_code is None:
                    exit_code = 124
            elif stage == "PREEMPTED":
                provider_signal = "preempted"
            elif message:
                inferred = _classify_cli_error_signal(message)
                if inferred != "transient_cli_error":
                    provider_signal = inferred
            if exit_code is None:
                exit_code = 1
        else:
            state = AttemptState.RUNNING

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and state in _TERMINAL_STATES:
                tracked.active = False
                if not tracked.reconciled:
                    cost_usd = compute_hf_cost_usd(
                        elapsed_sec,
                        tracked.hourly_rate_usd,
                        overhead_sec=tracked.setup_sec,
                    )
                    self._pending_usage.append(
                        UsageEvent(
                            pool=h.pool,
                            provider=self.name,
                            sku=h.sku,
                            job_id=h.job_id,
                            attempt=h.attempt,
                            units=cost_usd,
                            unit="usd",
                            source="reconciled",
                            recorded_at=utc_now(),
                            extra={
                                "remote_id": h.remote_id,
                                "elapsed_sec": elapsed_sec,
                                "overhead_sec": tracked.setup_sec,
                                "hourly_rate_usd": tracked.hourly_rate_usd,
                            },
                        )
                    )
                    tracked.reconciled = True

        return AttemptStatus(
            state=state,
            exit_code=exit_code,
            provider_signal=provider_signal,
            elapsed_sec=elapsed_sec,
            message=message,
            extra={"stage": stage} if stage else {},
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        token = self._require_token()
        result = self.runner.run(
            [self.cli_bin, "jobs", "logs", h.remote_id],
            env={"HF_TOKEN": token},
            timeout_sec=30.0,
        )
        text = result.stdout if result.returncode == 0 else ""
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if text and tracked is not None:
                tracked.log_tail = text
            elif not text and tracked is not None:
                text = tracked.log_tail
        if not text:
            return ""
        lines = text.splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            outputs = dict(tracked.outputs) if tracked is not None else {}
            rclone_out_remote = (
                tracked.rclone_out_remote
                if tracked is not None and tracked.rclone_out_remote
                else (str(h.extra.get("rclone_out_remote") or "").strip() or None)
            )
            rclone_config_path = (
                tracked.rclone_config_path
                if tracked is not None and tracked.rclone_config_path
                else (str(Path(self.rclone_config_path).expanduser()) if self.rclone_config_path else None)
            )
            cached_logs = tracked.log_tail if tracked is not None else ""

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        written_set: set[str] = set()

        if rclone_out_remote:
            rclone_env = {"RCLONE_CONFIG": rclone_config_path} if rclone_config_path else None
            pull_res = self.runner.run(
                [self.rclone_bin, "copy", rclone_out_remote, str(dest_resolved)],
                env=rclone_env,
                timeout_sec=300.0,
            )
            if pull_res.returncode == 0:
                for dp, dns, fns in os.walk(dest_resolved):
                    dns.sort()
                    for fn in sorted(fns):
                        fp = Path(dp) / fn
                        if fp.is_symlink() or not fp.is_file():
                            continue
                        try:
                            rel = fp.resolve().relative_to(dest_resolved).as_posix()
                        except ValueError:
                            continue
                        written_set.add(rel)

        if not outputs:
            raw_logs = cached_logs
            if not raw_logs or HF_JOBS_OUTPUT_MARKER_BEGIN not in raw_logs:
                token = resolve_hf_token(token_path=self.token_path)
                if token:
                    log_res = self.runner.run(
                        [self.cli_bin, "jobs", "logs", h.remote_id],
                        env={"HF_TOKEN": token},
                        timeout_sec=30.0,
                    )
                    if log_res.returncode == 0 and log_res.stdout:
                        raw_logs = log_res.stdout
                        with self._lock:
                            t = self._runs.get(h.remote_id)
                            if t is not None:
                                t.log_tail = raw_logs
            inline_outputs = _extract_inline_outputs_from_logs(raw_logs)
            if inline_outputs:
                outputs.update(inline_outputs)
                with self._lock:
                    t = self._runs.get(h.remote_id)
                    if t is not None:
                        t.outputs.update(inline_outputs)

        for rel_path in sorted(outputs):
            content = outputs[rel_path]
            if not isinstance(content, (bytes, bytearray)):
                continue
            safe_rel = _safe_rel_output_path(rel_path)
            if not safe_rel:
                continue
            target = (dest_resolved / safe_rel).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(content))
            written_set.add(safe_rel)
        return sorted(written_set)

    def cancel(self, h: Handle) -> None:
        token = self._require_token()
        self.runner.run(
            [self.cli_bin, "jobs", "cancel", h.remote_id],
            env={"HF_TOKEN": token},
            timeout_sec=30.0,
        )
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.active = False

    def reap_orphans(self) -> list[str]:
        token = self._require_token()
        result = self.runner.run(
            [self.cli_bin, "jobs", "ps"],
            env={"HF_TOKEN": token},
            timeout_sec=30.0,
        )
        if result.returncode != 0:
            return []
        active_remote = _parse_ps_active_jobs(result.stdout)
        with self._lock:
            known_active = {rid for rid, run in self._runs.items() if run.active}
        reaped: list[str] = []
        for remote_id in active_remote:
            if remote_id in known_active:
                continue
            cancel_res = self.runner.run(
                [self.cli_bin, "jobs", "cancel", remote_id],
                env={"HF_TOKEN": token},
                timeout_sec=30.0,
            )
            if cancel_res.returncode == 0:
                reaped.append(remote_id)
        return reaped

    def reconcile_usage(self) -> list[UsageEvent]:
        with self._lock:
            events = list(self._pending_usage)
            self._pending_usage.clear()
        return events

    def _require_token(self) -> str:
        token = resolve_hf_token(token_path=self.token_path)
        if not token:
            raise HFJobsAuthError()
        return token

    def _evaluate_sku(
        self,
        sku: SkuSpec,
        spec: JobSpec,
        state: QuotaState,
        now: datetime,
    ) -> Quote | Reject:
        if not _hf_gpu_matches(spec.resources.gpu, sku.gpu):
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested gpu={spec.resources.gpu}, sku has {sku.gpu}",
            )

        if sku.gpus < spec.resources.gpus:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested {spec.resources.gpus} GPUs, sku has {sku.gpus}",
            )

        if sku.vram_gb < spec.resources.min_vram_gb:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.VRAM,
                detail=f"sku vram {sku.vram_gb}GB < min_vram_gb {spec.resources.min_vram_gb}GB",
            )

        if sku.cpu_cores > 0 and spec.resources.cpu > sku.cpu_cores:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_CPU,
                detail=f"sku cpu_cores {sku.cpu_cores} < requested cpu {spec.resources.cpu}",
            )

        if sku.mem_gb > 0 and spec.resources.mem_gb > sku.mem_gb:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_MEM,
                detail=f"sku mem_gb {sku.mem_gb}GB < requested mem_gb {spec.resources.mem_gb}GB",
            )

        if not spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes * 0.8:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} > 80% of cap {sku.max_runtime_minutes}",
            )
        if spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} > cap {sku.max_runtime_minutes}",
            )

        cooldown = state.cooldowns.get((self.name, sku.sku))
        if cooldown is not None and cooldown.until > now:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.COOLDOWN,
                detail=f"cooldown until {cooldown.until.isoformat()} ({cooldown.reason})",
            )

        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        est_run_sec = max(1, int((est_minutes * 60) / max(sku.speed_factor, 0.05)))
        est_start_sec = max(0, sku.setup_sec)
        est_cost_units = compute_hf_cost_usd(est_run_sec, sku.units_per_hour, overhead_sec=est_start_sec)

        pool = state.pools.get(sku.pool)
        reasons: list[str] = []
        est_cash_usd = 0.0

        if pool is not None:
            if pool.exhausted_until is not None and pool.exhausted_until > now:
                return Reject(
                    provider=self.name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool exhausted until {pool.exhausted_until.isoformat()}",
                )

            if pool.unit != "none":
                required_with_margin = est_cost_units * 1.2
                if required_with_margin > 0 and pool.remaining <= required_with_margin:
                    return Reject(
                        provider=self.name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.POOL_EMPTY,
                        detail=f"remaining {pool.remaining:.3f} {pool.unit} <= required {required_with_margin:.3f}",
                    )

            if pool.is_cash:
                cash_rate = pool.cash_equiv_rate if pool.cash_equiv_rate > 0 else (1.0 if pool.unit == "usd" else 0.0)
                est_cash_usd = round(est_cost_units * cash_rate, 6)
                if est_cash_usd > spec.max_cash_usd:
                    return Reject(
                        provider=self.name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.CASH_CAP,
                        detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                    )

            shadow_rate, rate_reason = compute_shadow_rate(pool, now)
            if pool.is_cash and shadow_rate == 0.0 and pool.unit == "usd":
                shadow_rate = 1.0
            shadow_cost_usd = round(est_cost_units * shadow_rate, 6)
            reasons.append(rate_reason)
        else:
            est_cash_usd = est_cost_units
            if est_cash_usd > spec.max_cash_usd:
                return Reject(
                    provider=self.name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.CASH_CAP,
                    detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                )
            shadow_cost_usd = est_cash_usd
            reasons.append("cash overflow default (lambda=1.0000)")

        alpha = _URGENCY_ALPHA[spec.urgency]
        score = shadow_cost_usd + alpha * (est_start_sec + est_run_sec)
        reasons.append(f"rate=${sku.units_per_hour:.2f}/h")
        reasons.append(f"flavor={HF_JOBS_SKU_FLAVORS[sku.sku]}")
        reasons.append(f"est_total_sec={est_start_sec + est_run_sec}")

        return Quote(
            provider=self.name,
            sku=sku.sku,
            pool=sku.pool,
            est_cost_units=est_cost_units,
            shadow_cost_usd=shadow_cost_usd,
            est_cash_usd=est_cash_usd,
            est_start_sec=est_start_sec,
            est_run_sec=est_run_sec,
            score=score,
            vram_gb=sku.vram_gb,
            reasons=reasons,
            extra={
                "flavor": HF_JOBS_SKU_FLAVORS[sku.sku],
                "hourly_rate_usd": sku.units_per_hour,
            },
        )

    def _select_sku_for_launch(self, spec: JobSpec) -> SkuSpec:
        caps = self.capabilities()
        requested_sku = spec.extra.get("_sku")
        if requested_sku:
            for sku in caps.skus:
                if sku.sku == requested_sku:
                    return sku

        matching: list[SkuSpec] = []
        for sku in caps.skus:
            if not _hf_gpu_matches(spec.resources.gpu, sku.gpu):
                continue
            if sku.vram_gb < spec.resources.min_vram_gb:
                continue
            if sku.gpus < spec.resources.gpus:
                continue
            if sku.cpu_cores > 0 and spec.resources.cpu > sku.cpu_cores:
                continue
            if sku.mem_gb > 0 and spec.resources.mem_gb > sku.mem_gb:
                continue
            matching.append(sku)

        if not matching:
            raise HFJobsProviderError(
                f"No HF Jobs SKU satisfies resources={spec.resources.model_dump()}",
                provider_signal="capacity_no_matching_sku",
            )
        matching.sort(key=lambda s: (s.units_per_hour, s.vram_gb, s.sku))
        return matching[0]

    def _pick_best_reject(self, rejects: list[Reject]) -> Reject:
        if not rejects:
            return Reject(provider=self.name, pool=self.pool_name, reason=RejectReason.UNSUPPORTED)
        priority = {
            RejectReason.POOL_EMPTY: 0,
            RejectReason.RUNTIME_LIMIT: 1,
            RejectReason.CASH_CAP: 2,
            RejectReason.COOLDOWN: 3,
            RejectReason.VRAM: 4,
            RejectReason.INSUFFICIENT_CPU: 5,
            RejectReason.INSUFFICIENT_MEM: 6,
            RejectReason.UNSUPPORTED: 7,
        }
        return min(rejects, key=lambda r: priority.get(r.reason, 99))
