from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from gpupie.bundle import WorkspaceBundleError, pack_workspace_bundle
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
from gpupie.telemetry import sanitize_telemetry

MODAL_POOL_NAME = "modal-free"
MODAL_APP_NAME = "gpupie-modal-runner"
MODAL_PYTHON_VERSION = f"{sys.version_info.major}.{sys.version_info.minor}"
MODAL_MAX_RUNTIME_MINUTES = 1440
MODAL_MAX_TIMEOUT_SEC = 86400
MODAL_MIN_TIMEOUT_SEC = 300
MODAL_TIMEOUT_GRACE_SEC = 60
MODAL_STARTUP_TIMEOUT_SEC = 300
MODAL_DEFAULT_SETUP_SEC = 30
MODAL_DEFAULT_MAX_SLOTS = 4
MODAL_DEFAULT_CPU_CORES = 4.0
MODAL_DEFAULT_MEMORY_MB = 16384
MODAL_MAX_BUNDLE_FILE_BYTES = 512 * 1024
MODAL_MAX_INPUT_FILE_BYTES = 4 * 1024 * 1024
MODAL_MAX_OUTPUT_FILE_BYTES = 4 * 1024 * 1024
MODAL_MAX_TOTAL_OUTPUT_BYTES = 16 * 1024 * 1024
MODAL_LOG_TAIL_CHARS = 32768
MODAL_REMOTE_WORK_ROOT = "/tmp/gpupie_modal_job"
MODAL_REMOTE_RCLONE_CONF = "/tmp/.gpupie_modal_rclone.conf"
MODAL_DEFAULT_CACHE_VOLUME_NAME = "gpupie-cache"
MODAL_DEFAULT_CACHE_MOUNT_PATH = "/cache"
DEFAULT_MODAL_ENV_PATH = Path("/etc/qstrategy/notify.env")
DEFAULT_MODAL_TOML_PATH = Path.home() / ".modal.toml"

MODAL_SKU_GPU_MAP: dict[str, str | None] = {
    "modal-cpu": None,
    "modal-l4": "L4",
    "modal-l4x2": "L4:2",
    "modal-l40s": "L40S",
    "modal-a100-80": "A100-80GB",
    "modal-a100-80x2": "A100-80GB:2",
    "modal-a100-80x4": "A100-80GB:4",
    "modal-h100": "H100",
    "modal-h100x2": "H100:2",
}

MODAL_BASE_GPU_RATES_USD_PER_HOUR: dict[str, float] = {
    "modal-cpu": 0.00,
    "modal-l4": 0.74,
    "modal-l4x2": 1.48,
    "modal-l40s": 1.74,
    "modal-a100-80": 2.69,
    "modal-a100-80x2": 5.38,
    "modal-a100-80x4": 10.76,
    "modal-h100": 3.69,
    "modal-h100x2": 7.38,
}

MODAL_CPU_RAM_OVERHEAD_USD_PER_HOUR: dict[str, float] = {
    "modal-cpu": 0.25,
    "modal-l4": 0.21,
    "modal-l4x2": 0.21,
    "modal-l40s": 0.21,
    "modal-a100-80": 0.26,
    "modal-a100-80x2": 0.26,
    "modal-a100-80x4": 0.26,
    "modal-h100": 0.26,
    "modal-h100x2": 0.26,
}

MODAL_SKU_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "sku": "modal-cpu",
        "gpu": "none",
        "vram_gb": 0,
        "gpus": 1,
        "cpu_cores": 64.0,
        "mem_gb": 256.0,
        "speed_factor": 1.0,
    },
    {
        "sku": "modal-l4",
        "gpu": "l4",
        "vram_gb": 24,
        "gpus": 1,
        "cpu_cores": 32.0,
        "mem_gb": 128.0,
        "speed_factor": 1.0,
    },
    {
        "sku": "modal-l4x2",
        "gpu": "l4",
        "vram_gb": 24,
        "gpus": 2,
        "cpu_cores": 64.0,
        "mem_gb": 256.0,
        "speed_factor": 1.0,
    },
    {
        "sku": "modal-l40s",
        "gpu": "l40s",
        "vram_gb": 48,
        "gpus": 1,
        "cpu_cores": 32.0,
        "mem_gb": 128.0,
        "speed_factor": 1.8,
    },
    {
        "sku": "modal-a100-80",
        "gpu": "a100-80",
        "vram_gb": 80,
        "gpus": 1,
        "cpu_cores": 32.0,
        "mem_gb": 128.0,
        "speed_factor": 2.5,
    },
    {
        "sku": "modal-a100-80x2",
        "gpu": "a100-80",
        "vram_gb": 80,
        "gpus": 2,
        "cpu_cores": 64.0,
        "mem_gb": 256.0,
        "speed_factor": 2.5,
    },
    {
        "sku": "modal-a100-80x4",
        "gpu": "a100-80",
        "vram_gb": 80,
        "gpus": 4,
        "cpu_cores": 64.0,
        "mem_gb": 256.0,
        "speed_factor": 2.5,
    },
    {
        "sku": "modal-h100",
        "gpu": "h100",
        "vram_gb": 80,
        "gpus": 1,
        "cpu_cores": 32.0,
        "mem_gb": 128.0,
        "speed_factor": 3.2,
    },
    {
        "sku": "modal-h100x2",
        "gpu": "h100",
        "vram_gb": 80,
        "gpus": 2,
        "cpu_cores": 64.0,
        "mem_gb": 256.0,
        "speed_factor": 3.2,
    },
)

MODAL_DEFAULT_RATES_USD_PER_HOUR: dict[str, float] = {
    sku: round(MODAL_BASE_GPU_RATES_USD_PER_HOUR[sku] + MODAL_CPU_RAM_OVERHEAD_USD_PER_HOUR[sku], 4)
    for sku in MODAL_SKU_GPU_MAP
}

MODAL_EXTRA_CPU_USD_PER_CORE_HOUR = 0.0472
MODAL_EXTRA_RAM_USD_PER_GB_HOUR = 0.0080

MODAL_DEFAULT_PIP_PACKAGES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "torch",
)

EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)

EXCLUDE_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".parquet",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".bin",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".xz",
        ".zst",
        ".mp4",
        ".mov",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
        ".db",
        ".sqlite",
        ".sqlite3",
    }
)

_URGENCY_ALPHA = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_IMAGE_CACHE: dict[tuple[str, tuple[str, ...]], Any] = {}


class ModalProviderError(RuntimeError):
    def __init__(self, message: str, provider_signal: str) -> None:
        super().__init__(message)
        self.provider_signal = provider_signal


class CodeBundleError(WorkspaceBundleError):
    pass


@dataclass(frozen=True)
class ModalLaunchRequest:
    job_id: str
    attempt: int
    sku: str
    gpu: str | None
    cpu_cores: float
    memory_mb: int
    timeout_sec: int
    startup_timeout_sec: int
    code_bundle: bytes
    entry: list[str]
    env: dict[str, str]
    inputs: dict[str, bytes] = field(default_factory=dict)
    packages: tuple[str, ...] = MODAL_DEFAULT_PIP_PACKAGES
    rclone_conf: bytes | None = None
    app_name: str = MODAL_APP_NAME
    keep_warm: int = 0
    min_containers: int = 0
    pull_globs: tuple[str, ...] = ()
    cache_volume_name: str | None = None
    cache_mount_path: str = MODAL_DEFAULT_CACHE_MOUNT_PATH


@dataclass
class ModalPollResult:
    state: AttemptState
    exit_code: int | None = None
    provider_signal: str | None = None
    elapsed_sec: float = 0.0
    message: str = ""
    log_tail: str = ""
    outputs: dict[str, bytes] = field(default_factory=dict)
    telemetry: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ModalBackend(Protocol):
    def submit(self, request: ModalLaunchRequest) -> str: ...

    def poll(self, remote_id: str) -> ModalPollResult: ...

    def cancel(self, remote_id: str) -> None: ...

    def list_active(self) -> list[str]: ...


def compute_modal_timeout_sec(max_minutes: int) -> int:
    requested = int(max_minutes) * 60 + MODAL_TIMEOUT_GRACE_SEC
    return min(MODAL_MAX_TIMEOUT_SEC, max(MODAL_MIN_TIMEOUT_SEC, requested))


def compute_pessimistic_rate_usd_per_hour(
    sku: str,
    *,
    cpu_cores: float = MODAL_DEFAULT_CPU_CORES,
    mem_gb: float = MODAL_DEFAULT_MEMORY_MB / 1024.0,
    rate_overrides: dict[str, float] | None = None,
) -> float:
    if rate_overrides and sku in rate_overrides:
        base_rate = float(rate_overrides[sku])
    elif sku in MODAL_DEFAULT_RATES_USD_PER_HOUR:
        base_rate = MODAL_DEFAULT_RATES_USD_PER_HOUR[sku]
    else:
        raise ValueError(f"Unknown Modal SKU: {sku}")

    extra_cpu = max(0.0, float(cpu_cores) - MODAL_DEFAULT_CPU_CORES)
    extra_ram = max(0.0, float(mem_gb) - (MODAL_DEFAULT_MEMORY_MB / 1024.0))
    extra_rate = extra_cpu * MODAL_EXTRA_CPU_USD_PER_CORE_HOUR + extra_ram * MODAL_EXTRA_RAM_USD_PER_GB_HOUR
    return round(base_rate + extra_rate, 6)


def compute_pessimistic_cost_usd(
    elapsed_sec: float,
    hourly_rate_usd: float,
    *,
    overhead_sec: float = 0.0,
) -> float:
    billable_sec = max(0.0, float(elapsed_sec)) + max(0.0, float(overhead_sec))
    return round((billable_sec / 3600.0) * float(hourly_rate_usd), 6)


def _read_env_file(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    try:
        if not env_path.is_file():
            return env
        raw_text = env_path.read_text(encoding="utf-8")
    except OSError:
        return env
    for raw in raw_text.splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            env[key] = value.strip().strip('"').strip("'")
    return env


def _read_modal_toml_credentials(toml_path: Path) -> tuple[str, str] | None:
    try:
        if not toml_path.is_file():
            return None
        parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(parsed, dict):
        return None

    active_section: dict[str, Any] | None = None
    for section in parsed.values():
        if isinstance(section, dict) and section.get("active") is True:
            active_section = section
            break
    if active_section is None:
        default_section = parsed.get("default")
        if isinstance(default_section, dict):
            active_section = default_section
    if active_section is None:
        for section in parsed.values():
            if isinstance(section, dict) and section.get("token_id") and section.get("token_secret"):
                active_section = section
                break
    if active_section is None:
        return None

    token_id = str(active_section.get("token_id", "")).strip()
    token_secret = str(active_section.get("token_secret", "")).strip()
    if token_id and token_secret:
        return token_id, token_secret
    return None


def _parse_optional_nonneg_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _resolve_modal_cli_bin(modal_bin: str | None = None) -> str | None:
    if modal_bin:
        return modal_bin
    found = shutil.which("modal")
    if found:
        return found
    sibling = Path(sys.executable).parent / "modal"
    if sibling.is_file():
        return str(sibling)
    resolved_sibling = Path(sys.executable).resolve().parent / "modal"
    if resolved_sibling.is_file():
        return str(resolved_sibling)
    return None


def stop_modal_app(
    app_id: str,
    *,
    modal_bin: str | None = None,
    profile: str | None = None,
    timeout_sec: float = 15.0,
) -> bool:
    clean_id = str(app_id or "").strip()
    if not clean_id or not clean_id.startswith("ap-"):
        return False
    resolved_bin = _resolve_modal_cli_bin(modal_bin)
    if not resolved_bin:
        print(
            f"[gpupie:modal] modal CLI not found; cannot stop app {clean_id}",
            file=sys.stderr,
            flush=True,
        )
        return False
    cmd = [resolved_bin, "app", "stop", "-y", clean_id]
    if profile:
        cmd.extend(["--profile", profile])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        print(
            f"[gpupie:modal] modal app stop {clean_id} failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return False
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        print(
            f"[gpupie:modal] modal app stop {clean_id} failed: {detail}",
            file=sys.stderr,
            flush=True,
        )
        return False
    return True


def fetch_modal_billing_summary(
    period: str = "this month",
    *,
    modal_bin: str | None = None,
    profile: str | None = None,
    timeout_sec: float = 15.0,
) -> dict[str, Any] | None:
    resolved_bin = _resolve_modal_cli_bin(modal_bin)
    if not resolved_bin:
        return None
    cmd = [resolved_bin, "billing", "summary", "--for", period, "--json"]
    if profile:
        cmd.extend(["--profile", profile])
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_modal_billing_summary(
    payload: Mapping[str, Any] | None,
    *,
    pool_name: str = MODAL_POOL_NAME,
    provider_name: str = "modal",
    period: str = "this month",
    now: datetime | None = None,
) -> UsageEvent | None:
    if not isinstance(payload, Mapping):
        return None
    metered_cost = _parse_optional_nonneg_float(payload.get("metered_cost"))
    billed_cost = _parse_optional_nonneg_float(payload.get("billed_cost"))
    effective_usd = metered_cost if metered_cost is not None else billed_cost
    if effective_usd is None:
        return None
    extra: dict[str, Any] = {
        "billing_source": "modal_billing_api",
        "period": period,
        "metered_cost_usd": round(metered_cost, 6) if metered_cost is not None else None,
        "billed_cost_usd": round(billed_cost, 6) if billed_cost is not None else None,
    }
    if isinstance(payload.get("adjustments"), Mapping):
        extra["adjustments"] = dict(payload["adjustments"])
    if isinstance(payload.get("metered_cost_breakdown"), Mapping):
        extra["metered_cost_breakdown"] = dict(payload["metered_cost_breakdown"])
    return UsageEvent(
        pool=pool_name,
        provider=provider_name,
        sku="modal-billing",
        job_id=None,
        attempt=None,
        units=round(effective_usd, 6),
        unit="usd",
        source="reconciled",
        recorded_at=now or utc_now(),
        extra=extra,
    )


def resolve_modal_credentials(
    env_path: Path = DEFAULT_MODAL_ENV_PATH,
    toml_path: Path = DEFAULT_MODAL_TOML_PATH,
) -> tuple[str, str] | None:
    token_id = os.environ.get("MODAL_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_TOKEN_SECRET", "").strip()
    if token_id and token_secret:
        return token_id, token_secret

    file_env = _read_env_file(Path(env_path))
    token_id = token_id or file_env.get("MODAL_TOKEN_ID", "").strip()
    token_secret = token_secret or file_env.get("MODAL_TOKEN_SECRET", "").strip()
    if token_id and token_secret:
        return token_id, token_secret

    return _read_modal_toml_credentials(Path(toml_path).expanduser())


def pack_code_bundle(
    root: str | Path,
    *,
    max_file_bytes: int = MODAL_MAX_BUNDLE_FILE_BYTES,
    exclude_dirs: frozenset[str] = EXCLUDE_DIR_NAMES,
    exclude_suffixes: frozenset[str] = EXCLUDE_FILE_SUFFIXES,
    extra_packages: Mapping[str, str | Path] | None = None,
    include_paths: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
) -> bytes:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise CodeBundleError(f"Code root does not exist: {root_path}")
    if not root_path.is_dir():
        raise CodeBundleError(f"Code root is not a directory: {root_path}")
    try:
        return pack_workspace_bundle(
            root_path,
            max_file_bytes=max_file_bytes,
            exclude_dirs=exclude_dirs,
            exclude_suffixes=exclude_suffixes,
            extra_packages=extra_packages,
            include_paths=include_paths,
            extra_exclude_dirs=extra_exclude_dirs,
            strict_max_size=True,
        )
    except WorkspaceBundleError as exc:
        raise CodeBundleError(str(exc)) from exc


def _collect_inline_inputs(spec: JobSpec, max_file_bytes: int = MODAL_MAX_INPUT_FILE_BYTES) -> dict[str, bytes]:
    collected: dict[str, bytes] = {}
    for data_ref in spec.inputs:
        src = Path(data_ref.uri).expanduser()
        if not src.exists():
            continue
        if src.is_file():
            if src.stat().st_size <= max_file_bytes:
                collected[data_ref.name] = src.read_bytes()
        elif src.is_dir():
            for child in sorted(src.rglob("*")):
                if child.is_file() and child.stat().st_size <= max_file_bytes:
                    rel = f"{data_ref.name}/{child.relative_to(src).as_posix()}"
                    collected[rel] = child.read_bytes()
    return collected


def _read_rclone_conf(rclone_config_path: str | Path | None) -> bytes | None:
    candidate_raw = (
        rclone_config_path
        if rclone_config_path is not None
        else os.environ.get("RCLONE_CONFIG") or os.path.expanduser("~/.config/rclone/rclone.conf")
    )
    if not candidate_raw:
        return None
    candidate = Path(candidate_raw).expanduser()
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.read_bytes()
    except OSError:
        return None
    return None


def modal_container_entry(
    code_bundle: bytes,
    entry: list[str],
    env_vars: dict[str, str],
    inputs: dict[str, bytes],
    job_timeout_sec: float,
    rclone_conf: bytes | None = None,
    work_root: str = MODAL_REMOTE_WORK_ROOT,
    pull_globs: list[str] | tuple[str, ...] = (),
    max_output_file_bytes: int = MODAL_MAX_OUTPUT_FILE_BYTES,
    max_total_output_bytes: int = MODAL_MAX_TOTAL_OUTPUT_BYTES,
    log_tail_chars: int = MODAL_LOG_TAIL_CHARS,
    cache_volume_name: str | None = None,
) -> dict[str, Any]:
    import io as _io
    import math as _math
    import os as _os
    import shutil as _shutil
    import subprocess as _subprocess
    import tarfile as _tarfile
    import threading as _threading
    import time as _time
    from pathlib import Path as _Path

    t0 = _time.monotonic()
    root = _Path(work_root) / f"{env_vars.get('MAGPIE_JOB_ID', 'job')}-{env_vars.get('MAGPIE_ATTEMPT', '1')}"
    code_dir = root / "code"
    in_dir = root / "in"
    out_dir = root / "out"
    ckpt_dir = root / "ckpt"
    conf_path = "/tmp/.gpupie_modal_rclone.conf"

    _shutil.rmtree(root, ignore_errors=True)
    for directory in (code_dir, in_dir, out_dir, ckpt_dir):
        directory.mkdir(parents=True, exist_ok=True)

    with _tarfile.open(fileobj=_io.BytesIO(code_bundle), mode="r:gz") as tf:
        tf.extractall(code_dir, filter="data")

    in_resolved = in_dir.resolve()
    for rel_name, raw_bytes in inputs.items():
        target = (in_dir / rel_name).resolve()
        try:
            target.relative_to(in_resolved)
        except ValueError:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw_bytes)

    env = dict(_os.environ)
    env.update(env_vars)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{code_dir}:{prev_pp}" if prev_pp else str(code_dir)
    env["MAGPIE_IN"] = str(in_dir)
    env["MAGPIE_OUT"] = str(out_dir)
    env["MAGPIE_CKPT"] = str(ckpt_dir)

    exec_status = "FAILED"
    returncode = 1
    combined_log = ""
    provider_signal: str | None = None
    error: str | None = None
    output_files: dict[str, bytes] = {}
    telemetry: dict[str, float] = {}

    _tel_stop = _threading.Event()
    _tel_lock = _threading.Lock()
    _gpu_utils: list[float] = []
    _vram_peaks_gb: list[float] = []
    _cpu_utils: list[float] = []

    def _sample_once() -> None:
        try:
            if _shutil.which("nvidia-smi"):
                smi = _subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if smi.returncode == 0 and smi.stdout:
                    row_utils: list[float] = []
                    row_mems: list[float] = []
                    for raw_line in smi.stdout.splitlines():
                        parts = [p.strip() for p in raw_line.split(",")]
                        if len(parts) < 2:
                            continue
                        try:
                            u = float(parts[0])
                            m = float(parts[1])
                        except ValueError:
                            continue
                        if _math.isfinite(u) and _math.isfinite(m) and u >= 0.0 and m >= 0.0:
                            row_utils.append(min(100.0, u))
                            row_mems.append(m)
                    if row_utils:
                        with _tel_lock:
                            _gpu_utils.append(sum(row_utils) / len(row_utils))
                            _vram_peaks_gb.append(max(row_mems) / 1024.0)
        except Exception:
            pass
        try:
            cpu_pct = (_os.getloadavg()[0] / max(1, _os.cpu_count() or 1)) * 100.0
            if _math.isfinite(cpu_pct):
                with _tel_lock:
                    _cpu_utils.append(min(100.0, max(0.0, cpu_pct)))
        except Exception:
            pass

    def _sample_loop() -> None:
        try:
            if _tel_stop.wait(0.2):
                return
            while not _tel_stop.is_set():
                _sample_once()
                if _tel_stop.wait(5.0):
                    break
        except Exception:
            return

    try:
        if rclone_conf:
            fd = _os.open(conf_path, _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC, 0o600)
            with _os.fdopen(fd, "wb") as fh:
                fh.write(rclone_conf)
            _os.chmod(conf_path, 0o600)
            env["RCLONE_CONFIG"] = conf_path

        _tel_thread = _threading.Thread(target=_sample_loop, daemon=True)
        _tel_thread.start()
        try:
            proc = _subprocess.run(
                list(entry),
                cwd=str(code_dir),
                env=env,
                stdout=_subprocess.PIPE,
                stderr=_subprocess.STDOUT,
                text=True,
                timeout=job_timeout_sec,
            )
            returncode = proc.returncode
            combined_log = proc.stdout or ""
            exec_status = "OK" if returncode == 0 else "FAILED"
        except _subprocess.TimeoutExpired as exc:
            exec_status = "TIMEOUT"
            returncode = 124
            provider_signal = "deadline_timeout"
            raw_out = exc.stdout
            if isinstance(raw_out, bytes):
                combined_log = raw_out.decode("utf-8", "replace")
            else:
                combined_log = raw_out or ""
            error = f"Modal job timed out after {job_timeout_sec:.0f}s"
        finally:
            _tel_stop.set()
            _tel_thread.join(timeout=1.0)
            with _tel_lock:
                _empty = not _gpu_utils and not _cpu_utils
            if _empty:
                _sample_once()
            with _tel_lock:
                if _gpu_utils:
                    telemetry["gpu_util_avg"] = round(sum(_gpu_utils) / len(_gpu_utils), 2)
                if _vram_peaks_gb:
                    telemetry["vram_peak_gb"] = round(max(_vram_peaks_gb), 3)
                if _cpu_utils:
                    telemetry["cpu_util_avg"] = round(sum(_cpu_utils) / len(_cpu_utils), 2)

        total_bytes = 0
        for item in sorted(out_dir.rglob("*")):
            if not item.is_file() or item.is_symlink():
                continue
            size = item.stat().st_size
            if size > max_output_file_bytes:
                continue
            if total_bytes + size > max_total_output_bytes:
                break
            rel = item.relative_to(out_dir).as_posix()
            output_files[rel] = item.read_bytes()
            total_bytes += size

        code_resolved = code_dir.resolve()
        for pattern in pull_globs or ():
            clean_pattern = str(pattern).strip().lstrip("/")
            if not clean_pattern:
                continue
            for item in sorted(code_dir.glob(clean_pattern)):
                if not item.is_file() or item.is_symlink():
                    continue
                resolved = item.resolve()
                try:
                    rel = resolved.relative_to(code_resolved).as_posix()
                except ValueError:
                    continue
                if rel in output_files:
                    continue
                size = item.stat().st_size
                if size > max_output_file_bytes:
                    continue
                if total_bytes + size > max_total_output_bytes:
                    break
                output_files[rel] = item.read_bytes()
                total_bytes += size
    finally:
        if rclone_conf:
            try:
                _os.remove(conf_path)
            except FileNotFoundError:
                pass
        if cache_volume_name:
            try:
                import modal as _modal

                if not getattr(_modal, "is_local", lambda: True)():
                    _vol_cls = getattr(_modal, "Volume", None)
                    if _vol_cls is not None and hasattr(_vol_cls, "from_name"):
                        _vol = _vol_cls.from_name(cache_volume_name)
                        if hasattr(_vol, "commit"):
                            _vol.commit()
            except Exception as exc:
                import sys as _sys

                print(f"[gpupie:modal] vol.commit failed: {exc}", file=_sys.stderr, flush=True)

    elapsed_sec = round(max(0.0, _time.monotonic() - t0), 3)
    payload: dict[str, Any] = {
        "exec_status": exec_status,
        "returncode": returncode,
        "log_tail": combined_log[-log_tail_chars:],
        "files": output_files,
        "elapsed_sec": elapsed_sec,
        "telemetry": telemetry,
    }
    if provider_signal:
        payload["provider_signal"] = provider_signal
    if error:
        payload["error"] = error
    return payload


def _modal_image(modal_mod: Any, packages: tuple[str, ...]) -> Any:
    cache_key = (MODAL_PYTHON_VERSION, packages)
    image = _IMAGE_CACHE.get(cache_key)
    if image is None:
        image = modal_mod.Image.debian_slim(python_version=MODAL_PYTHON_VERSION).apt_install("rclone")
        if packages:
            image = image.pip_install(*packages)
        _IMAGE_CACHE[cache_key] = image
    return image


_MODAL_AUTH_TOKENS = (
    "auth",
    "authentication",
    "401",
    "403",
    "unauthorized",
    "unauthenticated",
    "forbidden",
    "invalid token",
    "expired token",
    "missing token",
)
_MODAL_RATE_LIMIT_TOKENS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "please wait and retry",
    "429",
)
_MODAL_QUOTA_TOKENS = (
    "credit",
    "billing",
    "spending limit",
    "spending cap",
    "monthly quota",
    "insufficient funds",
    "insufficient balance",
    "quota exhausted",
    "quota exceeded",
)
_MODAL_DEADLINE_TOKENS = ("timeout", "deadline")
_MODAL_CAPACITY_TOKENS = ("capacity", "unavailable", "resource_exhausted", "resourceexhausted")


def _classify_modal_exception_signal(exc: Exception) -> str:
    name = type(exc).__name__.lower()
    text = f"{name}: {exc}".lower()
    if any(tok in text for tok in _MODAL_RATE_LIMIT_TOKENS):
        return "capacity_rate_limited"
    if any(tok in text for tok in _MODAL_AUTH_TOKENS):
        return f"auth_{name}"
    if any(tok in text for tok in _MODAL_QUOTA_TOKENS):
        return f"quota_{name}"
    if any(tok in text for tok in _MODAL_DEADLINE_TOKENS):
        return f"deadline_{name}"
    if any(tok in text for tok in _MODAL_CAPACITY_TOKENS):
        return f"capacity_{name}"
    return f"transient_{name}"


@dataclass
class _SdkRunState:
    remote_id: str
    started_monotonic: float
    result: ModalPollResult = field(default_factory=lambda: ModalPollResult(state=AttemptState.PENDING))
    call_obj: Any = None
    app_id: str | None = None
    cancelled: bool = False


def _cache_env_vars(cache_mount_path: str) -> dict[str, str]:
    mount = cache_mount_path.rstrip("/") or MODAL_DEFAULT_CACHE_MOUNT_PATH
    return {
        "HF_HOME": f"{mount}/hf",
        "PIP_CACHE_DIR": f"{mount}/pip",
        "TORCH_HOME": f"{mount}/torch",
        "GPUPIE_CACHE_DIR": mount,
    }


class SdkModalBackend:
    def __init__(
        self,
        *,
        env_path: Path = DEFAULT_MODAL_ENV_PATH,
        toml_path: Path = DEFAULT_MODAL_TOML_PATH,
        cache_volume_name: str | None = MODAL_DEFAULT_CACHE_VOLUME_NAME,
        cache_mount_path: str = MODAL_DEFAULT_CACHE_MOUNT_PATH,
    ) -> None:
        self.env_path = Path(env_path)
        self.toml_path = Path(toml_path)
        self.cache_volume_name = cache_volume_name
        self.cache_mount_path = cache_mount_path
        self._lock = threading.Lock()
        self._runs: dict[str, _SdkRunState] = {}

    def _import_modal(self) -> Any:
        try:
            import modal
        except ImportError as exc:
            raise ModalProviderError(
                "modal Python SDK is not installed",
                provider_signal="transient_modal_sdk_missing",
            ) from exc
        return modal

    def _resolve_credentials(self) -> tuple[str, str]:
        creds = resolve_modal_credentials(env_path=self.env_path, toml_path=self.toml_path)
        if creds is None:
            raise ModalProviderError(
                "Modal credentials not found in MODAL_TOKEN_ID/MODAL_TOKEN_SECRET, env file, or ~/.modal.toml",
                provider_signal="auth_missing_credentials",
            )
        return creds

    def submit(self, request: ModalLaunchRequest) -> str:
        credentials = self._resolve_credentials()
        modal_mod = self._import_modal()

        remote_id = f"modal-{request.job_id}-{request.attempt}-{uuid4().hex[:8]}"
        run_state = _SdkRunState(
            remote_id=remote_id,
            started_monotonic=time.monotonic(),
            result=ModalPollResult(state=AttemptState.RUNNING),
        )
        with self._lock:
            self._runs[remote_id] = run_state

        def _worker() -> None:
            try:
                app = modal_mod.App(request.app_name)
                fn_kwargs: dict[str, Any] = {
                    "image": _modal_image(modal_mod, request.packages),
                    "timeout": int(request.timeout_sec),
                    "startup_timeout": int(request.startup_timeout_sec),
                    "cpu": float(request.cpu_cores),
                    "memory": int(request.memory_mb),
                    "serialized": True,
                }
                if request.gpu is not None:
                    fn_kwargs["gpu"] = request.gpu

                volume_name = (
                    request.cache_volume_name
                    if request.cache_volume_name is not None
                    else self.cache_volume_name
                )
                mount_path = (request.cache_mount_path or self.cache_mount_path).rstrip("/") or MODAL_DEFAULT_CACHE_MOUNT_PATH
                launch_env = dict(request.env)
                mounted_volume_name: str | None = None
                if volume_name:
                    for k, v in _cache_env_vars(mount_path).items():
                        launch_env.setdefault(k, v)
                    volume_cls = getattr(modal_mod, "Volume", None)
                    if volume_cls is not None and hasattr(volume_cls, "from_name"):
                        vol = volume_cls.from_name(volume_name, create_if_missing=True)
                        fn_kwargs["volumes"] = {mount_path: vol}
                        mounted_volume_name = volume_name

                standalone_entry = types.FunctionType(
                    modal_container_entry.__code__,
                    {"__builtins__": __builtins__},
                    name="gpupie_modal_entry",
                    argdefs=modal_container_entry.__defaults__,
                )
                standalone_entry.__module__ = "__main__"
                standalone_entry.__qualname__ = "gpupie_modal_entry"
                remote_fn = app.function(**fn_kwargs)(standalone_entry)
                client = modal_mod.Client.from_credentials(*credentials)
                job_timeout = float(
                    max(MODAL_TIMEOUT_GRACE_SEC, int(request.timeout_sec) - MODAL_TIMEOUT_GRACE_SEC)
                )
                with app.run(client=client):
                    app_id = getattr(app, "app_id", None)
                    if isinstance(app_id, str) and app_id.strip():
                        with self._lock:
                            run_state.app_id = app_id.strip()
                    call = remote_fn.spawn(
                        request.code_bundle,
                        list(request.entry),
                        launch_env,
                        dict(request.inputs),
                        job_timeout,
                        request.rclone_conf,
                        MODAL_REMOTE_WORK_ROOT,
                        list(request.pull_globs),
                        MODAL_MAX_OUTPUT_FILE_BYTES,
                        MODAL_MAX_TOTAL_OUTPUT_BYTES,
                        MODAL_LOG_TAIL_CHARS,
                        mounted_volume_name,
                    )
                    with self._lock:
                        run_state.call_obj = call
                        if run_state.cancelled:
                            try:
                                call.cancel()
                            except Exception:
                                pass
                            run_state.result = ModalPollResult(
                                state=AttemptState.CANCELLED,
                                elapsed_sec=max(0.0, time.monotonic() - run_state.started_monotonic),
                                message="cancelled",
                            )
                            return

                    payload = call.get()
                elapsed = max(0.0, time.monotonic() - run_state.started_monotonic)
                if not isinstance(payload, dict):
                    payload = {}
                exec_status = str(payload.get("exec_status") or "FAILED")
                rc = int(payload.get("returncode", 0 if exec_status == "OK" else 1))
                log_tail = str(payload.get("log_tail") or "")
                outputs = payload.get("files") if isinstance(payload.get("files"), dict) else {}
                telemetry = sanitize_telemetry(payload.get("telemetry"))
                signal = payload.get("provider_signal")
                error_msg = str(payload.get("error") or "")

                with self._lock:
                    if run_state.cancelled:
                        run_state.result = ModalPollResult(
                            state=AttemptState.CANCELLED,
                            elapsed_sec=elapsed,
                            log_tail=log_tail,
                            message="cancelled",
                        )
                        return
                    state = AttemptState.SUCCEEDED if exec_status == "OK" and rc == 0 else AttemptState.FAILED
                    run_state.result = ModalPollResult(
                        state=state,
                        exit_code=rc,
                        provider_signal=str(signal) if signal else None,
                        elapsed_sec=float(payload.get("elapsed_sec") or elapsed),
                        message=error_msg,
                        log_tail=log_tail,
                        outputs=outputs,
                        telemetry=telemetry,
                    )
            except Exception as exc:
                elapsed = max(0.0, time.monotonic() - run_state.started_monotonic)
                signal = _classify_modal_exception_signal(exc)
                with self._lock:
                    if run_state.cancelled:
                        run_state.result = ModalPollResult(
                            state=AttemptState.CANCELLED,
                            elapsed_sec=elapsed,
                            message="cancelled",
                        )
                    else:
                        run_state.result = ModalPollResult(
                            state=AttemptState.FAILED,
                            exit_code=124 if "deadline" in signal else None,
                            provider_signal=signal,
                            elapsed_sec=elapsed,
                            message=f"{type(exc).__name__}: {exc}",
                            log_tail=f"{type(exc).__name__}: {exc}",
                        )

        thread = threading.Thread(target=_worker, daemon=True, name=f"gpupie-modal-{remote_id}")
        thread.start()
        return remote_id

    def poll(self, remote_id: str) -> ModalPollResult:
        with self._lock:
            run_state = self._runs.get(remote_id)
            if run_state is None:
                return ModalPollResult(
                    state=AttemptState.FAILED,
                    exit_code=None,
                    provider_signal="transient_handle_lost",
                    message=f"unknown modal remote_id: {remote_id}",
                )
            if run_state.result.state in (AttemptState.PENDING, AttemptState.RUNNING):
                return ModalPollResult(
                    state=run_state.result.state,
                    elapsed_sec=max(0.0, time.monotonic() - run_state.started_monotonic),
                    log_tail=run_state.result.log_tail,
                    extra={"app_id": run_state.app_id} if run_state.app_id else {},
                )
            if run_state.app_id and "app_id" not in run_state.result.extra:
                run_state.result.extra["app_id"] = run_state.app_id
            return run_state.result

    def cancel(self, remote_id: str) -> None:
        with self._lock:
            run_state = self._runs.get(remote_id)
            if run_state is None:
                return
            run_state.cancelled = True
            call_obj = run_state.call_obj
            run_state.result = ModalPollResult(
                state=AttemptState.CANCELLED,
                elapsed_sec=max(0.0, time.monotonic() - run_state.started_monotonic),
                log_tail=run_state.result.log_tail,
                message="cancelled",
            )
        if call_obj is not None and hasattr(call_obj, "cancel"):
            try:
                call_obj.cancel()
            except Exception:
                pass

    def list_active(self) -> list[str]:
        with self._lock:
            return [
                rid
                for rid, state in self._runs.items()
                if state.result.state in (AttemptState.PENDING, AttemptState.RUNNING)
            ]


@dataclass
class _TrackedRun:
    handle: Handle
    hourly_rate_usd: float
    setup_sec: int
    log_tail: str = ""
    outputs: dict[str, bytes] = field(default_factory=dict)
    reconciled: bool = False
    active: bool = True


class ModalProvider:
    name = "modal"

    def __init__(
        self,
        *,
        pool_name: str = MODAL_POOL_NAME,
        max_slots: int = MODAL_DEFAULT_MAX_SLOTS,
        rates_usd_per_hour: dict[str, float] | None = None,
        app_name: str = MODAL_APP_NAME,
        env_path: str | Path = DEFAULT_MODAL_ENV_PATH,
        toml_path: str | Path = DEFAULT_MODAL_TOML_PATH,
        rclone_config_path: str | Path | None = None,
        cache_volume_name: str | None = MODAL_DEFAULT_CACHE_VOLUME_NAME,
        cache_mount_path: str = MODAL_DEFAULT_CACHE_MOUNT_PATH,
        backend: ModalBackend | None = None,
        billing_fetcher: Callable[[str], Mapping[str, Any] | None] | None = None,
        app_stopper: Callable[[str], bool] | None = None,
        enable_billing_api: bool | None = None,
        billing_period: str = "this month",
    ) -> None:
        self.pool_name = pool_name
        self.max_slots = max_slots
        self.rates_usd_per_hour = dict(MODAL_DEFAULT_RATES_USD_PER_HOUR)
        if rates_usd_per_hour:
            for sku, rate in rates_usd_per_hour.items():
                self.rates_usd_per_hour[sku] = float(rate)
        self.app_name = app_name
        self.rclone_config_path = rclone_config_path
        self.cache_volume_name = cache_volume_name
        self.cache_mount_path = cache_mount_path
        self.billing_fetcher = billing_fetcher
        self.app_stopper = app_stopper
        self.billing_period = billing_period
        if enable_billing_api is None:
            self.enable_billing_api = billing_fetcher is not None or backend is None
        else:
            self.enable_billing_api = bool(enable_billing_api)
        self.backend: ModalBackend = (
            backend
            if backend is not None
            else SdkModalBackend(
                env_path=Path(env_path),
                toml_path=Path(toml_path),
                cache_volume_name=cache_volume_name,
                cache_mount_path=cache_mount_path,
            )
        )
        self._lock = threading.Lock()
        self._runs: dict[str, _TrackedRun] = {}
        self._pending_usage: list[UsageEvent] = []

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku=item["sku"],
                    pool=self.pool_name,
                    gpu=item["gpu"],
                    vram_gb=int(item["vram_gb"]),
                    gpus=int(item["gpus"]),
                    cpu_cores=float(item["cpu_cores"]),
                    mem_gb=float(item["mem_gb"]),
                    max_runtime_minutes=MODAL_MAX_RUNTIME_MINUTES,
                    units_per_hour=self.rates_usd_per_hour[item["sku"]],
                    setup_sec=MODAL_DEFAULT_SETUP_SEC,
                    speed_factor=float(item["speed_factor"]),
                    extra={"base_gpu_rate_usd_per_hour": MODAL_BASE_GPU_RATES_USD_PER_HOUR[item["sku"]]},
                )
                for item in MODAL_SKU_DEFINITIONS
            ],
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
        sku_spec = self._select_sku_for_launch(spec)
        attempt = int(spec.extra.get("_attempt", 1))
        timeout_sec = compute_modal_timeout_sec(spec.max_minutes)
        cpu_cores = max(MODAL_DEFAULT_CPU_CORES, float(spec.resources.cpu))
        mem_gb = max(MODAL_DEFAULT_MEMORY_MB / 1024.0, float(spec.resources.mem_gb))
        memory_mb = int(round(mem_gb * 1024))
        hourly_rate = compute_pessimistic_rate_usd_per_hour(
            sku_spec.sku,
            cpu_cores=cpu_cores,
            mem_gb=mem_gb,
            rate_overrides=self.rates_usd_per_hour,
        )

        code_root = self._resolve_code_root(spec)
        raw_extra_packages = spec.code.extra.get("extra_packages")
        extra_packages = raw_extra_packages if isinstance(raw_extra_packages, Mapping) else None
        raw_include_paths = spec.code.extra.get("include_paths")
        include_paths = list(raw_include_paths) if isinstance(raw_include_paths, (list, tuple)) else None
        raw_exclude_dirs = spec.code.extra.get("exclude_dirs")
        extra_exclude_dirs = list(raw_exclude_dirs) if isinstance(raw_exclude_dirs, (list, tuple)) else None
        code_bundle = pack_code_bundle(
            code_root,
            extra_packages=extra_packages,
            include_paths=include_paths,
            extra_exclude_dirs=extra_exclude_dirs,
        )
        inputs = _collect_inline_inputs(spec)
        packages = tuple(spec.env.packages) if spec.env.packages else MODAL_DEFAULT_PIP_PACKAGES
        deadline_ts = int(time.time() + spec.max_minutes * 60)

        raw_cache_vol = spec.extra.get("cache_volume_name")
        cache_volume_name = (
            raw_cache_vol.strip()
            if isinstance(raw_cache_vol, str) and raw_cache_vol.strip()
            else self.cache_volume_name
        )

        env_vars: dict[str, str] = {}
        if cache_volume_name:
            env_vars.update(_cache_env_vars(self.cache_mount_path))
        extra_env = spec.extra.get("env")
        if isinstance(extra_env, Mapping):
            for key, value in extra_env.items():
                k = str(key)
                if k.startswith("MAGPIE_"):
                    continue
                env_vars[k] = str(value)
        env_vars.update(
            {
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
        )

        rclone_override = (
            spec.extra.get("rclone_config_path")
            or spec.extra.get("rclone_config")
            or spec.extra.get("rclone_conf_path")
        )
        rclone_path = rclone_override if rclone_override is not None else self.rclone_config_path
        pull_globs = tuple(str(g) for g in (spec.extra.get("pull_globs") or []) if str(g).strip())

        request = ModalLaunchRequest(
            job_id=spec.job_id,
            attempt=attempt,
            sku=sku_spec.sku,
            gpu=MODAL_SKU_GPU_MAP[sku_spec.sku],
            cpu_cores=cpu_cores,
            memory_mb=memory_mb,
            timeout_sec=timeout_sec,
            startup_timeout_sec=MODAL_STARTUP_TIMEOUT_SEC,
            code_bundle=code_bundle,
            entry=list(spec.entry),
            env=env_vars,
            inputs=inputs,
            packages=packages,
            rclone_conf=_read_rclone_conf(rclone_path),
            app_name=self.app_name,
            keep_warm=0,
            min_containers=0,
            pull_globs=pull_globs,
            cache_volume_name=cache_volume_name,
            cache_mount_path=self.cache_mount_path,
        )

        remote_id = self.backend.submit(request)
        handle = Handle(
            provider=self.name,
            sku=sku_spec.sku,
            pool=sku_spec.pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=remote_id,
            started_at=utc_now(),
            extra={
                "timeout_sec": timeout_sec,
                "startup_timeout_sec": MODAL_STARTUP_TIMEOUT_SEC,
                "hourly_rate_usd": hourly_rate,
                "gpu": request.gpu,
                "cpu_cores": cpu_cores,
                "memory_mb": memory_mb,
            },
        )
        with self._lock:
            self._runs[remote_id] = _TrackedRun(
                handle=handle,
                hourly_rate_usd=hourly_rate,
                setup_sec=sku_spec.setup_sec,
            )
        return handle

    def poll(self, h: Handle) -> AttemptStatus:
        res = self.backend.poll(h.remote_id)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                if res.log_tail:
                    tracked.log_tail = res.log_tail
                if res.outputs:
                    tracked.outputs = dict(res.outputs)
                if res.state in (AttemptState.SUCCEEDED, AttemptState.FAILED, AttemptState.CANCELLED):
                    tracked.active = False
                    if not tracked.reconciled:
                        cost_usd = compute_pessimistic_cost_usd(
                            res.elapsed_sec,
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
                                    "elapsed_sec": res.elapsed_sec,
                                    "overhead_sec": tracked.setup_sec,
                                    "hourly_rate_usd": tracked.hourly_rate_usd,
                                },
                            )
                        )
                        tracked.reconciled = True

        return AttemptStatus(
            state=res.state,
            exit_code=res.exit_code,
            provider_signal=res.provider_signal,
            elapsed_sec=res.elapsed_sec,
            message=res.message,
            telemetry=sanitize_telemetry(res.telemetry),
            extra=dict(res.extra),
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            text = tracked.log_tail if tracked is not None else ""
        if not text:
            res = self.backend.poll(h.remote_id)
            text = res.log_tail
            if tracked is not None and text:
                with self._lock:
                    tracked.log_tail = text
        if not text:
            return ""
        lines = text.splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            outputs = dict(tracked.outputs) if tracked is not None else {}
        if not outputs:
            res = self.backend.poll(h.remote_id)
            if res.outputs:
                outputs = dict(res.outputs)
                if tracked is not None:
                    with self._lock:
                        tracked.outputs = dict(res.outputs)

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        written: list[str] = []
        for rel_path in sorted(outputs):
            content = outputs[rel_path]
            if not isinstance(content, (bytes, bytearray)):
                continue
            target = (dest_dir / rel_path).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(content))
            written.append(rel_path)
        return written

    def cancel(self, h: Handle) -> None:
        self.backend.cancel(h.remote_id)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.active = False

    def stop_reaped_slot(self, slot: Mapping[str, Any]) -> bool:
        reason = str(slot.get("reason") or "")
        if reason not in ("dead_pid", "heartbeat_timeout"):
            return False
        app_id = str(slot.get("app_id") or slot.get("handle_id") or "").strip()
        if not app_id or not app_id.startswith("ap-"):
            return False
        stopper = self.app_stopper or stop_modal_app
        try:
            return bool(stopper(app_id))
        except Exception as exc:
            print(
                f"[gpupie:modal] failed to stop reaped app {app_id}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return False

    def reap_orphans(self) -> list[str]:
        active_remote = self.backend.list_active()
        with self._lock:
            known_active = {rid for rid, run in self._runs.items() if run.active}
        reaped: list[str] = []
        for remote_id in active_remote:
            if remote_id in known_active:
                continue
            self.backend.cancel(remote_id)
            reaped.append(remote_id)
        return reaped

    def reconcile_usage(self) -> list[UsageEvent]:
        with self._lock:
            events = list(self._pending_usage)
            self._pending_usage.clear()
        if self.enable_billing_api:
            fetcher = self.billing_fetcher or fetch_modal_billing_summary
            try:
                payload = fetcher(self.billing_period)
            except Exception:
                payload = None
            billing_event = parse_modal_billing_summary(
                payload,
                pool_name=self.pool_name,
                provider_name=self.name,
                period=self.billing_period,
            )
            if billing_event is not None:
                events.append(billing_event)
        return events

    def _evaluate_sku(
        self,
        sku: SkuSpec,
        spec: JobSpec,
        state: QuotaState,
        now: datetime,
    ) -> Quote | Reject:
        if not gpu_matches(spec.resources.gpu, sku.gpu):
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
        cpu_cores = max(MODAL_DEFAULT_CPU_CORES, float(spec.resources.cpu))
        mem_gb = max(MODAL_DEFAULT_MEMORY_MB / 1024.0, float(spec.resources.mem_gb))
        hourly_rate = compute_pessimistic_rate_usd_per_hour(
            sku.sku,
            cpu_cores=cpu_cores,
            mem_gb=mem_gb,
            rate_overrides=self.rates_usd_per_hour,
        )
        est_cost_units = compute_pessimistic_cost_usd(est_run_sec, hourly_rate, overhead_sec=est_start_sec)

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
                est_cash_usd = est_cost_units * pool.cash_equiv_rate
                if est_cash_usd > spec.max_cash_usd:
                    return Reject(
                        provider=self.name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.CASH_CAP,
                        detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                    )

            shadow_rate, rate_reason = compute_shadow_rate(pool, now)
            shadow_cost_usd = est_cost_units * shadow_rate
            reasons.append(rate_reason)
        else:
            shadow_cost_usd = 0.0
            reasons.append("untracked pool (shadow_cost=0)")

        alpha = _URGENCY_ALPHA[spec.urgency]
        score = shadow_cost_usd + alpha * (est_start_sec + est_run_sec)
        reasons.append(f"pessimistic_rate=${hourly_rate:.4f}/h")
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
            extra={"hourly_rate_usd": hourly_rate},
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
            if not gpu_matches(spec.resources.gpu, sku.gpu):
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
            raise ModalProviderError(
                f"No Modal SKU satisfies resources={spec.resources.model_dump()}",
                provider_signal="capacity_no_matching_sku",
            )
        matching.sort(key=lambda s: (s.units_per_hour, s.vram_gb, s.sku))
        return matching[0]

    @staticmethod
    def _resolve_code_root(spec: JobSpec) -> Path:
        root_override = getattr(spec.code, "root", None) or spec.code.extra.get("root")
        raw = root_override or spec.code.uri or "."
        return Path(str(raw)).expanduser()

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
