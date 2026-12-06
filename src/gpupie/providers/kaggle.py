from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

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
from gpupie.providers.modal import pack_code_bundle
from gpupie.router import compute_shadow_rate, gpu_matches

KAGGLE_POOL_NAME = "kaggle-weekly"
KAGGLE_SKU = "kaggle-t4x2"
KAGGLE_MAX_RUNTIME_MINUTES = 720
KAGGLE_DEFAULT_MAX_SLOTS = 2
KAGGLE_DEFAULT_SETUP_SEC = 90
KAGGLE_SPEED_FACTOR = 0.7
KAGGLE_UNITS_PER_HOUR = 1.0
KAGGLE_VRAM_GB = 16
KAGGLE_GPU_COUNT = 2
KAGGLE_TOTAL_VRAM_GB = 32
KAGGLE_CPU_CORES = 4.0
KAGGLE_MEM_GB = 29.0
KAGGLE_WORKING_ROOT = "/kaggle/working"
KAGGLE_CLI_TIMEOUT_SEC = 120.0
DEFAULT_KAGGLE_JSON_PATH = Path.home() / ".kaggle" / "kaggle.json"

_URGENCY_ALPHA: dict[str, float] = {
    "batch": 0.0001,
    "interactive": 0.001,
}

_AUTH_MARKERS: tuple[str, ...] = (
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "unauthenticated",
    "invalid credentials",
    "could not find kaggle.json",
    "missing credentials",
)

_QUOTA_MARKERS: tuple[str, ...] = (
    "weekly gpu",
    "gpu quota",
    "exceeded your gpu",
    "quota",
    "limit exceeded",
)

_CAPACITY_MARKERS: tuple[str, ...] = (
    "maximum number of",
    "no gpu available",
    "out of capacity",
    "capacity",
)

_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "too many requests",
    "429",
)

_TRANSIENT_MARKERS: tuple[str, ...] = (
    "500",
    "502",
    "503",
    "504",
    "connection reset",
    "timed out",
    "timeout",
    "temporary failure",
    "network",
)

_STATUS_QUOTED_RE = re.compile(r'has\s+status\s+["\']([^"\']+)["\']', re.IGNORECASE)
_STATUS_ENUM_RE = re.compile(r"KernelWorkerStatus\.([A-Za-z_]+)", re.IGNORECASE)
_STATUS_COLON_RE = re.compile(r"\bstatus\s*[:=]\s*([A-Za-z_]+)", re.IGNORECASE)


class KaggleProviderError(RuntimeError):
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


class KaggleAuthError(KaggleProviderError):
    def __init__(
        self,
        message: str,
        *,
        provider_signal: str = "auth_missing_credentials",
    ) -> None:
        super().__init__(message, failure_class=FailureClass.AUTH, provider_signal=provider_signal)


@dataclass(frozen=True)
class KaggleCredentials:
    username: str
    key: str | None = None
    api_token: str | None = None
    source: Literal["env_key", "env_token", "kaggle_json", "access_token"] = "env_key"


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
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        try:
            proc = subprocess.run(
                list(args),
                cwd=str(cwd) if cwd is not None else None,
                env=dict(env) if env is not None else None,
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
            raise KaggleProviderError(
                f"Kaggle CLI binary not found: {args[0] if args else 'kaggle'}",
                failure_class=FailureClass.INFRA_TRANSIENT,
                provider_signal="transient_kaggle_cli_missing",
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raw_out = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            raw_err = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise KaggleProviderError(
                f"Kaggle CLI command timed out after {timeout_sec}s: {' '.join(args)}",
                failure_class=FailureClass.DEADLINE,
                provider_signal="deadline_cli_timeout",
            ) from exc


def _read_kaggle_json(json_path: Path) -> dict[str, Any] | None:
    try:
        if not json_path.is_file():
            return None
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def resolve_kaggle_credentials(
    *,
    kaggle_json_path: str | Path = DEFAULT_KAGGLE_JSON_PATH,
    env: Mapping[str, str] | None = None,
    default_username: str | None = None,
) -> KaggleCredentials | None:
    environ = env if env is not None else os.environ
    env_username = str(environ.get("KAGGLE_USERNAME", "")).strip()
    env_key = str(environ.get("KAGGLE_KEY", "")).strip()
    if env_username and env_key:
        return KaggleCredentials(username=env_username, key=env_key, source="env_key")

    json_data = _read_kaggle_json(Path(kaggle_json_path).expanduser())
    json_username = str((json_data or {}).get("username", "")).strip()

    env_token = str(environ.get("KAGGLE_API_TOKEN", "")).strip()
    if env_token:
        resolved_user = env_username or json_username or (default_username or "").strip() or "gpupie"
        return KaggleCredentials(username=resolved_user, api_token=env_token, source="env_token")

    if json_data is not None:
        json_key = str(json_data.get("key", "")).strip()
        json_token = str(json_data.get("api_token") or json_data.get("token") or "").strip()
        if json_username and json_key:
            return KaggleCredentials(username=json_username, key=json_key, source="kaggle_json")
        if json_token:
            resolved_user = json_username or env_username or (default_username or "").strip() or "gpupie"
            return KaggleCredentials(username=resolved_user, api_token=json_token, source="kaggle_json")

    token_file = Path(kaggle_json_path).expanduser().parent / "access_token"
    try:
        if token_file.is_file():
            file_token = token_file.read_text(encoding="utf-8").strip()
            if file_token:
                resolved_user = json_username or env_username or (default_username or "").strip() or "gpupie"
                return KaggleCredentials(username=resolved_user, api_token=file_token, source="access_token")
    except OSError:
        pass

    return None


def build_kernel_slug(job_id: str, attempt: int, suffix: str | None = None) -> str:
    clean_job = re.sub(r"[^a-z0-9]+", "-", job_id.lower()).strip("-") or "job"
    tail = (suffix or uuid4().hex[:6]).lower()
    tail = re.sub(r"[^a-z0-9]+", "", tail)[:8] or "0"
    prefix = f"gpupie-{clean_job[:26].rstrip('-')}-a{attempt}-{tail}"
    slug = re.sub(r"-{2,}", "-", prefix).strip("-")
    return slug[:50].rstrip("-")


def _classify_cli_failure_signal(text: str) -> tuple[FailureClass, str]:
    lower = text.lower()
    if any(marker in lower for marker in _QUOTA_MARKERS):
        return FailureClass.QUOTA_EXHAUSTED, "quota_exhausted"
    if any(marker in lower for marker in _CAPACITY_MARKERS):
        return FailureClass.CAPACITY, "capacity_kaggle"
    if any(marker in lower for marker in _AUTH_MARKERS):
        return FailureClass.AUTH, "auth_kaggle_cli"
    if any(marker in lower for marker in _RATE_LIMIT_MARKERS):
        return FailureClass.INFRA_TRANSIENT, "transient_kaggle_rate_limit"
    if any(marker in lower for marker in _TRANSIENT_MARKERS):
        return FailureClass.INFRA_TRANSIENT, "transient_kaggle_cli"
    return FailureClass.INFRA_TRANSIENT, "transient_kaggle_error"


def parse_kaggle_status(output: str) -> str:
    text = (output or "").strip()
    if not text:
        return ""

    if text.startswith("{") and text.endswith("}"):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and payload.get("status"):
                return str(payload["status"]).strip()
        except json.JSONDecodeError:
            pass

    for pattern in (_STATUS_QUOTED_RE, _STATUS_ENUM_RE, _STATUS_COLON_RE):
        match = pattern.search(text)
        if match:
            return match.group(1).strip()

    lower = text.lower()
    for token in ("cancelacknowledged", "cancelrequested", "complete", "running", "queued", "error", "cancelled"):
        if re.search(rf"\b{token}\b", lower):
            return token
    return ""


def render_runner_script(
    *,
    code_bundle_b64: str,
    entry: Sequence[str],
    job_id: str,
    attempt: int,
    deadline_ts: int,
    timeout_sec: float | None = None,
    work_root: str = KAGGLE_WORKING_ROOT,
) -> str:
    config = {
        "entry": list(entry),
        "job_id": job_id,
        "attempt": str(attempt),
        "deadline": str(deadline_ts),
        "timeout_sec": timeout_sec,
        "work_root": work_root,
    }
    config_json = json.dumps(config, sort_keys=True)
    return (
        "from __future__ import annotations\n"
        "import base64\n"
        "import io\n"
        "import json\n"
        "import os\n"
        "import shutil\n"
        "import subprocess\n"
        "import sys\n"
        "import tarfile\n"
        "import time\n"
        "from pathlib import Path\n\n"
        f"CODE_BUNDLE_B64 = {code_bundle_b64!r}\n"
        f"CONFIG = json.loads({config_json!r})\n\n"
        "def main() -> int:\n"
        "    t0 = time.monotonic()\n"
        "    work_root = Path(os.environ.get('GPUP_KAGGLE_WORK_ROOT', CONFIG['work_root']))\n"
        "    code_dir = work_root / 'magpie_code'\n"
        "    in_dir = work_root / 'magpie_in'\n"
        "    out_dir = work_root / 'magpie_out'\n"
        "    ckpt_dir = work_root / 'magpie_ckpt'\n"
        "    log_path = work_root / 'magpie_log.txt'\n"
        "    rc_path = work_root / 'magpie_rc.json'\n\n"
        "    shutil.rmtree(code_dir, ignore_errors=True)\n"
        "    for d in (work_root, code_dir, in_dir, out_dir, ckpt_dir):\n"
        "        d.mkdir(parents=True, exist_ok=True)\n\n"
        "    bundle_bytes = base64.b64decode(CODE_BUNDLE_B64.encode('ascii'))\n"
        "    with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode='r:gz') as tf:\n"
        "        tf.extractall(code_dir, filter='data')\n\n"
        "    env = dict(os.environ)\n"
        "    env['MAGPIE_IN'] = str(in_dir)\n"
        "    env['MAGPIE_OUT'] = str(out_dir)\n"
        "    env['MAGPIE_CKPT'] = str(ckpt_dir)\n"
        "    env['MAGPIE_JOB_ID'] = CONFIG['job_id']\n"
        "    env['MAGPIE_ATTEMPT'] = CONFIG['attempt']\n"
        "    env['MAGPIE_DEADLINE'] = CONFIG['deadline']\n\n"
        "    returncode = 1\n"
        "    combined_log = ''\n"
        "    provider_signal = None\n"
        "    error_msg = ''\n"
        "    timeout_sec = CONFIG.get('timeout_sec')\n"
        "    try:\n"
        "        proc = subprocess.run(\n"
        "            list(CONFIG['entry']),\n"
        "            cwd=str(code_dir),\n"
        "            env=env,\n"
        "            stdout=subprocess.PIPE,\n"
        "            stderr=subprocess.STDOUT,\n"
        "            text=True,\n"
        "            timeout=timeout_sec,\n"
        "        )\n"
        "        returncode = int(proc.returncode)\n"
        "        combined_log = proc.stdout or ''\n"
        "    except subprocess.TimeoutExpired as exc:\n"
        "        returncode = 124\n"
        "        provider_signal = 'deadline_timeout'\n"
        "        raw_out = exc.stdout\n"
        "        if isinstance(raw_out, bytes):\n"
        "            combined_log = raw_out.decode('utf-8', 'replace')\n"
        "        else:\n"
        "            combined_log = raw_out or ''\n"
        "        error_msg = f'Kaggle job timed out after {timeout_sec}s'\n"
        "    except Exception as exc:\n"
        "        returncode = 1\n"
        "        error_msg = f'{type(exc).__name__}: {exc}'\n"
        "        combined_log = error_msg\n\n"
        "    elapsed_sec = round(max(0.0, time.monotonic() - t0), 3)\n"
        "    log_path.write_text(combined_log, encoding='utf-8')\n"
        "    rc_payload = {\n"
        "        'job_id': CONFIG['job_id'],\n"
        "        'attempt': int(CONFIG['attempt']),\n"
        "        'returncode': returncode,\n"
        "        'elapsed_sec': elapsed_sec,\n"
        "        'status': 'ok' if returncode == 0 else 'failed',\n"
        "    }\n"
        "    if provider_signal:\n"
        "        rc_payload['provider_signal'] = provider_signal\n"
        "    if error_msg:\n"
        "        rc_payload['error'] = error_msg\n"
        "    rc_path.write_text(json.dumps(rc_payload, indent=2, sort_keys=True), encoding='utf-8')\n"
        "    return returncode\n\n"
        "if __name__ == '__main__':\n"
        "    sys.exit(main())\n"
    )


@dataclass
class _TrackedKaggleRun:
    handle: Handle
    slug: str
    kernel_dir: Path
    started_monotonic: float
    setup_sec: int
    units_per_hour: float
    output_dir: Path | None = None
    outputs_downloaded: bool = False
    log_tail: str = ""
    rc_payload: dict[str, Any] | None = None
    cancelled: bool = False
    cancel_status: str = ""
    cancel_error: str = ""
    active: bool = True
    reconciled: bool = False


def _normalize_source_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        stripped = raw.strip()
        return [stripped] if stripped else []
    if isinstance(raw, Sequence):
        items: list[str] = []
        for entry in raw:
            if isinstance(entry, str):
                stripped = entry.strip()
                if stripped:
                    items.append(stripped)
        return items
    return []


class KaggleProvider:
    name = "kaggle"

    def __init__(
        self,
        *,
        pool_name: str = KAGGLE_POOL_NAME,
        max_slots: int = KAGGLE_DEFAULT_MAX_SLOTS,
        username: str | None = None,
        kaggle_json_path: str | Path = DEFAULT_KAGGLE_JSON_PATH,
        runner: CommandRunner | None = None,
        work_root: str | Path | None = None,
        kaggle_bin: str = "kaggle",
        cli_timeout_sec: float = KAGGLE_CLI_TIMEOUT_SEC,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.pool_name = pool_name
        self.max_slots = max_slots
        self.username = username
        self.kaggle_json_path = Path(kaggle_json_path)
        self.runner: CommandRunner = runner if runner is not None else SubprocessCommandRunner()
        self.work_root = Path(work_root).expanduser() if work_root is not None else None
        self.kaggle_bin = kaggle_bin
        self.cli_timeout_sec = cli_timeout_sec
        self._env_override = env
        self._lock = threading.Lock()
        self._runs: dict[str, _TrackedKaggleRun] = {}
        self._pending_usage: list[UsageEvent] = []

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku=KAGGLE_SKU,
                    pool=self.pool_name,
                    gpu="t4",
                    vram_gb=KAGGLE_VRAM_GB,
                    gpus=KAGGLE_GPU_COUNT,
                    cpu_cores=KAGGLE_CPU_CORES,
                    mem_gb=KAGGLE_MEM_GB,
                    max_runtime_minutes=KAGGLE_MAX_RUNTIME_MINUTES,
                    units_per_hour=KAGGLE_UNITS_PER_HOUR,
                    setup_sec=KAGGLE_DEFAULT_SETUP_SEC,
                    speed_factor=KAGGLE_SPEED_FACTOR,
                    extra={
                        "gpu_count": KAGGLE_GPU_COUNT,
                        "total_vram_gb": KAGGLE_TOTAL_VRAM_GB,
                        "unit": "hour",
                        "note": "T4x2 VRAM is 2x16GB unmerged; P100 retired",
                    },
                )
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

        sku = caps.skus[0]
        return self._evaluate_sku(sku, spec, state, ts)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        creds = self._resolve_credentials()
        sku = self.capabilities().skus[0]
        attempt = int(spec.extra.get("_attempt", 1))
        code_root = self._resolve_code_root(spec)
        code_bundle = pack_code_bundle(code_root)
        code_bundle_b64 = base64.b64encode(code_bundle).decode("ascii")

        kernel_slug_part = build_kernel_slug(spec.job_id, attempt)
        full_slug = f"{creds.username}/{kernel_slug_part}"
        kernel_dir = self._make_temp_dir(prefix=f"gpupie-kaggle-{kernel_slug_part}-")
        deadline_ts = int(time.time() + spec.max_minutes * 60)
        job_timeout_sec = float(min(KAGGLE_MAX_RUNTIME_MINUTES * 60, max(60, spec.max_minutes * 60)))

        metadata = {
            "id": full_slug,
            "title": kernel_slug_part,
            "code_file": "runner.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": _normalize_source_list(spec.extra.get("dataset_sources")),
            "competition_sources": _normalize_source_list(spec.extra.get("competition_sources")),
            "kernel_sources": _normalize_source_list(spec.extra.get("kernel_sources")),
            "model_sources": _normalize_source_list(spec.extra.get("model_sources")),
        }
        metadata_path = kernel_dir / "kernel-metadata.json"
        runner_path = kernel_dir / "runner.py"
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        runner_path.write_text(
            render_runner_script(
                code_bundle_b64=code_bundle_b64,
                entry=spec.entry,
                job_id=spec.job_id,
                attempt=attempt,
                deadline_ts=deadline_ts,
                timeout_sec=job_timeout_sec,
            ),
            encoding="utf-8",
        )

        cli_env = self._build_cli_env(creds)
        result = self.runner.run(
            [self.kaggle_bin, "kernels", "push", "-p", str(kernel_dir)],
            env=cli_env,
            timeout_sec=self.cli_timeout_sec,
        )
        if result.returncode != 0:
            combined = f"{result.stdout}\n{result.stderr}".strip()
            failure_class, signal = _classify_cli_failure_signal(combined)
            if failure_class == FailureClass.AUTH:
                raise KaggleAuthError(f"kaggle kernels push failed: {combined}", provider_signal=signal)
            raise KaggleProviderError(
                f"kaggle kernels push failed (rc={result.returncode}): {combined}",
                failure_class=failure_class,
                provider_signal=signal,
            )

        handle = Handle(
            provider=self.name,
            sku=sku.sku,
            pool=sku.pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=full_slug,
            started_at=utc_now(),
            workdir=str(kernel_dir),
            extra={
                "slug": full_slug,
                "kernel_dir": str(kernel_dir),
                "metadata_path": str(metadata_path),
                "runner_path": str(runner_path),
            },
        )
        with self._lock:
            self._runs[full_slug] = _TrackedKaggleRun(
                handle=handle,
                slug=full_slug,
                kernel_dir=kernel_dir,
                started_monotonic=time.monotonic(),
                setup_sec=sku.setup_sec,
                units_per_hour=sku.units_per_hour,
            )
        return handle

    def poll(self, h: Handle) -> AttemptStatus:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and tracked.cancelled:
                elapsed = max(0.0, time.monotonic() - tracked.started_monotonic)
                extra: dict[str, Any] = {}
                if tracked.cancel_status:
                    extra["cancel_status"] = tracked.cancel_status
                if tracked.cancel_error:
                    extra["cancel_error"] = tracked.cancel_error
                return AttemptStatus(
                    state=AttemptState.CANCELLED,
                    elapsed_sec=elapsed,
                    message=tracked.cancel_error or "cancelled",
                    extra=extra,
                )

        creds = self._resolve_credentials()
        cli_env = self._build_cli_env(creds)
        result = self.runner.run(
            [self.kaggle_bin, "kernels", "status", h.remote_id],
            env=cli_env,
            timeout_sec=self.cli_timeout_sec,
        )
        combined = f"{result.stdout}\n{result.stderr}".strip()
        elapsed = self._elapsed_for(h)

        if any(marker in combined.lower() for marker in _QUOTA_MARKERS):
            self._record_cli_error_log(h, combined)
            self._mark_terminal(h, elapsed)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="quota_exhausted",
                elapsed_sec=elapsed,
                message=combined,
            )

        if result.returncode != 0:
            failure_class, signal = _classify_cli_failure_signal(combined)
            self._record_cli_error_log(h, combined)
            self._mark_terminal(h, elapsed)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal=signal,
                elapsed_sec=elapsed,
                message=combined or f"kaggle kernels status failed (rc={result.returncode})",
                extra={"failure_class": failure_class.value},
            )

        raw_status = parse_kaggle_status(combined)
        norm = raw_status.lower()

        if norm in ("running", "queued", "pending", "submitted"):
            return AttemptStatus(
                state=AttemptState.RUNNING,
                elapsed_sec=elapsed,
                message=combined,
                extra={"kaggle_status": raw_status},
            )

        if norm in ("cancelacknowledged", "cancelled", "canceled", "cancelrequested"):
            self._mark_terminal(h, elapsed)
            return AttemptStatus(
                state=AttemptState.CANCELLED,
                elapsed_sec=elapsed,
                message=combined,
                extra={"kaggle_status": raw_status},
            )

        if norm in ("complete", "completed", "succeeded"):
            downloaded = self._ensure_outputs_downloaded(h, creds=creds, best_effort=True)
            rc_payload = self._get_rc_payload(h)
            if rc_payload is not None:
                rc = int(rc_payload.get("returncode", 0))
                rc_elapsed = float(rc_payload.get("elapsed_sec") or elapsed)
                signal = rc_payload.get("provider_signal")
                err_msg = str(rc_payload.get("error") or "")
                self._mark_terminal(h, rc_elapsed)
                if rc == 0:
                    return AttemptStatus(
                        state=AttemptState.SUCCEEDED,
                        exit_code=0,
                        elapsed_sec=rc_elapsed,
                        message=combined,
                        extra={"kaggle_status": raw_status, "outputs_downloaded": downloaded},
                    )
                return AttemptStatus(
                    state=AttemptState.FAILED,
                    exit_code=rc,
                    provider_signal=str(signal) if signal else None,
                    elapsed_sec=rc_elapsed,
                    message=err_msg or f"kernel exited with code {rc}",
                    extra={"kaggle_status": raw_status, "outputs_downloaded": downloaded},
                )

            self._mark_terminal(h, elapsed)
            return AttemptStatus(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=elapsed,
                message=combined,
                extra={"kaggle_status": raw_status, "outputs_downloaded": downloaded},
            )

        if norm in ("error", "failed"):
            self._ensure_outputs_downloaded(h, creds=creds, best_effort=True)
            rc_payload = self._get_rc_payload(h)
            rc = int(rc_payload.get("returncode", 1)) if rc_payload is not None else 1
            rc_elapsed = float(rc_payload.get("elapsed_sec") or elapsed) if rc_payload is not None else elapsed
            signal = str(rc_payload["provider_signal"]) if rc_payload and rc_payload.get("provider_signal") else None
            self._mark_terminal(h, rc_elapsed)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=rc,
                provider_signal=signal,
                elapsed_sec=rc_elapsed,
                message=combined,
                extra={"kaggle_status": raw_status},
            )

        return AttemptStatus(
            state=AttemptState.RUNNING,
            elapsed_sec=elapsed,
            message=combined or "unknown status",
            extra={"kaggle_status": raw_status},
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            text = tracked.log_tail if tracked is not None else ""
        if not text:
            self._ensure_outputs_downloaded(h, best_effort=True)
            with self._lock:
                tracked = self._runs.get(h.remote_id)
                text = tracked.log_tail if tracked is not None else ""
        if not text:
            return ""
        lines = text.splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        self._ensure_outputs_downloaded(h, best_effort=False)
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            output_dir = tracked.output_dir if tracked is not None else None

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        if output_dir is None or not output_dir.exists():
            return []

        source_root = output_dir / "magpie_out"
        if not source_root.is_dir():
            return []

        source_resolved = source_root.resolve()
        written: list[str] = []
        for item in sorted(source_root.rglob("*")):
            if item.is_symlink() or not item.is_file():
                continue
            resolved_item = item.resolve()
            try:
                rel = resolved_item.relative_to(source_resolved)
            except ValueError:
                continue
            target = (dest_dir / rel).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(resolved_item, target)
            written.append(rel.as_posix())
        return written

    def cancel(self, h: Handle) -> None:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.cancelled = True
                tracked.active = False

        cancel_status = ""
        cancel_error = ""
        try:
            creds = self._resolve_credentials()
            cli_env = self._build_cli_env(creds)
            result = self.runner.run(
                [self.kaggle_bin, "kernels", "delete", "-y", h.remote_id],
                env=cli_env,
                timeout_sec=self.cli_timeout_sec,
            )
            combined = f"{result.stdout}\n{result.stderr}".strip()
            if result.returncode == 0:
                cancel_status = "deleted"
            else:
                lower = combined.lower()
                if "invalid choice" in lower or "unrecognized arguments" in lower or "not supported" in lower:
                    cancel_status = "unsupported"
                else:
                    cancel_status = "error"
                cancel_error = combined or f"kaggle kernels delete failed (rc={result.returncode})"
        except KaggleAuthError as exc:
            cancel_status = "auth_missing"
            cancel_error = str(exc)
        except (KaggleProviderError, OSError) as exc:
            cancel_status = "error"
            cancel_error = str(exc)

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                tracked.cancel_status = cancel_status
                tracked.cancel_error = cancel_error

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        with self._lock:
            events = list(self._pending_usage)
            self._pending_usage.clear()
        return events

    def _resolve_credentials(self) -> KaggleCredentials:
        creds = resolve_kaggle_credentials(
            kaggle_json_path=self.kaggle_json_path,
            env=self._env_override,
            default_username=self.username,
        )
        if creds is None:
            raise KaggleAuthError(
                "Kaggle credentials not found in KAGGLE_USERNAME/KAGGLE_KEY, KAGGLE_API_TOKEN, or ~/.kaggle/kaggle.json",
                provider_signal="auth_missing_credentials",
            )
        if self.username:
            return KaggleCredentials(
                username=self.username,
                key=creds.key,
                api_token=creds.api_token,
                source=creds.source,
            )
        return creds

    def _build_cli_env(self, creds: KaggleCredentials) -> dict[str, str]:
        base = dict(os.environ if self._env_override is None else self._env_override)
        base["KAGGLE_USERNAME"] = creds.username
        if creds.key:
            base["KAGGLE_KEY"] = creds.key
        if creds.api_token:
            base["KAGGLE_API_TOKEN"] = creds.api_token
        return base

    def _make_temp_dir(self, *, prefix: str) -> Path:
        if self.work_root is not None:
            self.work_root.mkdir(parents=True, exist_ok=True)
            return Path(tempfile.mkdtemp(prefix=prefix, dir=str(self.work_root)))
        return Path(tempfile.mkdtemp(prefix=prefix))

    def _ensure_outputs_downloaded(
        self,
        h: Handle,
        *,
        creds: KaggleCredentials | None = None,
        best_effort: bool = True,
    ) -> bool:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and tracked.outputs_downloaded and tracked.output_dir is not None:
                return True

        resolved_creds = creds if creds is not None else self._resolve_credentials()
        cli_env = self._build_cli_env(resolved_creds)
        tmp_dir = self._make_temp_dir(prefix="gpupie-kaggle-out-")
        result = self.runner.run(
            [self.kaggle_bin, "kernels", "output", h.remote_id, "-p", str(tmp_dir)],
            env=cli_env,
            timeout_sec=self.cli_timeout_sec,
        )
        if result.returncode != 0:
            if best_effort:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return False
            combined = f"{result.stdout}\n{result.stderr}".strip()
            failure_class, signal = _classify_cli_failure_signal(combined)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            if failure_class == FailureClass.AUTH:
                raise KaggleAuthError(f"kaggle kernels output failed: {combined}", provider_signal=signal)
            raise KaggleProviderError(
                f"kaggle kernels output failed (rc={result.returncode}): {combined}",
                failure_class=failure_class,
                provider_signal=signal,
            )

        log_text = ""
        log_file = tmp_dir / "magpie_log.txt"
        if log_file.is_file():
            try:
                log_text = log_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                log_text = ""

        rc_payload: dict[str, Any] | None = None
        rc_file = tmp_dir / "magpie_rc.json"
        if rc_file.is_file():
            try:
                parsed = json.loads(rc_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    rc_payload = parsed
            except (OSError, json.JSONDecodeError):
                rc_payload = None

        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is None:
                tracked = _TrackedKaggleRun(
                    handle=h,
                    slug=h.remote_id,
                    kernel_dir=Path(h.workdir) if h.workdir else tmp_dir,
                    started_monotonic=time.monotonic(),
                    setup_sec=KAGGLE_DEFAULT_SETUP_SEC,
                    units_per_hour=KAGGLE_UNITS_PER_HOUR,
                )
                self._runs[h.remote_id] = tracked
            tracked.output_dir = tmp_dir
            tracked.outputs_downloaded = True
            if log_text:
                tracked.log_tail = log_text
            if rc_payload is not None:
                tracked.rc_payload = rc_payload
        return True

    def _record_cli_error_log(self, h: Handle, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None and not tracked.log_tail:
                tracked.log_tail = cleaned

    def _get_rc_payload(self, h: Handle) -> dict[str, Any] | None:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            return dict(tracked.rc_payload) if tracked is not None and tracked.rc_payload is not None else None

    def _elapsed_for(self, h: Handle) -> float:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is not None:
                return round(max(0.0, time.monotonic() - tracked.started_monotonic), 3)
        return round(max(0.0, (utc_now() - h.started_at).total_seconds()), 3)

    def _mark_terminal(self, h: Handle, elapsed_sec: float) -> None:
        with self._lock:
            tracked = self._runs.get(h.remote_id)
            if tracked is None:
                return
            tracked.active = False
            if tracked.reconciled:
                return
            billable_hours = round(
                (max(0.0, float(elapsed_sec)) + max(0, tracked.setup_sec)) / 3600.0 * tracked.units_per_hour,
                6,
            )
            self._pending_usage.append(
                UsageEvent(
                    pool=h.pool,
                    provider=self.name,
                    sku=h.sku,
                    job_id=h.job_id,
                    attempt=h.attempt,
                    units=billable_hours,
                    unit="hour",
                    source="reconciled",
                    recorded_at=utc_now(),
                    extra={
                        "remote_id": h.remote_id,
                        "elapsed_sec": elapsed_sec,
                        "overhead_sec": tracked.setup_sec,
                    },
                )
            )
            tracked.reconciled = True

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
        est_cost_units = ((est_run_sec + est_start_sec) / 3600.0) * sku.units_per_hour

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
                "gpu_count": KAGGLE_GPU_COUNT,
                "total_vram_gb": KAGGLE_TOTAL_VRAM_GB,
            },
        )

    @staticmethod
    def _resolve_code_root(spec: JobSpec) -> Path:
        root_override = getattr(spec.code, "root", None) or spec.code.extra.get("root")
        raw = root_override or spec.code.uri or "."
        return Path(str(raw)).expanduser()
