from __future__ import annotations

import base64
import gzip
import json
import lzma
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from gpupie.bundle import WorkspaceBundleError
from gpupie.providers._shared.quoting import evaluate_provider_quote
from gpupie.providers._shared.staging import StagingSpec
from gpupie.providers._shared.command import CommandResult, CommandRunner, SubprocessCommandRunner as _BaseSubprocessCommandRunner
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
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)
from gpupie.providers.modal import CodeBundleError, MODAL_MAX_BUNDLE_FILE_BYTES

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


class SubprocessCommandRunner(_BaseSubprocessCommandRunner):
    def __init__(self) -> None:
        super().__init__(merge_os_env=False)

    def run(
        self, args: Sequence[str], *, env: Mapping[str, str] | None = None,
        input_text: str | None = None, cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        def missing(exc: FileNotFoundError) -> CommandResult:
            raise KaggleProviderError(
                f"Kaggle CLI binary not found: {args[0] if args else 'kaggle'}",
                failure_class=FailureClass.INFRA_TRANSIENT,
                provider_signal="transient_kaggle_cli_missing",
            ) from exc

        def timed_out(exc: subprocess.TimeoutExpired) -> CommandResult:
            raise KaggleProviderError(
                f"Kaggle CLI command timed out after {timeout_sec}s: {' '.join(args)}",
                failure_class=FailureClass.DEADLINE,
                provider_signal="deadline_cli_timeout",
            ) from exc

        runner = _BaseSubprocessCommandRunner(
            merge_os_env=False, on_not_found=missing, on_timeout=timed_out,
        )
        return runner.run(args, env=env, input_text=input_text, cwd=cwd, timeout_sec=timeout_sec)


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
    credentials_file_only: bool = False,
) -> KaggleCredentials | None:
    environ = env if env is not None else os.environ
    if credentials_file_only:
        environ = {}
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

    if credentials_file_only:
        return None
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
    rclone_conf_b64: str = "",
    extra_env: Mapping[str, str] | None = None,
    pull_globs: Sequence[str] | None = None,
) -> str:
    config = {
        "entry": list(entry),
        "job_id": job_id,
        "attempt": str(attempt),
        "deadline": str(deadline_ts),
        "timeout_sec": timeout_sec,
        "work_root": work_root,
        "env": dict(extra_env or {}),
        "pull_globs": list(pull_globs or ()),
    }
    config_json = json.dumps(config, sort_keys=True)
    return (
        "from __future__ import annotations\n"
        "import base64\n"
        "import fnmatch\n"
        "import io\n"
        "import json\n"
        "import os\n"
        "import shutil\n"
        "import subprocess\n"
        "import sys\n"
        "import tarfile\n"
        "import tempfile\n"
        "import time\n"
        "from pathlib import Path\n\n"
        f"CODE_BUNDLE_B64 = {code_bundle_b64!r}\n"
        f"RCLONE_CONF_B64 = {rclone_conf_b64!r}\n"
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
        "    if CODE_BUNDLE_B64:\n"
        "        bundle_bytes = base64.b64decode(CODE_BUNDLE_B64.encode('ascii'))\n"
        "        tar_mode = 'r:xz' if bundle_bytes[:6] == b'\\xfd7zXZ\\x00' else 'r:gz'\n"
        "        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode=tar_mode) as tf:\n"
        "            tf.extractall(code_dir, filter='data')\n\n"
        "    env = dict(os.environ)\n"
        "    env.update(CONFIG.get('env') or {})\n"
        "    python_paths = [str(code_dir)]\n"
        "    if (code_dir / 'scripts').is_dir():\n"
        "        python_paths.append(str(code_dir / 'scripts'))\n"
        "    if env.get('PYTHONPATH'):\n"
        "        python_paths.append(env['PYTHONPATH'])\n"
        "    env['PYTHONPATH'] = os.pathsep.join(python_paths)\n"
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
        "    rclone_path = None\n"
        "    try:\n"
        "        if RCLONE_CONF_B64:\n"
        "            rclone_path = Path(tempfile.gettempdir()) / f'.gpupie_kaggle_rclone_{os.getpid()}.conf'\n"
        "            rclone_path.write_bytes(base64.b64decode(RCLONE_CONF_B64))\n"
        "            rclone_path.chmod(0o600)\n"
        "            env['RCLONE_CONFIG'] = str(rclone_path)\n"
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
        "        combined_log = error_msg\n"
        "    finally:\n"
        "        if rclone_path is not None:\n"
        "            rclone_path.unlink(missing_ok=True)\n\n"
        "    if CONFIG.get('pull_globs') and code_dir.is_dir():\n"
        "        out_resolved = out_dir.resolve()\n"
        "        for dirpath, dirnames, filenames in os.walk(code_dir):\n"
        "            dirnames[:] = [name for name in dirnames if not (Path(dirpath) / name).is_symlink()]\n"
        "            for name in filenames:\n"
        "                p = Path(dirpath) / name\n"
        "                if p.is_symlink() or not p.is_file():\n"
        "                    continue\n"
        "                rel = p.relative_to(code_dir).as_posix()\n"
        "                if not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(p.name, pat) for pat in CONFIG['pull_globs']):\n"
        "                    continue\n"
        "                dst = out_dir / rel\n"
        "                if not dst.resolve().is_relative_to(out_resolved) or dst.exists() or dst.is_symlink():\n"
        "                    continue\n"
        "                dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "                shutil.copy2(p, dst)\n\n"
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
    last_poll_monotonic: float | None = None
    last_poll_status: AttemptStatus | None = None
    consecutive_429: int = 0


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
    provider_type = "kaggle"

    def __init__(
        self,
        *,
        pool_name: str = KAGGLE_POOL_NAME,
        max_slots: int = KAGGLE_DEFAULT_MAX_SLOTS,
        username: str | None = None,
        kaggle_json_path: str | Path = DEFAULT_KAGGLE_JSON_PATH,
        credentials_file_only: bool = False,
        runner: CommandRunner | None = None,
        work_root: str | Path | None = None,
        rclone_config_path: str | Path | None = None,
        kaggle_bin: str = "kaggle",
        cli_timeout_sec: float = KAGGLE_CLI_TIMEOUT_SEC,
        poll_min_interval_sec: float | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.pool_name = pool_name
        self.max_slots = max_slots
        self.username = username
        self.kaggle_json_path = Path(kaggle_json_path).expanduser()
        self.credentials_file_only = credentials_file_only
        self.runner: CommandRunner = runner if runner is not None else SubprocessCommandRunner()
        self.work_root = Path(work_root).expanduser() if work_root is not None else None
        self.rclone_config_path = rclone_config_path
        self.kaggle_bin = kaggle_bin
        self.cli_timeout_sec = cli_timeout_sec
        self.poll_min_interval_sec = (
            max(0.0, float(poll_min_interval_sec))
            if poll_min_interval_sec is not None
            else (30.0 if runner is None else 0.0)
        )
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
        return evaluate_provider_quote(self, spec, state, now=now)

    def quote_extra(self, sku: SkuSpec, spec: JobSpec) -> dict[str, Any]:
        return {"gpu_count": KAGGLE_GPU_COUNT, "total_vram_gb": KAGGLE_TOTAL_VRAM_GB}

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        creds = self._resolve_credentials()
        sku = self.capabilities().skus[0]
        attempt = int(spec.extra.get("_attempt", 1))
        code_root = self._resolve_code_root(spec)
        staged_spec = spec
        if str(code_root) != (spec.code.uri or ""):
            staged_spec = spec.model_copy(update={"code": spec.code.model_copy(update={"uri": str(code_root)})})
        deadline_ts = int(time.time() + spec.max_minutes * 60)
        try:
            staging = StagingSpec.from_job_spec(
                staged_spec,
                in_dir=f"{KAGGLE_WORKING_ROOT}/magpie_in",
                out_dir=f"{KAGGLE_WORKING_ROOT}/magpie_out",
                ckpt_dir=f"{KAGGLE_WORKING_ROOT}/magpie_ckpt",
                code_dir=f"{KAGGLE_WORKING_ROOT}/magpie_code",
                attempt=attempt,
                deadline=deadline_ts,
                provider_rclone_config_path=self.rclone_config_path,
                rclone_remote_path=None,
                allow_env_default=False,
                max_file_bytes=MODAL_MAX_BUNDLE_FILE_BYTES,
                strict_max_size=True,
                strip_magpie=True,
            )
        except WorkspaceBundleError as exc:
            raise CodeBundleError(str(exc)) from exc
        code_bundle_b64 = (
            base64.b64encode(lzma.compress(gzip.decompress(staging.code_bundle), preset=6)).decode("ascii")
            if staging.code_bundle is not None else ""
        )

        kernel_slug_part = build_kernel_slug(spec.job_id, attempt)
        full_slug = f"{creds.username}/{kernel_slug_part}"
        kernel_dir = self._make_temp_dir(prefix=f"gpupie-kaggle-{kernel_slug_part}-")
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
                rclone_conf_b64=staging.rclone_conf_b64,
                extra_env={k: v for k, v in staging.env_vars.items() if not k.startswith("MAGPIE_")},
                pull_globs=[str(g) for g in (spec.extra.get("pull_globs") or []) if str(g).strip()],
            ),
            encoding="utf-8",
        )

        cli_env = self._build_cli_env(creds)
        result = self.runner.run(
            [self.kaggle_bin, "kernels", "push", "-p", str(kernel_dir)],
            env=cli_env,
            timeout_sec=self.cli_timeout_sec,
        )
        combined_push = f"{result.stdout}\n{result.stderr}".strip()
        if result.returncode != 0 or "kernel push error" in combined_push.lower():
            combined = combined_push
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
            if (
                tracked is not None
                and self.poll_min_interval_sec > 0.0
                and tracked.last_poll_monotonic is not None
                and tracked.last_poll_status is not None
                and (time.monotonic() - tracked.last_poll_monotonic) < self.poll_min_interval_sec
            ):
                elapsed = max(0.0, time.monotonic() - tracked.started_monotonic)
                return AttemptStatus(
                    state=tracked.last_poll_status.state,
                    elapsed_sec=elapsed,
                    message=tracked.last_poll_status.message,
                    extra=dict(tracked.last_poll_status.extra),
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
            lower_combined = combined.lower()
            if elapsed < 20.0 and ("404" in lower_combined or "not found" in lower_combined):
                return AttemptStatus(
                    state=AttemptState.PENDING,
                    elapsed_sec=elapsed,
                    message=combined,
                )
            failure_class, signal = _classify_cli_failure_signal(combined)
            if signal == "transient_kaggle_rate_limit" and self.poll_min_interval_sec > 0.0:
                with self._lock:
                    tracked = self._runs.get(h.remote_id)
                    if tracked is not None:
                        tracked.consecutive_429 += 1
                        if tracked.consecutive_429 <= 15:
                            cached = tracked.last_poll_status
                            fallback_state = cached.state if cached is not None else AttemptState.PENDING
                            backoff_sec = min(240.0, self.poll_min_interval_sec * (2 ** min(tracked.consecutive_429 - 1, 3)))
                            backoff_status = AttemptStatus(
                                state=fallback_state,
                                elapsed_sec=elapsed,
                                message=combined,
                                extra={"kaggle_429_retry": tracked.consecutive_429, "kaggle_429_backoff_sec": backoff_sec},
                            )
                            tracked.last_poll_monotonic = time.monotonic() + max(0.0, backoff_sec - self.poll_min_interval_sec)
                            tracked.last_poll_status = backoff_status
                            return backoff_status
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
            status_obj = AttemptStatus(
                state=AttemptState.RUNNING,
                elapsed_sec=elapsed,
                message=combined,
                extra={"kaggle_status": raw_status},
            )
            with self._lock:
                tracked = self._runs.get(h.remote_id)
                if tracked is not None:
                    tracked.consecutive_429 = 0
                    tracked.last_poll_monotonic = time.monotonic()
                    tracked.last_poll_status = status_obj
            return status_obj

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
            credentials_file_only=self.credentials_file_only,
        )
        if creds is None:
            if self.credentials_file_only:
                raise KaggleAuthError(f"No valid Kaggle credentials in {self.kaggle_json_path}")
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
        if self.credentials_file_only:
            base.pop("KAGGLE_KEY", None)
            base.pop("KAGGLE_API_TOKEN", None)
            base["KAGGLE_CONFIG_DIR"] = str(self.kaggle_json_path.parent)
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

    @staticmethod
    def _resolve_code_root(spec: JobSpec) -> Path:
        root_override = getattr(spec.code, "root", None) or spec.code.extra.get("root")
        raw = root_override or spec.code.uri or "."
        return Path(str(raw)).expanduser()
