from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gpupie.providers._shared.kernel_runtime import (
    KernelPaths, cancel_kernel_process, fetch_kernel_outputs, launch_kernel_process,
    poll_kernel_process, read_kernel_logs, safe_job_id, stage_kernel_workspace, stage_rclone_conf,
)
from gpupie.providers._shared.quoting import evaluate_provider_quote, gpu_matches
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

logger = logging.getLogger(__name__)

MCP_URL = os.environ.get("COLAB_MCP_URL", "https://colaboratory.googleapis.com/mcp")
TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "")
DEFAULT_ADC_PATH = os.environ.get(
    "GOOGLE_APPLICATION_CREDENTIALS",
    os.path.expanduser("~/.config/gcloud/application_default_credentials.json"),
)
DEFAULT_TOKEN_CACHE_PATH = os.path.expanduser("~/.cache/gpupie/colab_access_token.json")
TOKEN_CACHE_ENV_VAR = "GPUPIE_COLAB_TOKEN_CACHE"
TOKEN_EXPIRY_MARGIN_SEC = 120
DEFAULT_RPC_TIMEOUT_SEC = int(os.environ.get("COLAB_MCP_TIMEOUT", "150"))
DEFAULT_POOL_NAME = "colab-cu"
DEFAULT_GRANTED_CU = 500.0
MAX_RUNTIME_MINUTES = 1440
UPLOAD_RAW_CHUNK_BYTES = 300_000
MAX_UPLOAD_FILE_BYTES = 512 * 1024
MAX_PULL_FILE_BYTES = 4 * 1024 * 1024
QUOTA_RETRY_DELAYS_SEC: tuple[float, ...] = (15.0, 30.0, 60.0)

FORBIDDEN_ACCELERATORS: frozenset[str] = frozenset({"T4"})

INACTIVE_RUNTIME_STATES: frozenset[str] = frozenset(
    {
        "DELETING",
        "DELETED",
        "STOPPED",
        "STOPPING",
        "TERMINATED",
        "TERMINATING",
        "FAILED",
        "ERROR",
        "EXPIRED",
        "UNAVAILABLE",
    }
)

EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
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
        ".pkl",
        ".bin",
        ".zip",
        ".gz",
        ".tar",
        ".npz",
        ".npy",
        ".sqlite",
        ".db",
        ".so",
        ".dylib",
    }
)


_AUTH_MARKERS: tuple[str, ...] = (
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "invalid_grant",
    "unauthenticated",
    "token_expired",
    "permission_denied",
)

_PRECONDITION_MARKERS: tuple[str, ...] = (
    "precondition check failed",
    "failed_precondition",
)

_RECYCLED_MARKERS: tuple[str, ...] = (
    "not found",
    "not_found",
    "deleted",
    "terminated",
    "runtime_recycled",
    "expired",
)

MCPTransport = Callable[
    [str, dict[str, Any], int | None],
    tuple[bool, str, dict[str, Any] | None],
]


class ColabProviderError(RuntimeError):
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


class ColabAuthError(ColabProviderError):
    def __init__(self, message: str, *, provider_signal: str = "auth") -> None:
        super().__init__(message, failure_class=FailureClass.AUTH, provider_signal=provider_signal)


class ColabCapacityError(ColabProviderError):
    def __init__(self, message: str, *, provider_signal: str = "capacity") -> None:
        super().__init__(message, failure_class=FailureClass.CAPACITY, provider_signal=provider_signal)


class ColabSlotOccupiedError(ColabProviderError):
    def __init__(self, message: str, *, occupied_runtimes: list[str] | None = None) -> None:
        super().__init__(
            message,
            failure_class=FailureClass.INFRA_TRANSIENT,
            provider_signal="transient_slot_occupied",
        )
        self.occupied_runtimes = occupied_runtimes or []


class ColabTransientError(ColabProviderError):
    def __init__(self, message: str, *, provider_signal: str = "transient") -> None:
        super().__init__(message, failure_class=FailureClass.INFRA_TRANSIENT, provider_signal=provider_signal)


def _is_auth_error_text(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _AUTH_MARKERS)


def _is_precondition_error_text(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _PRECONDITION_MARKERS)


def _is_quota_error(text: str, *, status_code: int | None = None) -> bool:
    if status_code == 429:
        return True
    lower = text.lower()
    return "quota exceeded" in lower or "resource_exhausted" in lower


def _is_recycled_error_text(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _RECYCLED_MARKERS)


def _is_not_found_error_text(text: str) -> bool:
    lower = text.lower()
    return "requested entity was not found" in lower or "not_found" in lower or "not found" in lower


def _parse_mcp_response(raw: bytes, content_type: str) -> list[dict[str, Any]]:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    if "text/event-stream" in content_type.lower():
        messages: list[dict[str, Any]] = []
        data_lines: list[str] = []
        for line in text.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif line == "" and data_lines:
                payload = "\n".join(data_lines).strip()
                data_lines = []
                if payload and payload != "[DONE]":
                    messages.append(json.loads(payload))
        if data_lines:
            payload = "\n".join(data_lines).strip()
            if payload and payload != "[DONE]":
                messages.append(json.loads(payload))
        return messages
    return [json.loads(text)]


def _extract_tool_result(resp: dict[str, Any]) -> tuple[bool, str, dict[str, Any] | None]:
    if "error" in resp and isinstance(resp["error"], dict):
        return True, str(resp["error"].get("message") or resp["error"]), None
    result = resp.get("result")
    if not isinstance(result, dict):
        return True, f"Unexpected MCP response: {resp}", None
    is_err = bool(result.get("isError"))
    parts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    text = "\n".join(parts).strip()
    structured = result.get("structuredContent")
    parsed: dict[str, Any] | None = structured if isinstance(structured, dict) else None
    if parsed is None and text:
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    return is_err, text, parsed


def _extract_remaining_cu(subscription: dict[str, Any] | None) -> float | None:
    if not isinstance(subscription, dict):
        return None
    cu_keys = (
        "computeUnitsBalance",
        "compute_units_balance",
        "remainingComputeUnits",
        "remaining_compute_units",
        "computeUnitsRemaining",
        "compute_units_remaining",
        "cuBalance",
        "cu_balance",
        "balance",
    )
    containers: list[dict[str, Any]] = [subscription]
    for nested_key in ("subscription", "userSubscription", "quota", "computeUnits"):
        nested = subscription.get(nested_key)
        if isinstance(nested, dict):
            containers.append(nested)
    for container in containers:
        for key in cu_keys:
            val = container.get(key)
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)):
                return round(float(val), 2)
            if isinstance(val, str):
                try:
                    return round(float(val.strip()), 2)
                except ValueError:
                    continue
    return None


def _is_runtime_active(rt: dict[str, Any]) -> bool:
    name = str(rt.get("name") or "").strip()
    if not name:
        return False
    state = str(rt.get("state") or rt.get("status") or "").strip().upper()
    return not (state and state in INACTIVE_RUNTIME_STATES)


def _find_incompatible_warm_runtimes(runtimes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    incompatible: list[dict[str, Any]] = []
    for rt in runtimes:
        if not isinstance(rt, dict) or not _is_runtime_active(rt):
            continue
        spec_obj = rt.get("runtimeSpec") or rt.get("runtime_spec") or {}
        if not isinstance(spec_obj, dict):
            spec_obj = {}
        variant = str(spec_obj.get("variant") or rt.get("variant") or "").strip().upper()
        accel = str(spec_obj.get("accelerator") or rt.get("accelerator") or "").strip().upper()
        shape = str(spec_obj.get("shape") or rt.get("shape") or "").strip().upper()
        if accel in FORBIDDEN_ACCELERATORS:
            incompatible.append(rt)
            continue
        if (
            variant == "VARIANT_CPU"
            and accel in {"", "NONE", "CPU", "ACCELERATOR_UNSPECIFIED"}
            and shape == "SHAPE_HIGHMEM"
        ):
            continue
        if variant == "VARIANT_CPU" or accel in {"", "NONE", "CPU", "ACCELERATOR_UNSPECIFIED"}:
            incompatible.append(rt)
    return incompatible


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _token_cache_key(client_id: str, refresh_token: str) -> str:
    digest = hashlib.sha256(refresh_token.encode("utf-8")).hexdigest()[:16]
    return f"{client_id}:{digest}"


@contextmanager
def _locked_token_cache(cache_path: Path):
    cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = cache_path.with_name(f"{cache_path.name}.lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _read_token_cache_entries(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.exists():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    tokens = raw.get("tokens")
    if not isinstance(tokens, dict):
        return {}
    return {
        str(key): dict(val)
        for key, val in tokens.items()
        if isinstance(key, str) and isinstance(val, dict)
    }


def _write_token_cache_entries(cache_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = json.dumps({"tokens": entries}, indent=2, sort_keys=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_path.name}.", suffix=".tmp", dir=str(cache_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, cache_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class ColabTokenManager:
    def __init__(
        self,
        adc_path: str | Path = DEFAULT_ADC_PATH,
        *,
        quota_project: str | None = None,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        clock: Callable[[], float] = time.time,
        cache_path: str | Path | None = None,
    ) -> None:
        self.adc_path = Path(adc_path).expanduser()
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._cache_key: str | None = None
        self._quota_project: str = quota_project if quota_project is not None else DEFAULT_QUOTA_PROJECT
        self._urlopen = urlopen
        self._clock = clock
        self._cache_path_override: Path | None = Path(cache_path).expanduser() if cache_path is not None else None

    def _resolve_cache_path(self) -> Path:
        if self._cache_path_override is not None:
            return self._cache_path_override
        env_path = os.environ.get(TOKEN_CACHE_ENV_VAR, "").strip()
        if env_path:
            return Path(env_path).expanduser()
        return Path(DEFAULT_TOKEN_CACHE_PATH).expanduser()

    def _load_adc(self) -> dict[str, Any]:
        if not self.adc_path.exists():
            raise ColabAuthError(f"Colab ADC file not found: {self.adc_path}")
        try:
            data = json.loads(self.adc_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ColabAuthError(f"Failed to read Colab ADC file: {exc}") from exc
        if not isinstance(data, dict):
            raise ColabAuthError("Colab ADC file is not a JSON object")
        for key in ("client_id", "client_secret", "refresh_token"):
            if not data.get(key):
                raise ColabAuthError(f"Colab ADC file missing required key: {key}")
        if not self._quota_project and data.get("quota_project_id"):
            self._quota_project = str(data["quota_project_id"])
        return data

    def get_credentials(self, *, force_refresh: bool = False) -> tuple[str, str]:
        now = self._clock()
        adc = self._load_adc()
        client_id = str(adc["client_id"])
        refresh_token = str(adc["refresh_token"])
        cache_key = _token_cache_key(client_id, refresh_token)

        if (
            not force_refresh
            and self._access_token
            and self._cache_key == cache_key
            and now < self._expires_at
        ):
            return self._access_token, self._quota_project

        cache_path = self._resolve_cache_path()
        with _locked_token_cache(cache_path):
            now = self._clock()
            entries = _read_token_cache_entries(cache_path)
            if not force_refresh:
                cached = entries.get(cache_key)
                if isinstance(cached, dict):
                    cached_token = cached.get("access_token")
                    cached_expires_at = cached.get("expires_at")
                    if (
                        isinstance(cached_token, str)
                        and cached_token
                        and isinstance(cached_expires_at, (int, float))
                        and not isinstance(cached_expires_at, bool)
                        and now < float(cached_expires_at)
                    ):
                        self._access_token = cached_token
                        self._expires_at = float(cached_expires_at)
                        self._cache_key = cache_key
                        return self._access_token, self._quota_project

            payload = urllib.parse.urlencode(
                {
                    "client_id": client_id,
                    "client_secret": adc["client_secret"],
                    "refresh_token": refresh_token,
                    "grant_type": "refresh_token",
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                TOKEN_URL,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            try:
                with self._urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    err_body = str(exc)
                if exc.code == 400 and "invalid_grant" in f"{exc} {err_body}".lower():
                    self._access_token = None
                    self._expires_at = 0.0
                    self._cache_key = None
                    if cache_key in entries:
                        del entries[cache_key]
                        _write_token_cache_entries(cache_path, entries)
                    raise ColabAuthError(
                        f"Colab OAuth refresh failed (400 invalid_grant): {err_body or exc}"
                    ) from exc
                raise ColabAuthError(
                    f"Failed to refresh Colab OAuth token (HTTP {exc.code}): {err_body or exc}"
                ) from exc
            except Exception as exc:
                raise ColabAuthError(f"Failed to refresh Colab OAuth token: {exc}") from exc

            token = body.get("access_token")
            if not token:
                raise ColabAuthError("OAuth token refresh response missing access_token")
            expires_in = 3600 if body.get("expires_in") is None else int(body["expires_in"])
            expires_at = float(now + expires_in - TOKEN_EXPIRY_MARGIN_SEC)
            self._access_token = str(token)
            self._expires_at = expires_at
            self._cache_key = cache_key
            entries[cache_key] = {
                "client_id": client_id,
                "refresh_token_sha256": cache_key.split(":", 1)[1],
                "access_token": self._access_token,
                "expires_at": self._expires_at,
                "updated_at": now,
            }
            _write_token_cache_entries(cache_path, entries)
            return self._access_token, self._quota_project


class ColabMCPClient:
    def __init__(
        self,
        *,
        adc_path: str | Path = DEFAULT_ADC_PATH,
        mcp_url: str = MCP_URL,
        quota_project: str | None = None,
        rpc_timeout_sec: int = DEFAULT_RPC_TIMEOUT_SEC,
        token_manager: ColabTokenManager | None = None,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        sleep_fn: Callable[[float], None] = time.sleep,
        transport: MCPTransport | None = None,
    ) -> None:
        self.mcp_url = mcp_url
        self.rpc_timeout_sec = rpc_timeout_sec
        self._urlopen = urlopen
        self._sleep = sleep_fn
        self._transport = transport
        self.token_manager = token_manager or ColabTokenManager(
            adc_path=adc_path,
            quota_project=quota_project,
            urlopen=urlopen,
        )
        self._req_seq = 0

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: int | None = None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        req_timeout = self.rpc_timeout_sec if timeout_sec is None else timeout_sec
        if self._transport is not None:
            return self._transport(name, arguments, req_timeout)

        self._req_seq += 1
        msg = {
            "jsonrpc": "2.0",
            "id": self._req_seq,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        body_bytes = json.dumps(msg, separators=(",", ":")).encode("utf-8")

        auth_refreshed = False
        force_refresh = False
        quota_retry_idx = 0

        while True:
            token, quota_project = self.token_manager.get_credentials(force_refresh=force_refresh)
            force_refresh = False
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "Authorization": f"Bearer {token}",
            }
            if quota_project:
                headers["x-goog-user-project"] = quota_project
            req = urllib.request.Request(
                self.mcp_url,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with self._urlopen(req, timeout=req_timeout) as resp:
                    ct = resp.headers.get("Content-Type", "application/json")
                    raw = resp.read()
                    messages = _parse_mcp_response(raw, ct)
                    if not messages:
                        return True, f"Empty MCP response for {name}", None
                    result_msg = next(
                        (m for m in reversed(messages) if isinstance(m, dict) and ("result" in m or "error" in m)),
                        messages[-1],
                    )
                    is_err, text, parsed = _extract_tool_result(result_msg)
                    if is_err and _is_quota_error(text) and quota_retry_idx < len(QUOTA_RETRY_DELAYS_SEC):
                        self._sleep(QUOTA_RETRY_DELAYS_SEC[quota_retry_idx])
                        quota_retry_idx += 1
                        continue
                    return is_err, text, parsed
            except urllib.error.HTTPError as err:
                if err.code == 401 and not auth_refreshed:
                    auth_refreshed = True
                    force_refresh = True
                    continue
                err_body = err.read().decode("utf-8", errors="replace")[:500]
                if _is_quota_error(err_body, status_code=err.code) and quota_retry_idx < len(QUOTA_RETRY_DELAYS_SEC):
                    self._sleep(QUOTA_RETRY_DELAYS_SEC[quota_retry_idx])
                    quota_retry_idx += 1
                    continue
                return True, f"Colab MCP HTTP {err.code}: {err_body}", None
            except (TimeoutError, socket.timeout, urllib.error.URLError) as err:
                return True, f"Colab MCP transport error on {name}: {err}", None

    def list_runtimes(self) -> list[dict[str, Any]]:
        is_err, text, parsed = self.call_tool("list_runtimes", {}, timeout_sec=30)
        if is_err:
            if _is_auth_error_text(text):
                raise ColabAuthError(f"list_runtimes auth failed: {text}")
            raise ColabTransientError(f"list_runtimes failed: {text}")
        runtimes = (parsed or {}).get("runtimes")
        return list(runtimes) if isinstance(runtimes, list) else []

    def create_runtime(
        self,
        *,
        variant: str,
        accelerator: str,
        shape: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        accel_upper = accelerator.strip().upper()
        if accel_upper in FORBIDDEN_ACCELERATORS:
            raise ValueError(f"Forbidden Colab accelerator requested: {accelerator}")
        args = {
            "requestId": request_id or str(uuid.uuid4()),
            "runtime": {
                "runtimeSpec": {
                    "variant": variant,
                    "accelerator": accel_upper,
                    "shape": shape,
                }
            },
        }
        is_err, text, parsed = self.call_tool("create_runtime", args)
        if is_err:
            if _is_auth_error_text(text):
                raise ColabAuthError(f"create_runtime({accel_upper}/{shape}) auth failed: {text}")
            raise ColabCapacityError(f"create_runtime({accel_upper}/{shape}) failed: {text}")
        runtime_obj = parsed if isinstance(parsed, dict) else {}
        if not runtime_obj.get("name"):
            raise ColabCapacityError(
                f"create_runtime({accel_upper}/{shape}) returned no runtime name: {text[:300]}"
            )
        return runtime_obj

    def execute_code(
        self,
        code: str,
        *,
        runtime: str | None = None,
        session: str | None = None,
        execution_id: str | None = None,
        timeout_sec: int | None = None,
    ) -> dict[str, Any]:
        if bool(runtime) == bool(session):
            raise ValueError("execute_code requires exactly one of 'runtime' or 'session'")
        args: dict[str, Any] = {"code": code}
        if runtime:
            args["runtime"] = runtime
        if session:
            args["session"] = session
            args["executionId"] = execution_id or str(uuid.uuid4())
        is_err, text, parsed = self.call_tool("execute_code", args, timeout_sec=timeout_sec)
        if is_err:
            if _is_auth_error_text(text):
                raise ColabAuthError(f"execute_code auth failed: {text}")
            raise ColabTransientError(f"execute_code failed: {text}")
        return parsed if isinstance(parsed, dict) else {"stdout": text}

    def delete_runtime(self, name: str, *, allow_missing: bool = True) -> bool:
        is_err, text, _ = self.call_tool(
            "delete_runtime",
            {"name": name, "allowMissing": allow_missing},
            timeout_sec=60,
        )
        if is_err:
            if _is_auth_error_text(text):
                raise ColabAuthError(f"delete_runtime({name}) auth failed: {text}")
            raise ColabTransientError(f"delete_runtime({name}) failed: {text}")
        return True

    def get_subscription(self) -> dict[str, Any]:
        is_err, text, parsed = self.call_tool("get_subscription", {}, timeout_sec=30)
        if is_err:
            if _is_auth_error_text(text):
                raise ColabAuthError(f"get_subscription auth failed: {text}")
            raise ColabTransientError(f"get_subscription failed: {text}")
        if not isinstance(parsed, dict):
            raise ColabTransientError(f"get_subscription returned non-object payload: {text[:200]}")
        return parsed


class ColabProvider:
    name = "colab"
    provider_type = "colab"

    def __init__(
        self,
        *,
        client: ColabMCPClient | None = None,
        transport: MCPTransport | None = None,
        name: str = "colab",
        gcloud_config_dir: str | Path | None = None,
        adc_path: str | Path | None = None,
        token_cache_path: str | Path | None = None,
        mcp_url: str = MCP_URL,
        quota_project: str | None = None,
        rpc_timeout_sec: int = DEFAULT_RPC_TIMEOUT_SEC,
        pool_name: str = DEFAULT_POOL_NAME,
        granted_cu: float = DEFAULT_GRANTED_CU,
        max_slots: int = 1,
        upload_raw_chunk_bytes: int = UPLOAD_RAW_CHUNK_BYTES,
        orphan_max_age_sec: int = 3600,
        active_leases: Iterable[Lease] | None = None,
        rclone_config_path: str | Path | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Colab provider name must be non-empty")
        self.name = name.strip()
        self.gcloud_config_dir = Path(gcloud_config_dir).expanduser() if gcloud_config_dir else None
        isolated_account = (
            self.name != self.provider_type or self.gcloud_config_dir is not None or bool(adc_path)
        )
        if not adc_path and self.gcloud_config_dir:
            adc_path = self.gcloud_config_dir / "application_default_credentials.json"
        self.adc_path = Path(adc_path or DEFAULT_ADC_PATH).expanduser()
        if quota_project is None:
            quota_project = "" if isolated_account else DEFAULT_QUOTA_PROJECT
        self.quota_project = quota_project
        self.client = client if client is not None else ColabMCPClient(
            token_manager=ColabTokenManager(
                adc_path=self.adc_path, quota_project=self.quota_project, cache_path=token_cache_path,
            ),
            mcp_url=mcp_url,
            rpc_timeout_sec=rpc_timeout_sec,
            transport=transport,
        )
        self.pool_name = pool_name
        self.granted_cu = granted_cu
        self.max_slots = max_slots
        self.upload_raw_chunk_bytes = upload_raw_chunk_bytes
        self.orphan_max_age_sec = orphan_max_age_sec
        self.rclone_config_path = rclone_config_path
        self._active_leases: dict[str, Lease] = {}
        self._active_runtimes: set[str] = set()
        if active_leases is not None:
            for lease in active_leases:
                self.register_lease(lease)

    def register_lease(self, lease: Lease) -> None:
        runtime_name = self._lease_runtime_name(lease)
        if runtime_name:
            self._active_leases[runtime_name] = lease

    def release_lease(self, runtime_or_lease_id: str) -> None:
        self._active_leases.pop(runtime_or_lease_id, None)
        for key, lease in list(self._active_leases.items()):
            if lease.lease_id == runtime_or_lease_id:
                self._active_leases.pop(key, None)

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku="colab-h100",
                    pool=self.pool_name,
                    gpu="h100",
                    vram_gb=80,
                    gpus=1,
                    cpu_cores=12.0,
                    mem_gb=167.0,
                    max_runtime_minutes=720,
                    units_per_hour=11.8,
                    setup_sec=45,
                    speed_factor=1.6,
                    extra={
                        "variant": "VARIANT_GPU",
                        "accelerator": "H100",
                        "shape": "SHAPE_STANDARD",
                    },
                ),
                SkuSpec(
                    sku="colab-a100",
                    pool=self.pool_name,
                    gpu="a100-40",
                    vram_gb=40,
                    gpus=1,
                    cpu_cores=12.0,
                    mem_gb=83.0,
                    max_runtime_minutes=MAX_RUNTIME_MINUTES,
                    units_per_hour=8.9,
                    setup_sec=45,
                    speed_factor=1.0,
                    extra={
                        "variant": "VARIANT_GPU",
                        "accelerator": "A100",
                        "shape": "SHAPE_HIGHMEM",
                    },
                ),
                SkuSpec(
                    sku="colab-l4",
                    pool=self.pool_name,
                    gpu="l4",
                    vram_gb=24,
                    gpus=1,
                    cpu_cores=12.0,
                    mem_gb=53.0,
                    max_runtime_minutes=MAX_RUNTIME_MINUTES,
                    units_per_hour=1.9,
                    setup_sec=30,
                    speed_factor=0.55,
                    extra={
                        "variant": "VARIANT_GPU",
                        "accelerator": "L4",
                        "shape": "SHAPE_STANDARD",
                    },
                ),
                SkuSpec(
                    sku="colab-cpu-highmem",
                    pool=self.pool_name,
                    gpu="none",
                    vram_gb=0,
                    gpus=1,
                    cpu_cores=8.0,
                    mem_gb=51.0,
                    max_runtime_minutes=720,
                    units_per_hour=0.11,
                    setup_sec=20,
                    speed_factor=1.0,
                    extra={
                        "variant": "VARIANT_CPU",
                        "accelerator": "NONE",
                        "shape": "SHAPE_HIGHMEM",
                    },
                ),
            ],
            supports_checkpoint=True,
            extra={
                "provider_type": self.provider_type,
                "forbidden_accelerators": sorted(FORBIDDEN_ACCELERATORS),
                **({"gcloud_config_dir": str(self.gcloud_config_dir)} if self.gcloud_config_dir else {}),
            },
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return evaluate_provider_quote(self, spec, state)

    def validate_spec(self, spec: JobSpec) -> Reject | None:
        if spec.resources.gpu is not None and spec.resources.gpu.strip().upper() in FORBIDDEN_ACCELERATORS:
            return Reject(provider=self.name, pool=self.pool_name, reason=RejectReason.DISALLOWED, detail=f"accelerator {spec.resources.gpu} is forbidden on colab")
        return None

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        sku_spec = self._select_sku_for_launch(spec, lease)
        reused_lease = False
        session_name: str | None = None

        if lease is not None and self._is_lease_compatible(lease, sku_spec, spec):
            runtime_name = self._lease_runtime_name(lease)
            session_raw = lease.extra.get("session_name")
            session_name = str(session_raw) if session_raw else None
            reused_lease = True
            self.register_lease(lease)
        else:
            runtime_obj = self._create_runtime_checked(sku_spec)
            runtime_name = str(runtime_obj["name"])

        self._active_runtimes.add(runtime_name)
        remote_root = f"/tmp/gpupie_{safe_job_id(spec.job_id)}"
        paths = KernelPaths(
            remote_root=remote_root, code_dir=f"{remote_root}/code",
            in_dir=f"{remote_root}/in", out_dir=f"{remote_root}/out",
            ckpt_dir=f"{remote_root}/ckpt", pid_path=f"{remote_root}/attempt_{attempt}.pid",
            log_path=f"{remote_root}/attempt_{attempt}.log",
            rc_path=f"{remote_root}/attempt_{attempt}.rc",
            telemetry_path=f"{remote_root}/.gpupie_telemetry.json",
        )

        def exec_code(code: str, timeout: float) -> str:
            nonlocal session_name
            if session_name:
                res = self.client.execute_code(code, session=session_name, timeout_sec=timeout)
            else:
                res = self.client.execute_code(code, runtime=runtime_name, timeout_sec=timeout)
                session_name = str(res.get("session") or "") or None
                if not session_name:
                    raise ColabTransientError("Colab execute_code did not return a reusable session name")
            return str(res.get("stdout") or "")

        try:
            stage_kernel_workspace(
                exec_code, spec, paths, upload_raw_chunk_bytes=self.upload_raw_chunk_bytes,
                max_file_bytes=MAX_UPLOAD_FILE_BYTES, exclude_dirs=EXCLUDE_DIR_NAMES,
                exclude_suffixes=EXCLUDE_FILE_SUFFIXES,
            )
            rclone_remote_path = stage_rclone_conf(
                exec_code, spec, remote_root, rclone_config_path=self.rclone_config_path,
            )
            launched_pid = launch_kernel_process(
                exec_code, spec, paths, attempt=attempt, rclone_remote_path=rclone_remote_path,
            )
        except Exception:
            self._active_runtimes.discard(runtime_name)
            if reused_lease:
                self.release_lease(runtime_name)
            self._delete_runtime_best_effort(runtime_name)
            raise

        pull_globs = [str(g) for g in (spec.extra.get("pull_globs") or []) if str(g).strip()]
        return Handle(
            provider=self.name,
            sku=sku_spec.sku,
            pool=sku_spec.pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=runtime_name,
            started_at=utc_now(),
            workdir=remote_root,
            extra={
                "runtime_name": runtime_name,
                "session_name": session_name,
                "pid": launched_pid,
                "pid_path": paths.pid_path,
                "log_path": paths.log_path,
                "rc_path": paths.rc_path,
                "telemetry_path": paths.telemetry_path,
                "code_dir": paths.code_dir,
                "in_dir": paths.in_dir,
                "out_dir": paths.out_dir,
                "ckpt_dir": paths.ckpt_dir,
                "rclone_path": rclone_remote_path,
                "pull_globs": pull_globs,
                "reused_lease": reused_lease,
                "lease_id": lease.lease_id if reused_lease and lease is not None else None,
                "variant": sku_spec.extra.get("variant"),
                "accelerator": sku_spec.extra.get("accelerator"),
                "shape": sku_spec.extra.get("shape"),
            },
        )

    def poll(self, h: Handle) -> AttemptStatus:
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        status = poll_kernel_process(
            lambda code, timeout: str(self._execute_on_handle(h, code, timeout_sec=timeout).get("stdout") or ""),
            h, empty_message="empty poll response from colab runtime",
            on_exec_error=self._classify_poll_exception,
        )
        if status.state != AttemptState.RUNNING:
            self._active_runtimes.discard(runtime_name)
        return status

    def logs(self, h: Handle, tail: int = 200) -> str:
        return read_kernel_logs(
            lambda code, timeout: str(self._execute_on_handle(h, code, timeout_sec=timeout).get("stdout") or ""),
            h, tail=tail,
        )

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        return fetch_kernel_outputs(
            lambda code, timeout: str(self._execute_on_handle(h, code, timeout_sec=timeout).get("stdout") or ""),
            h, dest, max_pull_file_bytes=MAX_PULL_FILE_BYTES, include_code_globs=True,
        )

    def cancel(self, h: Handle) -> None:
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        try:
            cancel_kernel_process(
                lambda code, timeout: str(self._execute_on_handle(h, code, timeout_sec=timeout).get("stdout") or ""),
                h,
            )
        finally:
            self._active_runtimes.discard(runtime_name)
            self._delete_runtime_best_effort(runtime_name)

    def _delete_runtime_best_effort(self, runtime_name: str) -> None:
        if not runtime_name:
            return
        try:
            self.client.delete_runtime(runtime_name, allow_missing=True)
        except Exception as exc:
            logger.warning("best-effort delete_runtime(%s) failed: %s", runtime_name, exc)

    def reap_orphans(
        self,
        active_leases: Iterable[Lease] | None = None,
        *,
        force_untracked: bool = False,
    ) -> list[str]:
        now = utc_now()
        protected: set[str] = set(self._active_runtimes)
        for runtime_name, lease in list(self._active_leases.items()):
            if lease.expires_at > now:
                protected.add(runtime_name)
            else:
                self._active_leases.pop(runtime_name, None)
        if active_leases is not None:
            for lease in active_leases:
                if lease.provider == self.name and lease.expires_at > now:
                    rt_name = self._lease_runtime_name(lease)
                    if rt_name:
                        protected.add(rt_name)

        runtimes = self.client.list_runtimes()
        incompatible_names = {
            str(rt.get("name") or "").strip()
            for rt in _find_incompatible_warm_runtimes(runtimes)
            if str(rt.get("name") or "").strip()
        }
        reaped: list[str] = []
        for rt in runtimes:
            if not isinstance(rt, dict) or not _is_runtime_active(rt):
                continue
            name = str(rt.get("name") or "").strip()
            if name in protected:
                continue
            is_incompatible = name in incompatible_names
            created_at = _parse_iso_timestamp(rt.get("createTime") or rt.get("create_time"))
            if created_at is not None:
                is_stale = (now - created_at).total_seconds() >= self.orphan_max_age_sec
            else:
                conn_info = rt.get("connectionInfo") if isinstance(rt.get("connectionInfo"), dict) else {}
                expire_at = _parse_iso_timestamp(conn_info.get("expireTime") or conn_info.get("expire_time"))
                is_stale = expire_at is not None and expire_at <= now
            if is_incompatible or is_stale or force_untracked:
                self.client.delete_runtime(name, allow_missing=True)
                reaped.append(name)
        return reaped

    def reconcile_usage(self) -> list[UsageEvent]:
        try:
            sub = self.client.get_subscription()
        except ColabAuthError:
            raise
        except ColabProviderError:
            raise
        except Exception as exc:
            text = str(exc)
            if _is_auth_error_text(text):
                raise ColabAuthError(f"get_subscription auth failed: {text}") from exc
            raise ColabTransientError(f"get_subscription failed: {text}") from exc

        remaining_cu = _extract_remaining_cu(sub)
        if remaining_cu is None:
            if isinstance(sub, dict) and sub.get("tier"):
                return []
            raise ColabTransientError(
                "get_subscription response missing compute units balance",
                provider_signal="transient_schema_error",
            )
        used_cu = max(0.0, round(self.granted_cu - remaining_cu, 2))
        return [
            UsageEvent(
                pool=self.pool_name,
                provider=self.name,
                sku="subscription",
                units=used_cu,
                unit="cu",
                source="reconciled",
                recorded_at=utc_now(),
                extra={
                    "remaining_cu": remaining_cu,
                    "granted_cu": self.granted_cu,
                    "subscription": sub,
                },
            )
        ]

    def _select_sku_for_launch(self, spec: JobSpec, lease: Lease | None) -> SkuSpec:
        skus = self.capabilities().skus
        by_name = {s.sku: s for s in skus}

        if spec.resources.gpu is not None and spec.resources.gpu.strip().upper() in FORBIDDEN_ACCELERATORS:
            raise ValueError(f"Forbidden Colab accelerator requested: {spec.resources.gpu}")

        requested_sku = spec.extra.get("_sku")
        if isinstance(requested_sku, str) and requested_sku in by_name:
            return by_name[requested_sku]

        def _sku_fits(s: SkuSpec) -> bool:
            if not gpu_matches(spec.resources.gpu, s.gpu):
                return False
            if s.gpus < spec.resources.gpus:
                return False
            if s.vram_gb < spec.resources.min_vram_gb:
                return False
            if s.cpu_cores > 0 and spec.resources.cpu > s.cpu_cores:
                return False
            if s.mem_gb > 0 and spec.resources.mem_gb > s.mem_gb:
                return False
            return True

        if lease is not None and lease.provider == self.name and lease.sku in by_name:
            leased_sku = by_name[lease.sku]
            if _sku_fits(leased_sku) and self._is_lease_compatible(lease, leased_sku, spec):
                return leased_sku

        matching = [s for s in skus if _sku_fits(s)]
        if not matching:
            raise ColabCapacityError(
                f"No supported Colab SKU matches gpu={spec.resources.gpu} min_vram_gb={spec.resources.min_vram_gb}"
            )
        matching.sort(key=lambda s: (s.units_per_hour, s.vram_gb))
        return matching[0]

    def _is_lease_compatible(self, lease: Lease, sku_spec: SkuSpec, spec: JobSpec) -> bool:
        if lease.provider != self.name:
            return False
        if lease.sku != sku_spec.sku:
            return False
        if lease.expires_at <= utc_now():
            return False
        if lease.env_hash and spec.env.env_hash and lease.env_hash != spec.env.env_hash:
            return False
        if not self._lease_runtime_name(lease):
            return False
        lease_spec = lease.extra.get("runtime_spec")
        if not isinstance(lease_spec, Mapping):
            lease_spec = lease.extra
        for key in ("variant", "accelerator", "shape"):
            lease_val = lease_spec.get(key)
            if lease_val is not None and str(lease_val).strip():
                expected = str(sku_spec.extra.get(key) or "").strip()
                if str(lease_val).strip().upper() != expected.upper():
                    return False
        return True

    @staticmethod
    def _lease_runtime_name(lease: Lease) -> str:
        raw = lease.extra.get("runtime_name") or lease.lease_id
        return str(raw).strip()

    def _create_runtime_checked(self, sku_spec: SkuSpec) -> dict[str, Any]:
        variant = str(sku_spec.extra["variant"])
        accelerator = str(sku_spec.extra["accelerator"])
        shape = str(sku_spec.extra["shape"])
        try:
            return self.client.create_runtime(variant=variant, accelerator=accelerator, shape=shape)
        except ColabCapacityError as exc:
            if _is_precondition_error_text(str(exc)):
                active_names = self._list_active_runtime_names()
                if active_names:
                    raise ColabSlotOccupiedError(
                        f"Colab concurrency slot occupied by active runtimes {active_names}: {exc}",
                        occupied_runtimes=active_names,
                    ) from exc
                raise ColabCapacityError(
                    f"Colab capacity shortage on {sku_spec.sku}: {exc}",
                    provider_signal="capacity_precondition_failed",
                ) from exc
            raise

    def _execute_on_handle(
        self,
        h: Handle,
        code: str,
        *,
        timeout_sec: int = 30,
    ) -> dict[str, Any]:
        session_name = str(h.extra.get("session_name") or "")
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        if not session_name:
            res = self.client.execute_code(code, runtime=runtime_name, timeout_sec=timeout_sec)
            new_session = str(res.get("session") or "").strip()
            if new_session:
                h.extra["session_name"] = new_session
            return res
        try:
            return self.client.execute_code(code, session=session_name, timeout_sec=timeout_sec)
        except Exception as exc:
            if runtime_name and _is_not_found_error_text(str(exc)):
                res = self.client.execute_code(code, runtime=runtime_name, timeout_sec=timeout_sec)
                new_session = str(res.get("session") or "").strip()
                if new_session:
                    h.extra["session_name"] = new_session
                return res
            raise

    def _list_active_runtime_names(self) -> list[str]:
        try:
            runtimes = self.client.list_runtimes()
        except Exception:
            return []
        return [
            str(rt.get("name") or "").strip()
            for rt in runtimes
            if isinstance(rt, dict) and _is_runtime_active(rt)
        ]

    def _classify_poll_exception(self, exc: Exception, elapsed: float) -> AttemptStatus:
        text = str(exc)
        if isinstance(exc, ColabAuthError) or _is_auth_error_text(text):
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="auth",
                elapsed_sec=elapsed,
                message=text,
            )
        if _is_precondition_error_text(text):
            active_names = self._list_active_runtime_names()
            if active_names:
                return AttemptStatus(
                    state=AttemptState.FAILED,
                    exit_code=None,
                    provider_signal="transient_slot_occupied",
                    elapsed_sec=elapsed,
                    message=f"Precondition check failed with active warm runtimes {active_names}: {text}",
                    extra={"precondition_cause": "occupied_slot", "active_runtimes": active_names},
                )
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="capacity_precondition_failed",
                elapsed_sec=elapsed,
                message=f"Precondition check failed with no active runtimes (capacity shortage): {text}",
                extra={"precondition_cause": "capacity_shortage", "active_runtimes": []},
            )
        if _is_recycled_error_text(text):
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="runtime_recycled",
                elapsed_sec=elapsed,
                message=text,
            )
        if "timeout" in text.lower() or "timed out" in text.lower():
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="rpc_timeout",
                elapsed_sec=elapsed,
                message=text,
            )
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=None,
            provider_signal="transient",
            elapsed_sec=elapsed,
            message=text,
        )
