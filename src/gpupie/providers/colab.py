from __future__ import annotations

import base64
import json
import logging
import os
import re
import shlex
import socket
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from gpupie.router import compute_shadow_rate, gpu_matches
from gpupie.telemetry import build_colab_telemetry_wrapper, parse_colab_telemetry

logger = logging.getLogger(__name__)

MCP_URL = os.environ.get("COLAB_MCP_URL", "https://colaboratory.googleapis.com/mcp")
TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_QUOTA_PROJECT = os.environ.get("COLAB_QUOTA_PROJECT", "")
DEFAULT_ADC_PATH = os.environ.get(
    "GOOGLE_APPLICATION_CREDENTIALS",
    os.path.expanduser("~/.config/gcloud/application_default_credentials.json"),
)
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

_URGENCY_ALPHA: dict[str, float] = {
    "batch": 0.0001,
    "interactive": 0.001,
}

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


def _read_rclone_conf(rclone_config_path: str | Path | None) -> bytes | None:
    if not rclone_config_path:
        return None
    candidate = Path(rclone_config_path).expanduser()
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.read_bytes()
    except OSError:
        return None
    return None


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


def _pack_code_tarball(
    code_path: Path,
    dest_tar: Path,
    *,
    extra_packages: Mapping[str, str | Path] | None = None,
    include_paths: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
) -> None:
    raw = pack_workspace_bundle(
        code_path,
        max_file_bytes=MAX_UPLOAD_FILE_BYTES,
        exclude_dirs=EXCLUDE_DIR_NAMES,
        exclude_suffixes=EXCLUDE_FILE_SUFFIXES,
        extra_packages=extra_packages,
        include_paths=include_paths,
        extra_exclude_dirs=extra_exclude_dirs,
        strict_max_size=False,
    )
    dest_tar.write_bytes(raw)


class ColabTokenManager:
    def __init__(
        self,
        adc_path: str | Path = DEFAULT_ADC_PATH,
        *,
        quota_project: str | None = None,
        urlopen: Callable[..., Any] = urllib.request.urlopen,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.adc_path = Path(adc_path).expanduser()
        self._access_token: str | None = None
        self._expires_at: float = 0.0
        self._quota_project: str = quota_project if quota_project is not None else DEFAULT_QUOTA_PROJECT
        self._urlopen = urlopen
        self._clock = clock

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
        if not force_refresh and self._access_token and now < self._expires_at - 300:
            return self._access_token, self._quota_project

        adc = self._load_adc()
        payload = urllib.parse.urlencode(
            {
                "client_id": adc["client_id"],
                "client_secret": adc["client_secret"],
                "refresh_token": adc["refresh_token"],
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
        except Exception as exc:
            raise ColabAuthError(f"Failed to refresh Colab OAuth token: {exc}") from exc

        token = body.get("access_token")
        if not token:
            raise ColabAuthError("OAuth token refresh response missing access_token")
        self._access_token = str(token)
        self._expires_at = now + int(body.get("expires_in", 3600))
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

    def __init__(
        self,
        *,
        client: ColabMCPClient | None = None,
        transport: MCPTransport | None = None,
        adc_path: str | Path = DEFAULT_ADC_PATH,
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
        self.client = client or ColabMCPClient(
            adc_path=adc_path,
            mcp_url=mcp_url,
            quota_project=quota_project,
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
            extra={"forbidden_accelerators": sorted(FORBIDDEN_ACCELERATORS)},
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        now = utc_now()
        if spec.resources.gpu is not None and spec.resources.gpu.strip().upper() in FORBIDDEN_ACCELERATORS:
            return Reject(
                provider=self.name,
                sku=None,
                pool=self.pool_name,
                reason=RejectReason.DISALLOWED,
                detail=f"accelerator {spec.resources.gpu} is forbidden on colab",
            )

        if self.name in state.circuit_broken:
            return Reject(
                provider=self.name,
                sku=None,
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
                sku=None,
                pool=self.pool_name,
                reason=RejectReason.NO_SLOT,
                detail=f"slots full ({active_slots}/{slot_limit})",
            )

        quotes: list[Quote] = []
        rejects: list[Reject] = []
        for sku in self.capabilities().skus:
            outcome = self._evaluate_sku(sku, spec, state, now)
            if isinstance(outcome, Quote):
                quotes.append(outcome)
            else:
                rejects.append(outcome)

        if quotes:
            quotes.sort(key=lambda q: (q.score, q.shadow_cost_usd, q.est_start_sec + q.est_run_sec, q.sku))
            return quotes[0]

        priority = {
            RejectReason.DISALLOWED: 0,
            RejectReason.POOL_EMPTY: 1,
            RejectReason.RUNTIME_LIMIT: 2,
            RejectReason.CASH_CAP: 3,
            RejectReason.COOLDOWN: 4,
            RejectReason.INSUFFICIENT_MEM: 5,
            RejectReason.INSUFFICIENT_CPU: 6,
            RejectReason.VRAM: 7,
            RejectReason.UNSUPPORTED: 8,
        }
        rejects.sort(key=lambda r: priority.get(r.reason, 99))
        return rejects[0]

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
        safe_job_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.job_id)
        remote_root = f"/tmp/gpupie_{safe_job_id}"
        code_dir = f"{remote_root}/code"
        in_dir = f"{remote_root}/in"
        out_dir = f"{remote_root}/out"
        ckpt_dir = f"{remote_root}/ckpt"
        pid_path = f"{remote_root}/attempt_{attempt}.pid"
        log_path = f"{remote_root}/attempt_{attempt}.log"
        rc_path = f"{remote_root}/attempt_{attempt}.rc"
        telemetry_path = f"{remote_root}/.gpupie_telemetry.json"

        raw_extra_packages = spec.code.extra.get("extra_packages")
        extra_packages = raw_extra_packages if isinstance(raw_extra_packages, Mapping) else None
        raw_include_paths = spec.code.extra.get("include_paths")
        include_paths = list(raw_include_paths) if isinstance(raw_include_paths, (list, tuple)) else None
        raw_exclude_dirs = spec.code.extra.get("exclude_dirs")
        extra_exclude_dirs = list(raw_exclude_dirs) if isinstance(raw_exclude_dirs, (list, tuple)) else None

        try:
            session_name = self._prepare_remote_workspace(
                runtime_name=runtime_name,
                session_name=session_name,
                remote_root=remote_root,
                code_dir=code_dir,
                in_dir=in_dir,
                out_dir=out_dir,
                ckpt_dir=ckpt_dir,
                code_uri=spec.code.uri,
                extra_packages=extra_packages,
                include_paths=include_paths,
                extra_exclude_dirs=extra_exclude_dirs,
            )

            rclone_override = (
                spec.extra.get("rclone_config_path")
                or spec.extra.get("rclone_config")
                or spec.extra.get("rclone_conf_path")
            )
            rclone_path = rclone_override if rclone_override is not None else self.rclone_config_path
            rclone_bytes = _read_rclone_conf(rclone_path)
            rclone_remote_path: str | None = None
            if rclone_bytes:
                rclone_remote_path = f"{remote_root}/.rclone.conf"
                rclone_b64 = base64.b64encode(rclone_bytes).decode("ascii")
                stage_rclone_code = (
                    "import base64, os\n"
                    f"p = {rclone_remote_path!r}\n"
                    "fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
                    "with os.fdopen(fd, 'wb') as fh:\n"
                    f"    fh.write(base64.b64decode({rclone_b64!r}))\n"
                    "os.chmod(p, 0o600)\n"
                )
                self.client.execute_code(stage_rclone_code, session=session_name)

            deadline_ts = int(time.time() + spec.max_minutes * 60)
            env_vars = {
                "MAGPIE_IN": in_dir,
                "MAGPIE_OUT": out_dir,
                "MAGPIE_CKPT": ckpt_dir,
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
            if rclone_remote_path:
                env_vars["RCLONE_CONFIG"] = rclone_remote_path
            shell_cmd = " ".join(shlex.quote(part) for part in spec.entry)
            if rclone_remote_path:
                py_wrap = (
                    "import os, subprocess, sys\n"
                    "rc = 1\n"
                    "try:\n"
                    f"    rc = subprocess.call({list(spec.entry)!r})\n"
                    "finally:\n"
                    "    try:\n"
                    f"        os.remove({rclone_remote_path!r})\n"
                    "    except FileNotFoundError:\n"
                    "        pass\n"
                    "sys.exit(rc)\n"
                )
                wrapped_cmd = build_colab_telemetry_wrapper(
                    f"python3 -c {shlex.quote(py_wrap)}",
                    telemetry_path=telemetry_path,
                    log_path=log_path,
                    rc_path=rc_path,
                    cleanup_path=rclone_remote_path,
                )
            else:
                wrapped_cmd = build_colab_telemetry_wrapper(
                    shell_cmd,
                    telemetry_path=telemetry_path,
                    log_path=log_path,
                    rc_path=rc_path,
                )
            launch_code = (
                "import os, subprocess\n"
                f"env = os.environ.copy()\n"
                f"env.update({env_vars!r})\n"
                "prev_pp = env.get('PYTHONPATH', '')\n"
                f"env['PYTHONPATH'] = f'{code_dir}:{{prev_pp}}' if prev_pp else {code_dir!r}\n"
                f"for p in ({rc_path!r}, {pid_path!r}, {telemetry_path!r}):\n"
                "    if os.path.exists(p):\n"
                "        os.remove(p)\n"
                f"proc = subprocess.Popen(['bash', '-lc', {wrapped_cmd!r}], cwd={code_dir!r}, env=env, start_new_session=True)\n"
                f"with open({pid_path!r}, 'w', encoding='utf-8') as fh:\n"
                "    fh.write(str(proc.pid))\n"
                "print(proc.pid)\n"
            )
            launch_res = self.client.execute_code(launch_code, session=session_name)
        except Exception:
            self._active_runtimes.discard(runtime_name)
            if reused_lease:
                self.release_lease(runtime_name)
            self._delete_runtime_best_effort(runtime_name)
            raise
        stdout = str(launch_res.get("stdout") or "").strip()
        launched_pid: int | None = None
        if stdout:
            last_tok = stdout.splitlines()[-1].strip()
            if last_tok.isdigit():
                launched_pid = int(last_tok)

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
                "pid_path": pid_path,
                "log_path": log_path,
                "rc_path": rc_path,
                "telemetry_path": telemetry_path,
                "code_dir": code_dir,
                "in_dir": in_dir,
                "out_dir": out_dir,
                "ckpt_dir": ckpt_dir,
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
        elapsed = max(0.0, (utc_now() - h.started_at).total_seconds())
        session_name = str(h.extra.get("session_name") or "")
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        rc_path = str(h.extra.get("rc_path") or "")
        pid_path = str(h.extra.get("pid_path") or "")
        telemetry_path = str(h.extra.get("telemetry_path") or "")
        pid = h.extra.get("pid")

        poll_code = (
            "import json, os\n"
            f"rc_path = {rc_path!r}\n"
            f"pid_path = {pid_path!r}\n"
            f"telemetry_path = {telemetry_path!r}\n"
            f"pid = {pid!r}\n"
            "done = os.path.exists(rc_path)\n"
            "rc = None\n"
            "if done:\n"
            "    raw_rc = open(rc_path, 'r', encoding='utf-8').read().strip()\n"
            "    rc = int(raw_rc) if raw_rc.lstrip('-').isdigit() else 1\n"
            "if pid is None and os.path.exists(pid_path):\n"
            "    raw_pid = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
            "    pid = int(raw_pid) if raw_pid.isdigit() else None\n"
            "alive = False\n"
            "if not done and pid is not None:\n"
            "    try:\n"
            "        os.kill(int(pid), 0)\n"
            "        alive = True\n"
            "    except ProcessLookupError:\n"
            "        alive = False\n"
            "    except PermissionError:\n"
            "        alive = True\n"
            "telemetry = None\n"
            "if done and telemetry_path and os.path.exists(telemetry_path):\n"
            "    try:\n"
            "        telemetry = json.loads(open(telemetry_path, 'r', encoding='utf-8').read())\n"
            "    except Exception:\n"
            "        telemetry = None\n"
            "print(json.dumps({'done': done, 'rc': rc, 'alive': alive, 'telemetry': telemetry}))\n"
        )
        try:
            res = self._execute_on_handle(h, poll_code, timeout_sec=30)
        except Exception as exc:
            self._active_runtimes.discard(runtime_name)
            return self._classify_poll_exception(exc, elapsed)

        stdout = str(res.get("stdout") or "").strip()
        if not stdout:
            self._active_runtimes.discard(runtime_name)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="transient",
                elapsed_sec=elapsed,
                message="empty poll response from colab runtime",
            )
        try:
            payload = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError:
            self._active_runtimes.discard(runtime_name)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="transient",
                elapsed_sec=elapsed,
                message=f"malformed poll response: {stdout[:200]}",
            )

        if payload.get("done"):
            self._active_runtimes.discard(runtime_name)
            rc = int(payload.get("rc", 1))
            telemetry = parse_colab_telemetry(payload.get("telemetry"))
            if rc == 0:
                return AttemptStatus(
                    state=AttemptState.SUCCEEDED,
                    exit_code=0,
                    elapsed_sec=elapsed,
                    telemetry=telemetry,
                )
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=rc,
                elapsed_sec=elapsed,
                telemetry=telemetry,
            )

        if payload.get("alive"):
            return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed)

        self._active_runtimes.discard(runtime_name)
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=-1,
            provider_signal="runtime_recycled",
            elapsed_sec=elapsed,
            message="remote process exited without writing rc file",
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        log_path = str(h.extra.get("log_path") or "")
        session_name = str(h.extra.get("session_name") or "")
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        if not log_path:
            return ""
        read_code = (
            "import json, os\n"
            f"log_path = {log_path!r}\n"
            f"tail = {int(tail)!r}\n"
            "text = ''\n"
            "if os.path.exists(log_path):\n"
            "    lines = open(log_path, 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
            "    text = '\\n'.join(lines[-tail:]) if tail > 0 else '\\n'.join(lines)\n"
            "print(json.dumps({'log': text}))\n"
        )
        try:
            res = self._execute_on_handle(h, read_code, timeout_sec=30)
        except Exception:
            return ""
        stdout = str(res.get("stdout") or "").strip()
        if not stdout:
            return ""
        try:
            payload = json.loads(stdout.splitlines()[-1])
        except json.JSONDecodeError:
            return stdout
        return str(payload.get("log") or "")

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        out_dir = str(h.extra.get("out_dir") or "")
        code_dir = str(h.extra.get("code_dir") or "")
        pull_globs = [str(g) for g in (h.extra.get("pull_globs") or []) if str(g).strip()]
        if not out_dir and not (code_dir and pull_globs):
            return []
        pull_code = (
            "import base64, glob, json, os\n"
            f"root = {out_dir!r}\n"
            f"code_dir = {code_dir!r}\n"
            f"pull_globs = {pull_globs!r}\n"
            "files = {}\n"
            "if root and os.path.isdir(root):\n"
            "    for dirpath, _, filenames in os.walk(root):\n"
            "        for fname in sorted(filenames):\n"
            "            full = os.path.join(dirpath, fname)\n"
            f"            if os.path.isfile(full) and not os.path.islink(full) and os.path.getsize(full) <= {MAX_PULL_FILE_BYTES}:\n"
            "                rel = os.path.relpath(full, root).replace(os.sep, '/')\n"
            "                with open(full, 'rb') as fh:\n"
            "                    files[rel] = base64.b64encode(fh.read()).decode('ascii')\n"
            "if code_dir and pull_globs and os.path.isdir(code_dir):\n"
            "    code_real = os.path.realpath(code_dir)\n"
            "    for pat in pull_globs:\n"
            "        clean = str(pat).strip().lstrip('/')\n"
            "        if not clean:\n"
            "            continue\n"
            "        for full in sorted(glob.glob(os.path.join(code_dir, clean), recursive=True)):\n"
            "            if not os.path.isfile(full) or os.path.islink(full):\n"
            "                continue\n"
            "            real = os.path.realpath(full)\n"
            "            if not (real == code_real or real.startswith(code_real + os.sep)):\n"
            "                continue\n"
            f"            if os.path.getsize(full) > {MAX_PULL_FILE_BYTES}:\n"
            "                continue\n"
            "            rel = os.path.relpath(real, code_real).replace(os.sep, '/')\n"
            "            if rel not in files:\n"
            "                with open(full, 'rb') as fh:\n"
            "                    files[rel] = base64.b64encode(fh.read()).decode('ascii')\n"
            "print(json.dumps(files))\n"
        )
        res = self._execute_on_handle(h, pull_code, timeout_sec=60)
        stdout = str(res.get("stdout") or "").strip()
        if not stdout:
            return []
        payload = json.loads(stdout.splitlines()[-1])
        if not isinstance(payload, dict):
            return []

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        written: list[str] = []
        for rel_path in sorted(payload.keys()):
            target = (dest_dir / rel_path).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(payload[rel_path]))
            written.append(rel_path)
        return written

    def cancel(self, h: Handle) -> None:
        session_name = str(h.extra.get("session_name") or "")
        runtime_name = str(h.extra.get("runtime_name") or h.remote_id)
        pid = h.extra.get("pid")
        pid_path = str(h.extra.get("pid_path") or "")
        rclone_path = str(h.extra.get("rclone_path") or "")
        kill_code = (
            "import os, signal\n"
            f"pid = {pid!r}\n"
            f"pid_path = {pid_path!r}\n"
            f"rclone_path = {rclone_path!r}\n"
            "if pid is None and pid_path and os.path.exists(pid_path):\n"
            "    raw = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
            "    pid = int(raw) if raw.isdigit() else None\n"
            "if pid is not None:\n"
            "    try:\n"
            "        os.killpg(int(pid), signal.SIGTERM)\n"
            "    except ProcessLookupError:\n"
            "        pass\n"
            "    except PermissionError:\n"
            "        try:\n"
            "            os.kill(int(pid), signal.SIGTERM)\n"
            "        except ProcessLookupError:\n"
            "            pass\n"
            "if rclone_path:\n"
            "    try:\n"
            "        os.remove(rclone_path)\n"
            "    except FileNotFoundError:\n"
            "        pass\n"
        )
        try:
            if session_name:
                self.client.execute_code(kill_code, session=session_name, timeout_sec=30)
            else:
                self.client.execute_code(kill_code, runtime=runtime_name, timeout_sec=30)
        except Exception as exc:
            logger.debug("best-effort cancel execute_code(%s) failed: %s", runtime_name, exc)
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

    def reap_orphans(self, active_leases: Iterable[Lease] | None = None) -> list[str]:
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
            is_stale = created_at is None or (now - created_at).total_seconds() >= self.orphan_max_age_sec
            if is_incompatible or is_stale:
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

        if spec.max_minutes > sku.max_runtime_minutes or (
            not spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes * 0.8
        ):
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} exceeds cap {sku.max_runtime_minutes}",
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
        billable_hours = (est_run_sec + est_start_sec) / 3600.0
        est_cost_units = billable_hours * sku.units_per_hour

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
        )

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

    def _prepare_remote_workspace(
        self,
        *,
        runtime_name: str,
        session_name: str | None,
        remote_root: str,
        code_dir: str,
        in_dir: str,
        out_dir: str,
        ckpt_dir: str,
        code_uri: str,
        extra_packages: Mapping[str, str | Path] | None = None,
        include_paths: Sequence[str] | None = None,
        extra_exclude_dirs: Sequence[str] | None = None,
    ) -> str:
        local_code = Path(code_uri).expanduser()
        raw_tar_bytes = b""
        if local_code.exists():
            with tempfile.NamedTemporaryFile(prefix="gpupie_colab_", suffix=".tar.gz", delete=False) as fh:
                tar_path = Path(fh.name)
            try:
                _pack_code_tarball(
                    local_code,
                    tar_path,
                    extra_packages=extra_packages,
                    include_paths=include_paths,
                    extra_exclude_dirs=extra_exclude_dirs,
                )
                raw_tar_bytes = tar_path.read_bytes()
            finally:
                tar_path.unlink(missing_ok=True)

        remote_tar = f"{remote_root}/code.tar.gz"
        init_code = (
            "import os, shutil\n"
            f"os.makedirs({remote_root!r}, exist_ok=True)\n"
            f"shutil.rmtree({code_dir!r}, ignore_errors=True)\n"
            f"for d in ({code_dir!r}, {in_dir!r}, {out_dir!r}, {ckpt_dir!r}):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            f"open({remote_tar!r}, 'wb').close()\n"
        )
        if session_name:
            self.client.execute_code(init_code, session=session_name)
        else:
            init_res = self.client.execute_code(init_code, runtime=runtime_name)
            session_name = str(init_res.get("session") or "")
            if not session_name:
                raise ColabTransientError("Colab execute_code did not return a reusable session name")

        if raw_tar_bytes:
            chunk_step = max(3, (self.upload_raw_chunk_bytes // 3) * 3)
            for offset in range(0, len(raw_tar_bytes), chunk_step):
                chunk_b64 = base64.b64encode(raw_tar_bytes[offset : offset + chunk_step]).decode("ascii")
                chunk_code = (
                    "import base64\n"
                    f"with open({remote_tar!r}, 'ab') as fh:\n"
                    f"    fh.write(base64.b64decode({chunk_b64!r}))\n"
                )
                self.client.execute_code(chunk_code, session=session_name)

            extract_code = (
                "import os, tarfile\n"
                f"with tarfile.open({remote_tar!r}, 'r:gz') as tf:\n"
                f"    tf.extractall({code_dir!r})\n"
                f"if os.path.exists({remote_tar!r}):\n"
                f"    os.remove({remote_tar!r})\n"
            )
            self.client.execute_code(extract_code, session=session_name)
        return session_name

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
