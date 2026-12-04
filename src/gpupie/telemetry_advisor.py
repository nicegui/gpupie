from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from gpupie.models import JobSpec, Pool

_PYTHON_EXECUTABLES = re.compile(r"^python(\d+(\.\d+)*)?$")
_SHELL_EXECUTABLES = frozenset({"sh", "bash", "zsh"})
_WRAPPER_EXECUTABLES = frozenset({"env", "uv", "poetry", "torchrun", "accelerate"})
_WRAPPER_SUBCOMMANDS = frozenset({"run", "launch"})
_PYTHON_NO_ARG_FLAGS = frozenset({"-u", "-B", "-O", "-OO", "-s", "-E", "-I", "-S", "-v", "-q"})
_SCRIPT_EXTENSIONS = frozenset({".py", ".sh", ".bash", ".rb", ".pl", ".js", ".ts", ".mjs"})


def _is_numeric_token(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def _unwrap_shell_command(tokens: list[str]) -> list[str]:
    if len(tokens) >= 3 and Path(tokens[0]).name in _SHELL_EXECUTABLES and tokens[1] in {"-c", "-lc"}:
        try:
            inner = shlex.split(tokens[2])
            if inner:
                return inner
        except ValueError:
            parts = tokens[2].split()
            if parts:
                return parts
    return tokens


def _extract_primary_target(tokens: list[str]) -> tuple[str, list[str]]:
    idx = 0
    n = len(tokens)
    while idx < n:
        base = Path(tokens[idx]).name
        if base in _WRAPPER_EXECUTABLES:
            idx += 1
            while idx < n and tokens[idx].startswith("-"):
                if "=" not in tokens[idx] and idx + 1 < n and not tokens[idx + 1].startswith("-"):
                    idx += 2
                else:
                    idx += 1
            if idx < n and tokens[idx] in _WRAPPER_SUBCOMMANDS:
                idx += 1
            continue
        if _PYTHON_EXECUTABLES.match(base):
            idx += 1
            while idx < n:
                tok = tokens[idx]
                if tok in _PYTHON_NO_ARG_FLAGS:
                    idx += 1
                    continue
                if tok == "-m" and idx + 1 < n:
                    return f"m:{tokens[idx + 1]}", tokens[idx + 2 :]
                if tok == "-c" and idx + 1 < n:
                    digest = hashlib.sha256(tokens[idx + 1].encode("utf-8")).hexdigest()[:10]
                    return f"c:{digest}", tokens[idx + 2 :]
                if tok.startswith("-"):
                    idx += 1
                    continue
                return Path(tok).name, tokens[idx + 1 :]
            return base, []
        return Path(tokens[idx]).name, tokens[idx + 1 :]
    return "empty", []


def _extract_stable_subcommands(rest: list[str]) -> list[str]:
    stable: list[str] = []
    idx = 0
    n = len(rest)
    while idx < n:
        tok = rest[idx]
        if tok.startswith("-"):
            if "=" in tok:
                idx += 1
                continue
            if idx + 1 < n and not rest[idx + 1].startswith("-"):
                idx += 2
            else:
                idx += 1
            continue
        if _is_numeric_token(tok):
            idx += 1
            continue
        if "/" in tok or "\\" in tok or Path(tok).suffix in _SCRIPT_EXTENSIONS:
            idx += 1
            continue
        stable.append(tok)
        if len(stable) >= 2:
            break
        idx += 1
    return stable


def compute_workload_signature(spec: JobSpec) -> str:
    custom_key = spec.extra.get("workload_key")
    if isinstance(custom_key, str) and custom_key.strip():
        return custom_key.strip()
    if not spec.entry:
        return "empty"
    tokens = _unwrap_shell_command([t for t in spec.entry if t])
    if not tokens:
        return "empty"
    primary, rest = _extract_primary_target(tokens)
    subcommands = _extract_stable_subcommands(rest)
    raw_sig = ":".join([primary, *subcommands]) if subcommands else primary
    if len(raw_sig) > 64:
        digest = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:12]
        return f"{raw_sig[:48]}:{digest}"
    return raw_sig


@dataclass
class WorkloadTelemetryStats:
    workload_sig: str
    sample_count: int
    gpu_sample_count: int
    avg_gpu_util: float | None
    max_vram_peak_gb: float | None
    p75_elapsed_sec: float | None


@dataclass
class TelemetryAdvice:
    workload_sig: str
    sample_count: int
    idle_gpu_detected: bool = False
    recommended_gpu: str | None = None
    recommended_min_vram_gb: int | None = None
    calibrated_est_minutes: int | None = None
    warnings: list[str] = field(default_factory=list)
    applied_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def summarize_workload_history(
    workload_sig: str,
    history: list[dict[str, Any]],
) -> WorkloadTelemetryStats:
    gpu_utils = [
        float(entry["gpu_util_avg"])
        for entry in history
        if entry.get("gpu_util_avg") is not None
    ]
    vram_peaks = [
        float(entry["vram_peak_gb"])
        for entry in history
        if entry.get("vram_peak_gb") is not None
    ]
    elapsed_vals = sorted(
        float(entry["elapsed_sec"])
        for entry in history
        if entry.get("elapsed_sec") is not None and float(entry["elapsed_sec"]) > 0
    )
    gpu_sample_count = sum(
        1
        for entry in history
        if entry.get("gpu_util_avg") is not None or entry.get("vram_peak_gb") is not None
    )
    avg_gpu_util = (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else None
    max_vram_peak_gb = max(vram_peaks) if vram_peaks else None
    p75_elapsed_sec = _percentile(elapsed_vals, 0.75)
    return WorkloadTelemetryStats(
        workload_sig=workload_sig,
        sample_count=len(history),
        gpu_sample_count=gpu_sample_count,
        avg_gpu_util=avg_gpu_util,
        max_vram_peak_gb=max_vram_peak_gb,
        p75_elapsed_sec=p75_elapsed_sec,
    )


def advise_from_history(
    spec: JobSpec,
    history: list[dict[str, Any]],
    *,
    min_samples: int = 2,
    idle_gpu_threshold_pct: float = 5.0,
    vram_headroom: float = 1.25,
) -> TelemetryAdvice:
    workload_sig = compute_workload_signature(spec)
    stats = summarize_workload_history(workload_sig, history)
    advice = TelemetryAdvice(
        workload_sig=workload_sig,
        sample_count=stats.sample_count,
    )

    is_unpinned_gpu = spec.resources.gpu in (None, "none")
    auto_tune = spec.extra.get("auto_tune") is True

    if (
        stats.gpu_sample_count >= min_samples
        and stats.avg_gpu_util is not None
        and stats.avg_gpu_util < idle_gpu_threshold_pct
    ):
        advice.idle_gpu_detected = True
        advice.warnings.append(
            f"low GPU utilization ({stats.avg_gpu_util:.1f}% across {stats.gpu_sample_count} runs); "
            "consider routing to CPU"
        )
        auto_downgrade = spec.extra.get("auto_downgrade_idle_gpu", True)
        if auto_downgrade and ((is_unpinned_gpu and spec.resources.min_vram_gb > 0) or auto_tune):
            advice.recommended_gpu = "none"
            advice.recommended_min_vram_gb = 0
            advice.applied_overrides["gpu"] = "none"
            advice.applied_overrides["min_vram_gb"] = 0

    if (
        advice.recommended_gpu != "none"
        and stats.max_vram_peak_gb is not None
        and stats.gpu_sample_count >= min_samples
    ):
        calibrated_vram = max(1, math.ceil(stats.max_vram_peak_gb * vram_headroom))
        if (
            spec.resources.min_vram_gb > 0
            and calibrated_vram < spec.resources.min_vram_gb
            and (is_unpinned_gpu or auto_tune)
        ):
            advice.recommended_min_vram_gb = calibrated_vram
            advice.applied_overrides["min_vram_gb"] = calibrated_vram

    if (
        stats.sample_count >= min_samples
        and stats.p75_elapsed_sec is not None
        and stats.p75_elapsed_sec > 0
    ):
        advice.calibrated_est_minutes = max(1, math.ceil(stats.p75_elapsed_sec / 60.0))

    return advice


def check_low_pool_alerts(
    pools: list[Pool],
    threshold_ratio: float = 0.15,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    for pool in pools:
        if pool.unit == "none":
            continue
        effective_granted = pool.effective_granted
        if effective_granted <= 0:
            continue
        remaining = pool.remaining
        ratio = remaining / effective_granted
        if ratio < threshold_ratio:
            alerts.append(
                {
                    "pool": pool.name,
                    "provider": pool.provider,
                    "unit": pool.unit,
                    "remaining": round(remaining, 4),
                    "effective_granted": round(effective_granted, 4),
                    "remaining_ratio": round(ratio, 4),
                    "threshold_ratio": threshold_ratio,
                }
            )
    return alerts


class WebhookNotifier:
    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        timeout_sec: float = 5.0,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        raw_url = webhook_url if webhook_url is not None else os.environ.get("GPUPIE_WEBHOOK_URL")
        self.webhook_url = raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else None
        self.timeout_sec = timeout_sec
        self._opener = opener or urllib.request.urlopen

    def build_payload(
        self,
        event: str,
        text: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url_lower = (self.webhook_url or "").lower()
        if "feishu" in url_lower or "larksuite" in url_lower:
            return {
                "msg_type": "text",
                "content": {"text": text},
            }
        return {
            "event": event,
            "text": text,
            "data": data or {},
        }

    def notify(
        self,
        event: str,
        text: str,
        data: dict[str, Any] | None = None,
    ) -> bool:
        if not self.webhook_url:
            return False
        payload = self.build_payload(event, text, data)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            resp = self._opener(req, timeout=self.timeout_sec)
            if hasattr(resp, "__enter__"):
                with resp:
                    status = getattr(resp, "status", 200)
                    return 200 <= int(status) < 300
            status = getattr(resp, "status", 200)
            return 200 <= int(status) < 300
        except Exception:
            return False
