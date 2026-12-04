from __future__ import annotations

import copy
import itertools
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from gpupie.models import FailureClass, JobSpec, RunResult
from gpupie.runner import JobRunner

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_ENV_KEY_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_]")
_DEFAULT_METRIC_KEYS = ("metric", "score", "sharpe")


class SafeDict(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


class SweepSpec(BaseModel):
    sweep_id: str = Field(default_factory=lambda: f"sweep-{uuid4().hex[:12]}")
    name: str = ""
    base_spec: JobSpec
    matrix: dict[str, list[Any]] = Field(default_factory=dict)
    variants: list[dict[str, Any]] = Field(default_factory=list)
    max_concurrency: int = 8
    fail_fast: bool = False
    slot_wait_timeout_sec: float = 300.0
    slot_poll_interval_sec: float = 0.5
    metric_regex: str | None = None
    metric_key: str | None = None


class SweepItemResult(BaseModel):
    index: int
    variant: dict[str, Any]
    job_id: str
    status: str
    provider: str | None = None
    sku: str | None = None
    elapsed_sec: float = 0.0
    cost_units: float = 0.0
    gpu_util_avg: float | None = None
    vram_peak_gb: float | None = None
    metric: float | None = None
    outputs_uri: str | None = None
    error: str | None = None


class SweepResult(BaseModel):
    sweep_id: str
    name: str
    total: int
    succeeded: int
    failed: int
    elapsed_sec: float
    total_cost_by_pool: dict[str, float]
    items: list[SweepItemResult]


def expand_variants(
    matrix: dict[str, list[Any]],
    variants: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    matrix_combos: list[dict[str, Any]] = []
    if matrix:
        keys = sorted(matrix.keys())
        value_lists = [matrix[k] for k in keys]
        for combo in itertools.product(*value_lists):
            matrix_combos.append(dict(zip(keys, combo)))

    if variants and matrix:
        combined: list[dict[str, Any]] = []
        for base_variant in variants:
            for matrix_variant in matrix_combos:
                merged = dict(base_variant)
                merged.update(matrix_variant)
                combined.append(merged)
        return combined

    if variants:
        return [dict(v) for v in variants]

    if matrix:
        return matrix_combos

    return [{}]


def _interpolate_token(token: str, mapping: SafeDict) -> str:
    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in mapping:
            return str(mapping[key])
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_replace, token)


def materialize_job_spec(
    base_spec: JobSpec,
    variant: dict[str, Any],
    sweep_id: str,
    index: int,
) -> JobSpec:
    mapping = SafeDict(variant)
    new_entry = [_interpolate_token(token, mapping) for token in base_spec.entry]

    extra = copy.deepcopy(base_spec.extra)
    raw_env = extra.get("env")
    env: dict[str, str] = {}
    if isinstance(raw_env, dict):
        for k, v in raw_env.items():
            env[str(k)] = str(v)

    env["SWEEP_ID"] = sweep_id
    env["SWEEP_INDEX"] = str(index)
    for key, value in sorted(variant.items()):
        sanitized = _ENV_KEY_SANITIZE_RE.sub("_", str(key)).upper()
        env[f"SWEEP_PARAM_{sanitized}"] = str(value)

    extra["env"] = env
    extra["sweep_id"] = sweep_id
    extra["sweep_variant"] = copy.deepcopy(variant)

    outputs_dest = base_spec.outputs_dest
    if outputs_dest:
        outputs_dest = str(Path(outputs_dest) / f"item-{index:04d}")

    return base_spec.model_copy(
        deep=True,
        update={
            "job_id": f"job-{uuid4().hex[:12]}",
            "entry": new_entry,
            "outputs_dest": outputs_dest,
            "extra": extra,
        },
    )


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_metric(
    result: RunResult,
    metric_regex: str | None,
    metric_key: str | None,
) -> float | None:
    if result.outputs_uri:
        metrics_path = Path(result.outputs_uri) / "metrics.json"
        if metrics_path.is_file():
            try:
                payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if isinstance(payload, dict):
                candidate_keys = (metric_key,) if metric_key else _DEFAULT_METRIC_KEYS
                for key in candidate_keys:
                    if key and key in payload:
                        parsed = _to_float(payload[key])
                        if parsed is not None:
                            return parsed

    if metric_regex and result.log_tail:
        try:
            matches = list(re.finditer(metric_regex, result.log_tail))
        except re.error:
            return None
        for match in reversed(matches):
            raw = match.group(1) if match.lastindex else match.group(0)
            parsed = _to_float(raw)
            if parsed is not None:
                return parsed

    return None


class SweepRunner:
    def __init__(self, runner: JobRunner) -> None:
        self.runner = runner

    def _run_variant(
        self,
        spec: SweepSpec,
        index: int,
        variant: dict[str, Any],
        stop_event: threading.Event,
    ) -> tuple[SweepItemResult, dict[str, float]]:
        if spec.fail_fast and stop_event.is_set():
            return (
                SweepItemResult(
                    index=index,
                    variant=dict(variant),
                    job_id="",
                    status="cancelled",
                    error="fail_fast",
                ),
                {},
            )

        deadline = time.monotonic() + max(0.0, spec.slot_wait_timeout_sec)
        run_result: RunResult | None = None

        while True:
            if spec.fail_fast and stop_event.is_set():
                return (
                    SweepItemResult(
                        index=index,
                        variant=dict(variant),
                        job_id="",
                        status="cancelled",
                        error="fail_fast",
                    ),
                    {},
                )

            item_spec = materialize_job_spec(spec.base_spec, variant, spec.sweep_id, index)
            run_result = self.runner.run(item_spec)

            is_capacity_failure = (
                run_result.status == "failed" and run_result.failure == FailureClass.CAPACITY
            )
            if is_capacity_failure and time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                wait_sec = min(max(0.01, spec.slot_poll_interval_sec), remaining)
                if spec.fail_fast:
                    stop_event.wait(timeout=wait_sec)
                else:
                    time.sleep(wait_sec)
                continue
            break

        assert run_result is not None
        if run_result.status != "ok" and spec.fail_fast:
            stop_event.set()

        last_attempt = run_result.attempts[-1] if run_result.attempts else None
        elapsed_sec = sum(a.elapsed_sec for a in run_result.attempts)
        cost_units = (
            sum(run_result.metered.values())
            if run_result.metered
            else sum(a.cost_units for a in run_result.attempts)
        )
        metric = (
            extract_metric(run_result, spec.metric_regex, spec.metric_key)
            if run_result.status == "ok"
            else None
        )
        error: str | None = None
        if run_result.status != "ok":
            error = run_result.failure.value if run_result.failure else run_result.status

        item = SweepItemResult(
            index=index,
            variant=dict(variant),
            job_id=run_result.job_id,
            status=run_result.status,
            provider=last_attempt.provider if last_attempt else None,
            sku=last_attempt.sku if last_attempt else None,
            elapsed_sec=elapsed_sec,
            cost_units=cost_units,
            gpu_util_avg=last_attempt.gpu_util_avg if last_attempt else None,
            vram_peak_gb=last_attempt.vram_peak_gb if last_attempt else None,
            metric=metric,
            outputs_uri=run_result.outputs_uri,
            error=error,
        )
        return item, dict(run_result.metered)

    def run(self, spec: SweepSpec) -> SweepResult:
        started = time.monotonic()
        variants = expand_variants(spec.matrix, spec.variants)
        stop_event = threading.Event()
        max_workers = max(1, spec.max_concurrency)
        spec_json = spec.model_dump_json()

        items: list[SweepItemResult] = []
        total_cost_by_pool: dict[str, float] = {}
        progress_lock = threading.Lock()
        ledger = getattr(self.runner, "ledger", None)

        def _build_snapshot(elapsed: float) -> SweepResult:
            ordered = sorted(items, key=lambda i: i.index)
            succeeded = sum(1 for item in ordered if item.status == "ok")
            failed = sum(1 for item in ordered if item.status != "ok")
            return SweepResult(
                sweep_id=spec.sweep_id,
                name=spec.name,
                total=len(variants),
                succeeded=succeeded,
                failed=failed,
                elapsed_sec=round(max(0.0, elapsed), 3),
                total_cost_by_pool=dict(total_cost_by_pool),
                items=ordered,
            )

        def _persist(status: str) -> SweepResult:
            snapshot = _build_snapshot(time.monotonic() - started)
            if ledger is not None:
                ledger.upsert_sweep(
                    sweep_id=spec.sweep_id,
                    name=spec.name,
                    status=status,
                    total=snapshot.total,
                    succeeded=snapshot.succeeded,
                    failed=snapshot.failed,
                    spec_json=spec_json,
                    result_json=snapshot.model_dump_json(),
                )
            return snapshot

        _persist("running")

        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gpupie-sweep") as pool:
            futures = [
                pool.submit(self._run_variant, spec, idx, variant, stop_event)
                for idx, variant in enumerate(variants)
            ]
            for fut in as_completed(futures):
                item, metered = fut.result()
                with progress_lock:
                    items.append(item)
                    for pool_name, units in metered.items():
                        total_cost_by_pool[pool_name] = total_cost_by_pool.get(pool_name, 0.0) + float(units)
                    _persist("running")

        with progress_lock:
            final_failed = sum(1 for item in items if item.status != "ok")
            final_status = "ok" if final_failed == 0 else "failed"
            return _persist(final_status)


def _format_variant(variant: dict[str, Any]) -> str:
    if not variant:
        return "-"
    return ",".join(f"{k}={variant[k]}" for k in sorted(variant.keys()))


def format_sweep_table(result: SweepResult) -> str:
    headers = ("#", "variant", "status", "provider/sku", "elapsed", "gpu%", "metric", "cost")
    rows: list[tuple[str, ...]] = []
    for item in result.items:
        provider_sku = (
            f"{item.provider}/{item.sku}"
            if item.provider and item.sku
            else (item.provider or "-")
        )
        elapsed_str = f"{item.elapsed_sec:.2f}s"
        gpu_str = f"{item.gpu_util_avg:.1f}%" if item.gpu_util_avg is not None else "-"
        metric_str = f"{item.metric:.4g}" if item.metric is not None else "-"
        cost_str = f"{item.cost_units:.4f}"
        rows.append(
            (
                str(item.index),
                _format_variant(item.variant),
                item.status,
                provider_sku,
                elapsed_str,
                gpu_str,
                metric_str,
                cost_str,
            )
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(values: tuple[str, ...]) -> str:
        return "  ".join(val.ljust(widths[i]) for i, val in enumerate(values))

    lines = [
        _fmt_row(headers),
        "  ".join("-" * w for w in widths),
        *(_fmt_row(r) for r in rows),
    ]
    return "\n".join(lines)
