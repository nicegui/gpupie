from __future__ import annotations

import json
import shlex
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from pydantic import ValidationError

from gpupie.models import CodeRef, JobSpec, ResourceReq, utc_now
from gpupie.router import compute_shadow_rate
from gpupie.runner import QueueScheduler
from gpupie.runtime import Runtime
from gpupie.smoke import run_provider_smoke

_DASHBOARD_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


def _parse_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        tokens = [item.strip() for chunk in value.split(",") for item in chunk.split()]
        return [item for item in tokens if item]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    raise ValueError("expected a string or list of strings")


def _parse_entry(value: Any, *, require_entry: bool) -> list[str]:
    if value is None:
        if require_entry:
            raise ValueError("entry command is required")
        return ["python", "-c", "pass"]
    if isinstance(value, str):
        parts = shlex.split(value.strip())
        if not parts:
            if require_entry:
                raise ValueError("entry command is required")
            return ["python", "-c", "pass"]
        return parts
    if isinstance(value, list):
        parts = [str(item) for item in value if str(item) != ""]
        if not parts:
            if require_entry:
                raise ValueError("entry command is required")
            return ["python", "-c", "pass"]
        return parts
    raise ValueError("entry must be a command string or list of arguments")


def _parse_optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    return int(value)


def _parse_optional_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def parse_job_spec_payload(payload: dict[str, Any], *, require_entry: bool = False) -> JobSpec:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")

    resources_raw = payload.get("resources") if isinstance(payload.get("resources"), dict) else {}
    gpu_val = payload.get("gpu", resources_raw.get("gpu"))
    if gpu_val in ("", "any"):
        gpu_val = None

    min_vram_raw = payload.get("min_vram_gb", resources_raw.get("min_vram_gb", 0))
    min_vram_gb = _parse_optional_int(min_vram_raw, 0) or 0
    cpu = _parse_optional_int(payload.get("cpu", resources_raw.get("cpu", 2)), 2) or 2
    mem_gb = _parse_optional_int(payload.get("mem_gb", resources_raw.get("mem_gb", 8)), 8) or 8
    gpus = _parse_optional_int(payload.get("gpus", resources_raw.get("gpus", 1)), 1) or 1

    code_raw = payload.get("code") if isinstance(payload.get("code"), dict) else {}
    cwd = str(payload.get("cwd") or code_raw.get("uri") or ".").strip() or "."

    allow_raw = payload.get("allow")
    allow_list = _parse_str_list(allow_raw)
    allow = allow_list if allow_list else None
    deny = _parse_str_list(payload.get("deny"))

    entry = _parse_entry(payload.get("entry"), require_entry=require_entry)
    max_minutes = _parse_optional_int(payload.get("max_minutes"), 60) or 60
    est_minutes = _parse_optional_int(payload.get("est_minutes"), None)
    max_cash_usd = _parse_optional_float(payload.get("max_cash_usd"), 0.0)

    spec_kwargs: dict[str, Any] = {
        "kind": str(payload.get("kind") or "batch"),
        "entry": entry,
        "code": CodeRef(uri=cwd),
        "resources": ResourceReq(
            gpu=gpu_val,
            min_vram_gb=min_vram_gb,
            cpu=cpu,
            mem_gb=mem_gb,
            gpus=gpus,
        ),
        "est_minutes": est_minutes,
        "max_minutes": max_minutes,
        "checkpointable": bool(payload.get("checkpointable", False)),
        "urgency": payload.get("urgency") or "batch",
        "trust_class": payload.get("trust_class") or "private",
        "allow": allow,
        "deny": deny,
        "max_cash_usd": max_cash_usd,
        "outputs_dest": payload.get("outputs_dest") or None,
    }
    if payload.get("job_id"):
        spec_kwargs["job_id"] = str(payload["job_id"])
    return JobSpec(**spec_kwargs)


def _serialize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    spec = row["spec"]
    result = row["result"]
    attempts = row.get("attempts") or []
    return {
        "job_id": row["job_id"],
        "state": row["state"].value,
        "spec": spec.model_dump(mode="json"),
        "result": result.model_dump(mode="json") if result is not None else None,
        "attempts": [a.model_dump(mode="json") for a in attempts],
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
    }


def build_overview_payload(runtime: Runtime, job_limit: int = 50) -> dict[str, Any]:
    now = utc_now()
    state = runtime.ledger.get_quota_state(slot_limits=runtime.router.slot_limits(), now=now)
    pools_payload: dict[str, Any] = {}
    for name, pool in state.pools.items():
        shadow_rate, shadow_reason = compute_shadow_rate(pool, now)
        pools_payload[name] = {
            **pool.model_dump(mode="json"),
            "effective_granted": pool.effective_granted,
            "used_effective": pool.used_effective,
            "remaining": None if pool.unit == "none" else pool.remaining,
            "shadow_rate": shadow_rate,
            "shadow_reason": shadow_reason,
        }

    quota = {
        "pools": pools_payload,
        "slots": {name: slot.model_dump(mode="json") for name, slot in state.slots.items()},
        "cooldowns": {
            f"{provider}:{sku}": cd.model_dump(mode="json")
            for (provider, sku), cd in state.cooldowns.items()
        },
        "circuit_broken": sorted(state.circuit_broken),
    }
    providers = [provider.capabilities().model_dump(mode="json") for provider in runtime.providers]
    jobs = [_serialize_job_row(row) for row in runtime.ledger.list_jobs(limit=job_limit)]
    sweeps = runtime.ledger.list_sweeps(limit=20)
    return {
        "generated_at": now.isoformat(),
        "quota": quota,
        "providers": providers,
        "jobs": jobs,
        "sweeps": sweeps,
    }


def build_job_detail_payload(runtime: Runtime, job_id: str) -> dict[str, Any] | None:
    job = runtime.ledger.get_job(job_id)
    if job is None:
        return None
    attempts = runtime.ledger.get_attempts(job_id)
    log_tail = runtime.runner.logs(job_id, tail=200)
    artifacts_info = runtime.runner.artifacts(job_id)
    payload = _serialize_job_row({**job, "attempts": attempts})
    payload["log_tail"] = log_tail
    payload["artifacts"] = artifacts_info.get("artifacts", [])
    payload["outputs_uri"] = artifacts_info.get("outputs_uri")
    payload["committed"] = bool(artifacts_info.get("committed", False))
    return payload


def reap_all_providers(runtime: Runtime) -> dict[str, Any]:
    reaped_slots = runtime.runner.reap_stale_slots()
    reaped: dict[str, list[str]] = {}
    errors: dict[str, str] = {}
    active_slots = runtime.runner.ledger.get_quota_state().slots
    from .scheduler import reap_provider_orphans

    for provider in runtime.providers:
        slot = active_slots.get(provider.name)
        slot_active = slot is not None and slot.active > 0
        if slot_active:
            reaped[provider.name] = []
            continue
        try:
            res = reap_provider_orphans(provider, slot_active=slot_active)
            reaped[provider.name] = res if res is not None else []
        except Exception as exc:
            reaped[provider.name] = []
            errors[provider.name] = str(exc)
    return {"reaped_slots": reaped_slots, "reaped": reaped, "errors": errors}


class GpupieHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: Runtime,
        *,
        enable_scheduler: bool = True,
    ) -> None:
        self.runtime = runtime
        self.scheduler: QueueScheduler | None = QueueScheduler(runtime.runner) if enable_scheduler else None
        super().__init__(server_address, GpupieRequestHandler)

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        if self.scheduler is not None:
            self.scheduler.start()
        try:
            super().serve_forever(poll_interval=poll_interval)
        finally:
            if self.scheduler is not None:
                self.scheduler.stop()

    def server_close(self) -> None:
        if self.scheduler is not None:
            self.scheduler.stop()
        super().server_close()


class GpupieRequestHandler(BaseHTTPRequestHandler):
    server: GpupieHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path
        try:
            if path in ("/", "/index.html"):
                html = _DASHBOARD_PATH.read_bytes()
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html)
                return

            if path == "/api/overview":
                self._send_json(HTTPStatus.OK, build_overview_payload(self.server.runtime))
                return

            if path == "/api/spend":
                qs = parse_qs(parsed_url.query)
                provider_arg = (qs.get("provider") or [None])[0]
                pool_arg = (qs.get("pool") or [None])[0]
                since_arg = (qs.get("since") or [None])[0]
                until_arg = (qs.get("until") or [None])[0]
                try:
                    summary = self.server.runtime.ledger.summarize_spend(
                        provider=provider_arg,
                        providers=self.server.runtime.router.resolve_provider_names(provider_arg),
                        pool=pool_arg,
                        since=since_arg,
                        until=until_arg,
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, summary.model_dump(mode="json"))
                return

            if path == "/api/sweeps":
                sweeps = self.server.runtime.ledger.list_sweeps(limit=50)
                self._send_json(HTTPStatus.OK, {"sweeps": sweeps})
                return

            if path.startswith("/api/sweeps/"):
                rest = path[len("/api/sweeps/"):]
                if rest and "/" not in rest:
                    sweep_id = unquote(rest)
                    sweep = self.server.runtime.ledger.get_sweep(sweep_id)
                    if sweep is None:
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"error": "sweep not found", "sweep_id": sweep_id},
                        )
                        return
                    self._send_json(HTTPStatus.OK, sweep)
                    return

            if path.startswith("/api/jobs/"):
                rest = path[len("/api/jobs/"):]
                if rest and "/" not in rest:
                    job_id = unquote(rest)
                    detail = build_job_detail_payload(self.server.runtime, job_id)
                    if detail is None:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "job not found", "job_id": job_id})
                        return
                    self._send_json(HTTPStatus.OK, detail)
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found", "path": path})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/explain":
                body = self._read_json_body()
                spec = parse_job_spec_payload(body, require_entry=False)
                plan = self.server.runtime.router.explain(spec)
                self._send_json(HTTPStatus.OK, plan.model_dump(mode="json"))
                return

            if path == "/api/submit":
                body = self._read_json_body()
                spec = parse_job_spec_payload(body, require_entry=True)
                job_id, plan = self.server.runtime.runner.submit_async(spec)
                self._send_json(
                    HTTPStatus.ACCEPTED,
                    {
                        "job_id": job_id,
                        "plan": plan.model_dump(mode="json"),
                    },
                )
                return

            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                inner = path[len("/api/jobs/"):-len("/cancel")]
                if inner and "/" not in inner:
                    job_id = unquote(inner)
                    cancelled = self.server.runtime.runner.cancel(job_id)
                    self._send_json(HTTPStatus.OK, {"job_id": job_id, "cancelled": cancelled})
                    return

            if path == "/api/reap":
                self._send_json(HTTPStatus.OK, reap_all_providers(self.server.runtime))
                return

            if path == "/api/smoke":
                body = self._read_json_body()
                providers_raw = body.get("providers")
                provider_names = _parse_str_list(providers_raw) if providers_raw is not None else None
                if provider_names == []:
                    provider_names = None
                live = bool(body.get("live", False))
                results = run_provider_smoke(self.server.runtime, provider_names=provider_names, live=live)
                self._send_json(
                    HTTPStatus.OK,
                    {"results": [item.model_dump(mode="json") for item in results]},
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found", "path": path})
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def create_server(
    runtime: Runtime,
    host: str = "127.0.0.1",
    port: int = 7865,
    *,
    enable_scheduler: bool = True,
) -> GpupieHTTPServer:
    return GpupieHTTPServer((host, port), runtime=runtime, enable_scheduler=enable_scheduler)
