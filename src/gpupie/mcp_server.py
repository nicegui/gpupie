from __future__ import annotations

from pathlib import Path
from typing import Any

from gpupie.models import JobSpec, ResourceReq
from gpupie.runtime import Runtime, build_runtime
from gpupie.sweep import SweepRunner, SweepSpec

try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:
    from mcp.server.fastmcp import FastMCP


class GpupieMCPTools:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime

    def _parse_spec(self, spec: dict[str, Any]) -> JobSpec:
        return JobSpec.model_validate(spec)

    def gpu_submit(self, spec: dict[str, Any]) -> dict[str, Any]:
        job_spec = self._parse_spec(spec)
        job_id, plan = self.runtime.runner.submit_async(job_spec)
        return {
            "job_id": job_id,
            "plan": plan.model_dump(mode="json"),
        }

    def gpu_status(self, job_id: str) -> dict[str, Any]:
        return self.runtime.runner.status_payload(job_id)

    def gpu_wait(self, job_id: str, max_sec: float = 120.0) -> dict[str, Any]:
        capped = max(0.0, min(float(max_sec), 120.0))
        payload = self.runtime.runner.wait(job_id, max_sec=capped)
        payload["waited_cap_sec"] = capped
        return payload

    def gpu_logs(self, job_id: str, tail: int = 200) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "tail": tail,
            "logs": self.runtime.runner.logs(job_id, tail=tail),
        }

    def gpu_cancel(self, job_id: str) -> dict[str, Any]:
        cancelled = self.runtime.runner.cancel(job_id)
        return {"job_id": job_id, "cancelled": cancelled}

    def gpu_artifacts(self, job_id: str) -> dict[str, Any]:
        return self.runtime.runner.artifacts(job_id)

    def gpu_quota(self) -> dict[str, Any]:
        state = self.runtime.ledger.get_quota_state(slot_limits=self.runtime.router.slot_limits())
        return {
            "pools": {
                name: {
                    **pool.model_dump(mode="json"),
                    "effective_granted": pool.effective_granted,
                    "used_effective": pool.used_effective,
                    "remaining": None if pool.unit == "none" else pool.remaining,
                }
                for name, pool in state.pools.items()
            },
            "slots": {name: slot.model_dump(mode="json") for name, slot in state.slots.items()},
            "cooldowns": {
                f"{provider}:{sku}": cd.model_dump(mode="json")
                for (provider, sku), cd in state.cooldowns.items()
            },
            "circuit_broken": sorted(state.circuit_broken),
        }

    def gpu_explain(self, spec: dict[str, Any]) -> dict[str, Any]:
        job_spec = self._parse_spec(spec)
        plan = self.runtime.router.explain(job_spec)
        return plan.model_dump(mode="json")

    def gpu_sweep(self, sweep_spec: dict[str, Any]) -> dict[str, Any]:
        parsed = SweepSpec.model_validate(sweep_spec)
        result = SweepRunner(self.runtime.runner).run(parsed)
        return result.model_dump(mode="json")

    def gpu_spend(
        self,
        provider: str | None = None,
        pool: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> dict[str, Any]:
        summary = self.runtime.ledger.summarize_spend(
            provider=provider,
            providers=self.runtime.router.resolve_provider_names(provider),
            pool=pool,
            since=since,
            until=until,
        )
        return summary.model_dump(mode="json")


def create_mcp_server(runtime: Runtime | None = None) -> tuple[FastMCP, GpupieMCPTools]:
    rt = runtime or build_runtime()
    tools = GpupieMCPTools(rt)
    server = FastMCP(name="gpupie")

    @server.tool()
    def gpu_submit(spec: dict[str, Any]) -> dict[str, Any]:
        return tools.gpu_submit(spec)

    @server.tool()
    def gpu_status(job_id: str) -> dict[str, Any]:
        return tools.gpu_status(job_id)

    @server.tool()
    def gpu_wait(job_id: str, max_sec: float = 120.0) -> dict[str, Any]:
        return tools.gpu_wait(job_id, max_sec=max_sec)

    @server.tool()
    def gpu_logs(job_id: str, tail: int = 200) -> dict[str, Any]:
        return tools.gpu_logs(job_id, tail=tail)

    @server.tool()
    def gpu_cancel(job_id: str) -> dict[str, Any]:
        return tools.gpu_cancel(job_id)

    @server.tool()
    def gpu_artifacts(job_id: str) -> dict[str, Any]:
        return tools.gpu_artifacts(job_id)

    @server.tool()
    def gpu_quota() -> dict[str, Any]:
        return tools.gpu_quota()

    @server.tool()
    def gpu_explain(spec: dict[str, Any]) -> dict[str, Any]:
        return tools.gpu_explain(spec)

    @server.tool()
    def gpu_sweep(sweep_spec: dict[str, Any]) -> dict[str, Any]:
        return tools.gpu_sweep(sweep_spec)

    @server.tool()
    def gpu_spend(
        provider: str | None = None,
        pool: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> dict[str, Any]:
        return tools.gpu_spend(provider=provider, pool=pool, since=since, until=until)

    return server, tools


def run_mcp_server(
    db_path: str | Path | None = None,
    pools_yaml: str | Path | None = None,
) -> None:
    rt = build_runtime(db_path=db_path, pools_yaml=pools_yaml)
    server, _ = create_mcp_server(rt)
    server.run(transport="stdio")


def make_simple_spec(entry: list[str], min_vram_gb: int = 0) -> dict[str, Any]:
    return JobSpec(entry=entry, resources=ResourceReq(min_vram_gb=min_vram_gb)).model_dump(mode="json")
