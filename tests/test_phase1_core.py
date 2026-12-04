from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from gpupie.cli import _load_spec_from_args, build_parser
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    Handle,
    JobSpec,
    Lease,
    Pool,
    ProviderCaps,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)
from gpupie.router import Router
from gpupie.runner import JobRunner
from gpupie.runtime import build_runtime


class LeaseCapableMockProvider:
    def __init__(
        self,
        caps: ProviderCaps,
        *,
        outcomes: list[AttemptStatus] | None = None,
        use_colab_style_handle: bool = False,
        fail_fetch: bool = False,
        on_fetch: Any = None,
    ) -> None:
        self.name = caps.provider
        self._caps = caps
        self._outcomes = list(outcomes or [AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=1.0)])
        self._use_colab_style_handle = use_colab_style_handle
        self._fail_fetch = fail_fetch
        self._on_fetch = on_fetch
        self.received_leases: list[Lease | None] = []
        self.registered_leases: list[Lease] = []
        self.released_lease_ids: list[str] = []
        self.launch_count = 0

    def capabilities(self) -> ProviderCaps:
        return self._caps

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Reject(provider=self.name, reason=RejectReason.UNSUPPORTED)

    def register_lease(self, lease: Lease) -> None:
        self.registered_leases.append(lease)

    def release_lease(self, runtime_or_lease_id: str) -> None:
        self.released_lease_ids.append(runtime_or_lease_id)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.launch_count += 1
        self.received_leases.append(lease)
        sku = str(spec.extra.get("_sku", self._caps.skus[0].sku))
        pool = str(spec.extra.get("_pool", self._caps.skus[0].pool))
        attempt = int(spec.extra.get("_attempt", 1))
        runtime_name = (
            str(lease.extra.get("runtime_name") or lease.lease_id)
            if lease is not None
            else f"projects/p/runtimes/rt-{self.launch_count}"
        )
        session_name = (
            str(lease.extra.get("session_name"))
            if lease is not None and lease.extra.get("session_name")
            else f"{runtime_name}/sessions/s-{self.launch_count}"
        )
        if self._use_colab_style_handle:
            extra: dict[str, Any] = {
                "runtime_name": runtime_name,
                "session_name": session_name,
                "reused_lease": lease is not None,
                "lease_id": lease.lease_id if lease is not None else None,
            }
        else:
            reusable = Lease(
                lease_id=lease.lease_id if lease is not None else f"lease-{self.launch_count}",
                provider=self.name,
                sku=sku,
                env_hash=spec.env.env_hash,
                expires_at=utc_now() + timedelta(minutes=30),
                extra={"runtime_name": runtime_name, "session_name": session_name},
            )
            extra = {"lease": reusable}
        return Handle(
            provider=self.name,
            sku=sku,
            pool=pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=runtime_name,
            started_at=utc_now(),
            extra=extra,
        )

    def poll(self, h: Handle) -> AttemptStatus:
        if len(self._outcomes) > 1:
            return self._outcomes.pop(0)
        return self._outcomes[0]

    def logs(self, h: Handle, tail: int = 200) -> str:
        return "mock-log"

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        if self._on_fetch is not None:
            self._on_fetch(h, dest)
        if self._fail_fetch:
            raise RuntimeError("artifact download failed")
        dest_dir = Path(dest)
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "out.txt").write_text("ok", encoding="utf-8")
        return ["out.txt"]

    def cancel(self, h: Handle) -> None:
        return None

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


def test_gpu_types_support_mps_and_a10g_and_all_standard_types() -> None:
    for gpu in ("none", "mps", "t4", "l4", "a10", "a10g", "l40s", "a100-40", "a100-80", "h100"):
        req = ResourceReq(gpu=gpu)
        assert req.gpu == gpu


def test_pools_yaml_slots_override_wired_through_runtime_router_and_runner(tmp_path: Path) -> None:
    pools_file = tmp_path / "pools.yaml"
    pools_file.write_text(
        """
pools:
  - name: local-default
    provider: local
    unit: none
    granted: 0.0
  - name: modal-free
    provider: modal
    unit: usd
    granted: 30.0
slots:
  local: 5
  modal: 7
  colab: 3
  kaggle: 4
  hf_jobs: 6
""".strip(),
        encoding="utf-8",
    )

    rt = build_runtime(
        db_path=tmp_path / "slots.db",
        pools_yaml=pools_file,
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )

    assert rt.ledger.slot_overrides == {
        "local": 5,
        "modal": 7,
        "colab": 3,
        "kaggle": 4,
        "hf_jobs": 6,
    }
    limits = rt.router.slot_limits()
    assert limits["local"] == 5
    assert limits["modal"] == 7
    assert limits["colab"] == 3
    assert limits["kaggle"] == 4
    assert limits["hf_jobs"] == 6

    local_provider = rt.router.get_provider("local")
    assert local_provider is not None
    assert local_provider.capabilities().max_slots == 5

    custom_pools = tmp_path / "zero_slot.yaml"
    custom_pools.write_text(
        """
pools:
  - name: mock-pool
    provider: mock
    unit: none
    granted: 0.0
slots:
  mock: 1
""".strip(),
        encoding="utf-8",
    )
    mock = LeaseCapableMockProvider(
        ProviderCaps(
            provider="mock",
            max_slots=4,
            skus=[SkuSpec(sku="m1", pool="mock-pool", gpu="none", vram_gb=0)],
        )
    )
    rt2 = build_runtime(
        db_path=tmp_path / "slots2.db",
        pools_yaml=custom_pools,
        providers=[mock],
        outputs_root=tmp_path / "outputs2",
    )
    assert rt2.router.slot_limits()["mock"] == 1
    assert rt2.ledger.acquire_slot("mock", "existing-job", 1, "h0", limit=1) is True
    res = rt2.runner.run(JobSpec(entry=["echo", "hi"], allow=["mock"]))
    assert res.status == "failed"
    assert mock.launch_count == 0


def test_ledger_acquire_slot_concurrent_begin_immediate_respects_limit(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "concurrent.db")
    workers = 24
    limit = 3
    barrier = threading.Barrier(workers)

    def _try_acquire(idx: int) -> bool:
        barrier.wait()
        return ledger.acquire_slot("colab", f"job-{idx}", 1, f"h-{idx}", limit=limit)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_try_acquire, range(workers)))

    assert sum(1 for ok in results if ok) == limit
    state = ledger.get_quota_state(slot_limits={"colab": limit})
    assert state.slots["colab"].active == limit


def test_router_evaluates_cpu_cores_and_mem_gb(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "cpu_mem.db")
    ledger.upsert_pool(Pool(name="p", provider="prov", unit="none", granted=0.0))

    provider = LeaseCapableMockProvider(
        ProviderCaps(
            provider="prov",
            max_slots=2,
            skus=[
                SkuSpec(sku="small", pool="p", gpu="none", vram_gb=0, cpu_cores=4.0, mem_gb=16.0),
                SkuSpec(sku="big", pool="p", gpu="none", vram_gb=0, cpu_cores=16.0, mem_gb=64.0),
                SkuSpec(sku="unbounded", pool="p", gpu="none", vram_gb=0, cpu_cores=0.0, mem_gb=0.0),
            ],
        )
    )
    router = Router(providers=[provider], ledger=ledger)

    plan_cpu = router.explain(
        JobSpec(entry=["python", "a.py"], resources=ResourceReq(cpu=8, mem_gb=8))
    )
    assert any(r.sku == "small" and r.reason == RejectReason.INSUFFICIENT_CPU for r in plan_cpu.rejects)
    quoted_skus_cpu = {q.sku for q in plan_cpu.quotes}
    assert quoted_skus_cpu == {"big", "unbounded"}

    plan_mem = router.explain(
        JobSpec(entry=["python", "a.py"], resources=ResourceReq(cpu=2, mem_gb=32))
    )
    assert any(r.sku == "small" and r.reason == RejectReason.INSUFFICIENT_MEM for r in plan_mem.rejects)
    quoted_skus_mem = {q.sku for q in plan_mem.quotes}
    assert quoted_skus_mem == {"big", "unbounded"}


def test_runner_warm_lease_reuse_and_eviction_on_failure(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "lease.db")
    ledger.upsert_pool(Pool(name="colab-cu", provider="colab", unit="none", granted=0.0))

    provider = LeaseCapableMockProvider(
        ProviderCaps(
            provider="colab",
            max_slots=1,
            skus=[SkuSpec(sku="colab-l4", pool="colab-cu", gpu="l4", vram_gb=24)],
        ),
        outcomes=[
            AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=1.0),
            AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=1.0),
            AttemptStatus(state=AttemptState.FAILED, exit_code=1, elapsed_sec=0.5),
            AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=1.0),
        ],
        use_colab_style_handle=True,
    )
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    r1 = runner.run(JobSpec(job_id="j1", entry=["python", "1.py"], resources=ResourceReq(gpu="l4")))
    assert r1.status == "ok"
    assert provider.received_leases[0] is None
    assert len(runner.warm_leases()) == 1

    r2 = runner.run(JobSpec(job_id="j2", entry=["python", "2.py"], resources=ResourceReq(gpu="l4")))
    assert r2.status == "ok"
    assert provider.received_leases[1] is not None
    assert provider.received_leases[1].extra["runtime_name"] == "projects/p/runtimes/rt-1"
    assert provider.received_leases[1].extra["session_name"] == "projects/p/runtimes/rt-1/sessions/s-1"

    r3 = runner.run(JobSpec(job_id="j3", entry=["python", "3.py"], resources=ResourceReq(gpu="l4")))
    assert r3.status == "failed"
    assert provider.received_leases[2] is not None
    assert len(runner.warm_leases()) == 0
    assert "projects/p/runtimes/rt-1" in provider.released_lease_ids

    r4 = runner.run(JobSpec(job_id="j4", entry=["python", "4.py"], resources=ResourceReq(gpu="l4")))
    assert r4.status == "ok"
    assert provider.received_leases[3] is None


def test_runner_releases_slot_strictly_before_fetch_outputs(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "order.db")
    ledger.upsert_pool(Pool(name="p", provider="prov", unit="none", granted=0.0))

    events: list[str] = []
    orig_release = ledger.release_slot

    def _tracked_release(provider: str, job_id: str, attempt: int) -> None:
        events.append("release_slot")
        orig_release(provider, job_id, attempt)

    ledger.release_slot = _tracked_release  # type: ignore[method-assign]

    active_during_fetch: list[int] = []

    def _on_fetch(h: Handle, dest: StoreURI) -> None:
        events.append("fetch_outputs")
        state = ledger.get_quota_state(slot_limits={"prov": 1})
        active_during_fetch.append(state.slots["prov"].active)

    provider = LeaseCapableMockProvider(
        ProviderCaps(
            provider="prov",
            max_slots=1,
            skus=[SkuSpec(sku="s1", pool="p", gpu="none", vram_gb=0)],
        ),
        on_fetch=_on_fetch,
    )
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    res = runner.run(JobSpec(job_id="j-order", entry=["python", "a.py"]))
    assert res.status == "ok"
    assert events == ["release_slot", "fetch_outputs"]
    assert active_during_fetch == [0]
    assert res.outputs_uri is not None
    assert (Path(res.outputs_uri) / "COMMITTED").exists()

    failing_provider = LeaseCapableMockProvider(
        ProviderCaps(
            provider="prov",
            max_slots=1,
            skus=[SkuSpec(sku="s1", pool="p", gpu="none", vram_gb=0)],
        ),
        fail_fetch=True,
    )
    router_fail = Router(providers=[failing_provider], ledger=ledger)
    runner_fail = JobRunner(router=router_fail, ledger=ledger, outputs_root=tmp_path / "outputs2", max_attempts=1)
    res_fail = runner_fail.run(JobSpec(job_id="j-fail-fetch", entry=["python", "a.py"]))
    assert res_fail.status == "failed"
    assert len(res_fail.attempts) == 1
    assert res_fail.attempts[0].state == AttemptState.FAILED
    assert ledger.get_quota_state(slot_limits={"prov": 1}).slots["prov"].active == 0


def test_cli_cpu_mem_gb_and_gpus_flags() -> None:
    parser = build_parser()

    default_args = parser.parse_args(["explain", "--entry", "python train.py"])
    default_spec = _load_spec_from_args(default_args)
    assert default_spec.resources.cpu == 2
    assert default_spec.resources.mem_gb == 8
    assert default_spec.resources.gpus == 1

    custom_args = parser.parse_args(
        [
            "run",
            "--entry",
            "python train.py",
            "--gpu",
            "mps",
            "--cpu",
            "12",
            "--mem-gb",
            "48",
            "--gpus",
            "2",
        ]
    )
    custom_spec = _load_spec_from_args(custom_args)
    assert custom_spec.resources.gpu == "mps"
    assert custom_spec.resources.cpu == 12
    assert custom_spec.resources.mem_gb == 48
    assert custom_spec.resources.gpus == 2
