from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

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
)
from gpupie.router import Router


class StubProvider:
    def __init__(self, caps: ProviderCaps) -> None:
        self.name = caps.provider
        self._caps = caps

    def capabilities(self) -> ProviderCaps:
        return self._caps

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Reject(provider=self.name, reason=RejectReason.UNSUPPORTED)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        raise NotImplementedError

    def poll(self, h: Handle) -> AttemptStatus:
        return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0)

    def logs(self, h: Handle, tail: int = 200) -> str:
        return ""

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        return []

    def cancel(self, h: Handle) -> None:
        return None

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


def test_expiring_free_pool_beats_cash_pool(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "shadow.db")
    ledger.upsert_pool(
        Pool(
            name="kaggle-weekly",
            provider="kaggle",
            unit="hour",
            granted=30.0,
            used_metered=5.0,
            resets_at=now + timedelta(hours=12),
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.5,
            is_cash=False,
            est_demand_per_day=2.0,
            shadow_k=2.0,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="hf-cash",
            provider="hf",
            unit="usd",
            granted=100.0,
            safety_cap_ratio=1.0,
            cash_equiv_rate=1.0,
            is_cash=True,
        )
    )

    kaggle = StubProvider(
        ProviderCaps(
            provider="kaggle",
            max_slots=2,
            skus=[SkuSpec(sku="t4", pool="kaggle-weekly", gpu="t4", vram_gb=16, max_runtime_minutes=720, units_per_hour=1.0, setup_sec=30)],
        )
    )
    hf = StubProvider(
        ProviderCaps(
            provider="hf",
            max_slots=4,
            skus=[SkuSpec(sku="l4", pool="hf-cash", gpu="l4", vram_gb=24, max_runtime_minutes=720, units_per_hour=0.8, setup_sec=10)],
        )
    )

    router = Router(providers=[hf, kaggle], ledger=ledger)
    spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(min_vram_gb=16),
        est_minutes=60,
        max_minutes=120,
        max_cash_usd=10.0,
    )
    plan = router.explain(spec, now=now)
    assert plan.selected is not None
    assert plan.selected.provider == "kaggle"
    assert plan.quotes[0].shadow_cost_usd < plan.quotes[1].shadow_cost_usd


def test_colab_cu_reservation_blocks_tiny_job_when_modal_available(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "reserve.db")
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=2.0,
            min_reserved_vram_gb=32,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.833,
            cash_equiv_rate=1.0,
            est_demand_per_day=1.0,
            min_reserved_vram_gb=0,
        )
    )

    colab = StubProvider(
        ProviderCaps(
            provider="colab",
            max_slots=1,
            skus=[SkuSpec(sku="a100-40", pool="colab-cu", gpu="a100-40", vram_gb=40, max_runtime_minutes=1440, units_per_hour=5.5, speed_factor=2.0)],
        )
    )
    modal = StubProvider(
        ProviderCaps(
            provider="modal",
            max_slots=10,
            skus=[SkuSpec(sku="l4", pool="modal-free", gpu="l4", vram_gb=24, max_runtime_minutes=1440, units_per_hour=0.8, speed_factor=1.0)],
        )
    )

    router = Router(providers=[colab, modal], ledger=ledger)
    tiny_spec = JobSpec(
        entry=["python", "small.py"],
        resources=ResourceReq(min_vram_gb=8),
        est_minutes=30,
        max_minutes=60,
    )
    plan = router.explain(tiny_spec, now=now)
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert any(r.provider == "colab" and r.reason == RejectReason.DISALLOWED for r in plan.rejects)

    big_spec = JobSpec(
        entry=["python", "big.py"],
        resources=ResourceReq(min_vram_gb=40),
        est_minutes=30,
        max_minutes=60,
    )
    big_plan = router.explain(big_spec, now=now)
    assert big_plan.selected is not None
    assert big_plan.selected.provider == "colab"
    assert any(r.provider == "modal" and r.reason == RejectReason.VRAM for r in big_plan.rejects)


def test_private_trust_class_rejects_untrusted_p2p(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "trust.db")
    ledger.upsert_pool(Pool(name="vast-pool", provider="vast", unit="usd", granted=100.0, is_cash=True, cash_equiv_rate=1.0))
    ledger.upsert_pool(Pool(name="local-default", provider="local", unit="none", granted=0.0))

    vast = StubProvider(
        ProviderCaps(
            provider="vast",
            trust_class="untrusted_p2p",
            max_slots=4,
            skus=[SkuSpec(sku="rtx4090", pool="vast-pool", gpu="l40s", vram_gb=24, max_runtime_minutes=1440, units_per_hour=0.15)],
        )
    )
    local = StubProvider(
        ProviderCaps(
            provider="local",
            trust_class="private",
            max_slots=2,
            skus=[SkuSpec(sku="local-cpu", pool="local-default", gpu="none", vram_gb=0, max_runtime_minutes=1440, units_per_hour=0.0)],
        )
    )

    router = Router(providers=[vast, local], ledger=ledger)
    private_spec = JobSpec(
        entry=["python", "alpha.py"],
        trust_class="private",
        max_cash_usd=10.0,
    )
    plan = router.explain(private_spec)
    assert plan.selected is not None
    assert plan.selected.provider == "local"
    assert any(r.provider == "vast" and r.reason == RejectReason.TRUST for r in plan.rejects)
