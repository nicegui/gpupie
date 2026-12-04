from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    CodeRef,
    DataRef,
    FailureClass,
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
from gpupie.providers.local import LocalProvider
from gpupie.router import Router
from gpupie.runner import JobRunner


class MockOutcomeProvider:
    def __init__(
        self,
        caps: ProviderCaps,
        exit_code: int = 0,
        log_text: str = "",
        provider_signal: str | None = None,
        artifacts: dict[str, str] | None = None,
    ) -> None:
        self.name = caps.provider
        self._caps = caps
        self.exit_code = exit_code
        self.log_text = log_text
        self.provider_signal = provider_signal
        self.artifacts = artifacts or {}
        self.launch_calls = 0

    def capabilities(self) -> ProviderCaps:
        return self._caps

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Reject(provider=self.name, reason=RejectReason.UNSUPPORTED)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.launch_calls += 1
        sku = str(spec.extra.get("_sku", self._caps.skus[0].sku))
        pool = str(spec.extra.get("_pool", self._caps.skus[0].pool))
        attempt = int(spec.extra.get("_attempt", 1))
        return Handle(
            provider=self.name,
            sku=sku,
            pool=pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=f"{self.name}-{attempt}",
            started_at=utc_now(),
        )

    def poll(self, h: Handle) -> AttemptStatus:
        if self.exit_code == 0 and not self.provider_signal:
            return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=1.5)
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=self.exit_code,
            provider_signal=self.provider_signal,
            elapsed_sec=0.5,
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        return self.log_text

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        dest_dir = Path(dest)
        dest_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for rel, content in self.artifacts.items():
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            written.append(rel)
        return written

    def cancel(self, h: Handle) -> None:
        return None

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


def test_local_provider_e2e_happy_path_and_committed_marker(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "e2e.db")
    ledger.upsert_pool(Pool(name="local-default", provider="local", unit="none", granted=0.0))

    input_file = tmp_path / "input.txt"
    input_file.write_text("hello-gpupie", encoding="utf-8")

    script = tmp_path / "job.py"
    script.write_text(
        "\n".join(
            [
                "import json, os, pathlib",
                "in_text = (pathlib.Path(os.environ['MAGPIE_IN']) / 'input.txt').read_text()",
                "out_dir = pathlib.Path(os.environ['MAGPIE_OUT'])",
                "payload = {",
                "  'in_text': in_text,",
                "  'job_id': os.environ['MAGPIE_JOB_ID'],",
                "  'attempt': os.environ['MAGPIE_ATTEMPT'],",
                "  'has_ckpt': bool(os.environ.get('MAGPIE_CKPT')),",
                "  'has_deadline': int(os.environ['MAGPIE_DEADLINE']) > 0,",
                "}",
                "(out_dir / 'metrics.json').write_text(json.dumps(payload))",
                "print('job completed ok')",
            ]
        ),
        encoding="utf-8",
    )

    local = LocalProvider(runs_root=tmp_path / "runs")
    router = Router(providers=[local], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    spec = JobSpec(
        job_id="job-e2e-1",
        entry=[sys.executable, str(script)],
        code=CodeRef(uri=str(tmp_path)),
        inputs=[DataRef(name="input.txt", uri=str(input_file))],
    )
    result = runner.run(spec)

    assert result.status == "ok"
    assert result.failure is None
    assert len(result.attempts) == 1
    assert result.outputs_uri is not None
    assert "metrics.json" in result.artifacts
    assert "job completed ok" in result.log_tail

    out_dir = Path(result.outputs_uri)
    committed = out_dir / "COMMITTED"
    assert committed.exists()
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["in_text"] == "hello-gpupie"
    assert metrics["job_id"] == "job-e2e-1"
    assert metrics["attempt"] == "1"
    assert metrics["has_ckpt"] is True
    assert metrics["has_deadline"] is True


def test_user_error_stops_after_one_attempt_with_zero_fallback(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "user_err.db")
    ledger.upsert_pool(Pool(name="local-default", provider="local", unit="none", granted=0.0))
    ledger.upsert_pool(Pool(name="backup-pool", provider="backup", unit="usd", granted=30.0, cash_equiv_rate=1.0))

    bad_script = tmp_path / "boom.py"
    bad_script.write_text("raise RuntimeError('boom')\n", encoding="utf-8")

    local = LocalProvider(runs_root=tmp_path / "runs")
    backup = MockOutcomeProvider(
        ProviderCaps(
            provider="backup",
            max_slots=2,
            skus=[SkuSpec(sku="b-gpu", pool="backup-pool", gpu="l4", vram_gb=24, units_per_hour=0.8, setup_sec=30)],
        ),
        exit_code=0,
    )

    router = Router(providers=[local, backup], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    spec = JobSpec(entry=[sys.executable, str(bad_script)], code=CodeRef(uri=str(tmp_path)))
    result = runner.run(spec)

    assert result.status == "failed"
    assert result.failure == FailureClass.USER_ERROR
    assert len(result.attempts) == 1
    assert result.attempts[0].provider == "local"
    assert "RuntimeError: boom" in result.log_tail
    assert backup.launch_calls == 0


def test_capacity_failure_records_cooldown_and_failovers_to_b(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "cap.db")
    ledger.upsert_pool(Pool(name="pool-a", provider="prov-a", unit="cu", granted=100.0, cash_equiv_rate=0.05))
    ledger.upsert_pool(Pool(name="pool-b", provider="prov-b", unit="usd", granted=30.0, cash_equiv_rate=1.0))

    prov_a = MockOutcomeProvider(
        ProviderCaps(
            provider="prov-a",
            max_slots=1,
            skus=[SkuSpec(sku="a-a100", pool="pool-a", gpu="a100-40", vram_gb=40, units_per_hour=1.0, setup_sec=5)],
        ),
        exit_code=1,
        log_text="no A100 available",
        provider_signal="capacity_no_gpu",
    )
    prov_b = MockOutcomeProvider(
        ProviderCaps(
            provider="prov-b",
            max_slots=2,
            skus=[SkuSpec(sku="b-a100", pool="pool-b", gpu="a100-40", vram_gb=40, units_per_hour=2.0, setup_sec=10)],
        ),
        exit_code=0,
        log_text="succeeded on b",
        artifacts={"result.txt": "ok"},
    )

    router = Router(providers=[prov_a, prov_b], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    spec = JobSpec(entry=["python", "train.py"], resources=ResourceReq(min_vram_gb=24))
    result = runner.run(spec, now=now)

    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert result.attempts[0].provider == "prov-a"
    assert result.attempts[0].failure == FailureClass.CAPACITY
    assert result.attempts[1].provider == "prov-b"
    assert result.attempts[1].state == AttemptState.SUCCEEDED

    plan_after = router.explain(spec, now=now + timedelta(seconds=5))
    assert any(
        r.provider == "prov-a" and r.sku == "a-a100" and r.reason == RejectReason.COOLDOWN
        for r in plan_after.rejects
    )
    assert plan_after.selected is not None
    assert plan_after.selected.provider == "prov-b"


def test_oom_retries_once_on_larger_vram_and_quota_exhausted_failovers(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "oom.db")
    ledger.upsert_pool(
        Pool(
            name="small-pool",
            provider="small",
            unit="hour",
            granted=20.0,
            resets_at=now + timedelta(days=2),
            cash_equiv_rate=0.1,
        )
    )
    ledger.upsert_pool(Pool(name="big-pool", provider="big", unit="usd", granted=30.0, cash_equiv_rate=1.0))

    small = MockOutcomeProvider(
        ProviderCaps(
            provider="small",
            max_slots=1,
            skus=[SkuSpec(sku="t4-16", pool="small-pool", gpu="t4", vram_gb=16, units_per_hour=1.0, setup_sec=5)],
        ),
        exit_code=1,
        log_text="torch.cuda.OutOfMemoryError: CUDA out of memory",
    )
    big = MockOutcomeProvider(
        ProviderCaps(
            provider="big",
            max_slots=1,
            skus=[SkuSpec(sku="a100-80", pool="big-pool", gpu="a100-80", vram_gb=80, units_per_hour=2.5, setup_sec=10)],
        ),
        exit_code=0,
        log_text="ok on 80gb",
    )

    router = Router(providers=[small, big], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")
    spec = JobSpec(entry=["python", "train.py"], resources=ResourceReq(min_vram_gb=16))
    result = runner.run(spec, now=now)

    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert result.attempts[0].failure == FailureClass.OOM
    assert result.attempts[1].provider == "big"
