from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    JobState,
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
from gpupie.router import Router, gpu_matches
from gpupie.telemetry_advisor import (
    WebhookNotifier,
    check_low_pool_alerts,
    compute_workload_signature,
)


class _StubProvider:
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


def _seed_succeeded_attempt(
    ledger: Ledger,
    spec: JobSpec,
    *,
    provider: str,
    sku: str,
    pool: str,
    elapsed_sec: float,
    gpu_util_avg: float | None = None,
    vram_peak_gb: float | None = None,
    cpu_util_avg: float | None = None,
    finished_at: datetime | None = None,
) -> None:
    ts = finished_at or datetime(2026, 6, 1, 10, 0, 0, tzinfo=timezone.utc)
    ledger.create_job(spec, state=JobState.OK)
    ledger.record_attempt(
        AttemptRecord(
            job_id=spec.job_id,
            attempt=1,
            provider=provider,
            sku=sku,
            pool=pool,
            state=AttemptState.SUCCEEDED,
            exit_code=0,
            started_at=ts - timedelta(seconds=elapsed_sec),
            finished_at=ts,
            elapsed_sec=elapsed_sec,
            gpu_util_avg=gpu_util_avg,
            vram_peak_gb=vram_peak_gb,
            cpu_util_avg=cpu_util_avg,
        )
    )


def test_compute_workload_signature_normalizes_volatile_args() -> None:
    s1 = JobSpec(entry=["python", "train.py", "--seed", "42", "--lr", "0.001"])
    s2 = JobSpec(entry=["/usr/bin/python3", "scripts/train.py", "--seed=99", "--lr=1e-4"])
    s3 = JobSpec(entry=["python", "eval.py", "--seed", "42"])
    s4 = JobSpec(entry=["python", "-m", "pkg.train", "--seed", "7"])
    s5 = JobSpec(entry=["python", "train.py"], extra={"workload_key": "custom-key"})
    s6 = JobSpec(
        entry=["python", "train.py"],
        extra={"workload_signature": "qstrategy:exp_alpha", "workload_key": "ignored-key"},
    )

    assert compute_workload_signature(s1) == compute_workload_signature(s2)
    assert compute_workload_signature(s1) == "train.py"
    assert compute_workload_signature(s1) != compute_workload_signature(s3)
    assert compute_workload_signature(s4) == "m:pkg.train"
    assert compute_workload_signature(s5) == "custom-key"
    assert compute_workload_signature(s6) == "qstrategy:exp_alpha"


def test_compute_workload_signature_strips_shell_bootstrap_and_extracts_exp_name() -> None:
    bootstrap = (
        'export PATH="$HOME/.local/bin:$PATH"; '
        'if ! command -v rclone >/dev/null 2>&1 && [ "$(uname -s)" = "Linux" ]; then '
        'mkdir -p "$HOME/.local/bin" && python3 -c "import sys; sys.exit(0)" || true; '
        "fi; "
    )
    postlude = (
        '; rc=$?; if [ "$rc" -ne 0 ]; then '
        'python3 -c "import sys; sys.exit(1)" 2>/dev/null && rc=0; '
        'fi; exit "$rc"'
    )
    cmd_a = (
        f"{bootstrap}python3 scripts/run_signal_experiment.py "
        "--signal-module experiments.exp_a.signal:Signal "
        f"--exp-name exp_a --mode full{postlude}"
    )
    cmd_b = (
        f"{bootstrap}python3 scripts/run_signal_experiment.py "
        "--signal-module experiments.exp_b.signal:Signal "
        f"--exp-name=exp_b --mode full{postlude}"
    )

    sig_a = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_a]))
    sig_b = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_b]))

    assert sig_a == "run_signal_experiment.py:exp_a"
    assert sig_b == "run_signal_experiment.py:exp_b"
    assert sig_a != sig_b
    assert not sig_a.startswith("export:")


def test_anti_idle_gpu_guard_downgrades_vram_only_and_warns_pinned_gpu(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "idle.db")
    ledger.upsert_pool(Pool(name="local-default", provider="local", unit="none", granted=0.0))
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=1.0,
            est_demand_per_day=1.0,
        )
    )

    local = _StubProvider(
        ProviderCaps(
            provider="local",
            max_slots=2,
            skus=[
                SkuSpec(
                    sku="local-cpu",
                    pool="local-default",
                    gpu="none",
                    vram_gb=0,
                    max_runtime_minutes=1440,
                    units_per_hour=0.0,
                )
            ],
        )
    )
    modal = _StubProvider(
        ProviderCaps(
            provider="modal",
            max_slots=4,
            skus=[
                SkuSpec(
                    sku="modal-l4",
                    pool="modal-free",
                    gpu="l4",
                    vram_gb=24,
                    max_runtime_minutes=1440,
                    units_per_hour=0.8,
                )
            ],
        )
    )
    router = Router(providers=[modal, local], ledger=ledger)

    for idx in range(2):
        hist_spec = JobSpec(
            job_id=f"hist-idle-{idx}",
            entry=["python", "cpu_bound.py", "--seed", str(idx)],
            resources=ResourceReq(min_vram_gb=16),
        )
        _seed_succeeded_attempt(
            ledger,
            hist_spec,
            provider="modal",
            sku="modal-l4",
            pool="modal-free",
            elapsed_sec=240.0,
            gpu_util_avg=1.2,
            vram_peak_gb=0.4,
            cpu_util_avg=92.0,
            finished_at=now - timedelta(hours=idx + 1),
        )

    vram_only_spec = JobSpec(
        entry=["python", "cpu_bound.py", "--seed", "999"],
        resources=ResourceReq(min_vram_gb=16),
        est_minutes=30,
        max_minutes=60,
    )
    plan = router.explain(vram_only_spec, now=now)
    assert vram_only_spec.resources.gpu is None
    assert vram_only_spec.resources.min_vram_gb == 16
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert plan.selected.sku == "modal-l4"
    advice = plan.extra["telemetry_advice"]
    assert advice["idle_gpu_detected"] is True
    assert advice["recommended_gpu"] is None
    assert advice["recommended_min_vram_gb"] == 1
    assert any("low GPU utilization" in w for w in advice["warnings"])

    opt_in_spec = JobSpec(
        entry=["python", "cpu_bound.py", "--seed", "999"],
        resources=ResourceReq(min_vram_gb=16),
        est_minutes=30,
        max_minutes=60,
        extra={"auto_downgrade_idle_gpu": True},
    )
    opt_in_plan = router.explain(opt_in_spec, now=now)
    assert opt_in_plan.selected is not None
    assert opt_in_plan.selected.provider == "local"
    assert opt_in_plan.selected.sku == "local-cpu"
    opt_in_advice = opt_in_plan.extra["telemetry_advice"]
    assert opt_in_advice["idle_gpu_detected"] is True
    assert opt_in_advice["recommended_gpu"] == "none"
    assert opt_in_advice["recommended_min_vram_gb"] == 0
    assert any("telemetry_calibrated" in r for r in opt_in_plan.selected.reasons)

    pinned_spec = JobSpec(
        entry=["python", "cpu_bound.py", "--seed", "1000"],
        resources=ResourceReq(gpu="l4", min_vram_gb=16),
        est_minutes=30,
        max_minutes=60,
    )
    pinned_plan = router.explain(pinned_spec, now=now)
    assert pinned_plan.selected is not None
    assert pinned_plan.selected.provider == "modal"
    assert pinned_plan.selected.sku == "modal-l4"
    pinned_advice = pinned_plan.extra["telemetry_advice"]
    assert pinned_advice["idle_gpu_detected"] is True
    assert pinned_advice["recommended_gpu"] is None
    assert any("low GPU utilization" in w for w in pinned_advice["warnings"])
    assert any("telemetry_warning:" in r for r in pinned_plan.selected.reasons)

    disabled_spec = JobSpec(
        entry=["python", "cpu_bound.py", "--seed", "1001"],
        resources=ResourceReq(min_vram_gb=16),
        extra={"disable_telemetry_feedback": True, "auto_downgrade_idle_gpu": True},
    )
    disabled_plan = router.explain(disabled_spec, now=now)
    assert disabled_plan.selected is not None
    assert disabled_plan.selected.provider == "modal"
    assert "telemetry_advice" not in disabled_plan.extra


def test_vram_and_runtime_self_calibration_unlocks_cheaper_skus(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "calibrate.db")
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=5.0,
            min_reserved_vram_gb=32,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=1.0,
            est_demand_per_day=0.2,
            min_reserved_vram_gb=0,
        )
    )

    colab = _StubProvider(
        ProviderCaps(
            provider="colab",
            max_slots=1,
            skus=[
                SkuSpec(
                    sku="colab-a100",
                    pool="colab-cu",
                    gpu="a100-40",
                    vram_gb=40,
                    max_runtime_minutes=1440,
                    units_per_hour=5.5,
                    speed_factor=2.0,
                )
            ],
        )
    )
    modal = _StubProvider(
        ProviderCaps(
            provider="modal",
            max_slots=10,
            skus=[
                SkuSpec(
                    sku="modal-l4",
                    pool="modal-free",
                    gpu="l4",
                    vram_gb=24,
                    max_runtime_minutes=1440,
                    units_per_hour=0.8,
                    speed_factor=1.0,
                )
            ],
        )
    )
    router = Router(providers=[colab, modal], ledger=ledger)

    for idx in range(2):
        hist_spec = JobSpec(
            job_id=f"hist-cal-{idx}",
            entry=["python", "finetune.py", "--seed", str(idx)],
            resources=ResourceReq(min_vram_gb=40),
            est_minutes=60,
            max_minutes=120,
        )
        _seed_succeeded_attempt(
            ledger,
            hist_spec,
            provider="colab",
            sku="colab-a100",
            pool="colab-cu",
            elapsed_sec=180.0,
            gpu_util_avg=78.0,
            vram_peak_gb=6.0,
            finished_at=now - timedelta(hours=idx + 1),
        )

    next_spec = JobSpec(
        entry=["python", "finetune.py", "--seed", "77"],
        resources=ResourceReq(min_vram_gb=40),
        est_minutes=60,
        max_minutes=120,
    )
    plan = router.explain(next_spec, now=now)
    assert next_spec.resources.min_vram_gb == 40
    assert next_spec.est_minutes == 60
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert plan.selected.sku == "modal-l4"
    assert plan.selected.est_run_sec == 180
    advice = plan.extra["telemetry_advice"]
    assert advice["recommended_min_vram_gb"] == 8
    assert advice["calibrated_est_minutes"] == 3
    assert advice["applied_overrides"]["min_vram_gb"] == 8
    assert advice["applied_overrides"]["est_minutes"] == 3


def test_gpu_compatibility_a10_and_a10g_bidirectional_routing(tmp_path: Path) -> None:
    assert gpu_matches("a10", "a10g") is True
    assert gpu_matches("a10g", "a10") is True
    assert gpu_matches("a100-40", "a100-80") is True
    assert gpu_matches("a10", "l4") is False

    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "a10-compat.db")
    ledger.upsert_pool(
        Pool(
            name="modelscope-free",
            provider="modelscope",
            unit="hour",
            granted=100.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.5,
            est_demand_per_day=1.0,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="hf-cash",
            provider="hf_jobs",
            unit="usd",
            granted=50.0,
            safety_cap_ratio=1.0,
            cash_equiv_rate=1.0,
            is_cash=True,
        )
    )

    modelscope = _StubProvider(
        ProviderCaps(
            provider="modelscope",
            max_slots=1,
            skus=[
                SkuSpec(
                    sku="modelscope-a10",
                    pool="modelscope-free",
                    gpu="a10",
                    vram_gb=24,
                    max_runtime_minutes=720,
                    units_per_hour=1.0,
                )
            ],
        )
    )
    hf_jobs = _StubProvider(
        ProviderCaps(
            provider="hf_jobs",
            max_slots=4,
            skus=[
                SkuSpec(
                    sku="hf-a10g-large",
                    pool="hf-cash",
                    gpu="a10g",
                    vram_gb=24,
                    max_runtime_minutes=720,
                    units_per_hour=1.5,
                )
            ],
        )
    )
    router = Router(providers=[hf_jobs, modelscope], ledger=ledger)

    a10_plan = router.explain(
        JobSpec(
            entry=["python", "train_a10.py"],
            resources=ResourceReq(gpu="a10", min_vram_gb=24),
            max_cash_usd=10.0,
        ),
        now=now,
    )
    assert {q.sku for q in a10_plan.quotes} == {"modelscope-a10", "hf-a10g-large"}
    assert a10_plan.selected is not None
    assert a10_plan.selected.sku == "modelscope-a10"

    a10g_plan = router.explain(
        JobSpec(
            entry=["python", "train_a10g.py"],
            resources=ResourceReq(gpu="a10g", min_vram_gb=24),
            max_cash_usd=10.0,
        ),
        now=now,
    )
    assert {q.sku for q in a10g_plan.quotes} == {"modelscope-a10", "hf-a10g-large"}
    assert a10g_plan.selected is not None
    assert a10g_plan.selected.sku == "modelscope-a10"


def test_webhook_notifier_and_low_pool_alerts(monkeypatch) -> None:
    monkeypatch.delenv("GPUPIE_WEBHOOK_URL", raising=False)
    noop = WebhookNotifier()
    assert noop.notify("pool_low", "ignored") is False

    captured: list[dict[str, Any]] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    def _fake_opener(req, timeout: float = 5.0) -> _FakeResp:
        captured.append(
            {
                "url": req.full_url,
                "timeout": timeout,
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeResp()

    feishu = WebhookNotifier(
        "https://open.feishu.cn/open-apis/bot/v2/hook/abc",
        opener=_fake_opener,
    )
    assert feishu.notify("pool_low", "Pool modal-free low", {"remaining": 1.2}) is True
    assert captured[-1]["body"] == {
        "msg_type": "text",
        "content": {"text": "Pool modal-free low"},
    }

    generic = WebhookNotifier("https://hooks.example.com/gpupie", opener=_fake_opener)
    assert generic.notify("pool_low", "Pool modal-free low", {"remaining": 1.2}) is True
    assert captured[-1]["body"] == {
        "event": "pool_low",
        "text": "Pool modal-free low",
        "data": {"remaining": 1.2},
    }

    def _failing_opener(req, timeout: float = 5.0) -> Any:
        raise OSError("network unreachable")

    failing = WebhookNotifier("https://hooks.example.com/fail", opener=_failing_opener)
    assert failing.notify("pool_low", "test") is False

    pools = [
        Pool(name="local-free", provider="local", unit="none", granted=0.0),
        Pool(name="healthy", provider="modal", unit="usd", granted=100.0, used_metered=10.0, safety_cap_ratio=1.0),
        Pool(name="low-pool", provider="colab", unit="cu", granted=100.0, used_metered=80.0, safety_cap_ratio=0.9),
    ]
    alerts = check_low_pool_alerts(pools, threshold_ratio=0.15)
    assert len(alerts) == 1
    assert alerts[0]["pool"] == "low-pool"
    assert alerts[0]["remaining_ratio"] < 0.15


def test_oom_retry_preserves_min_vram_floor_against_telemetry_calibration(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "oom_floor.db")
    ledger.upsert_pool(Pool(name="local-default", provider="local", unit="none", granted=0.0))
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=5.0,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=1.0,
            est_demand_per_day=0.2,
        )
    )

    local = _StubProvider(
        ProviderCaps(
            provider="local",
            max_slots=2,
            skus=[
                SkuSpec(
                    sku="local-cpu",
                    pool="local-default",
                    gpu="none",
                    vram_gb=0,
                    max_runtime_minutes=1440,
                    units_per_hour=0.0,
                )
            ],
        )
    )
    colab = _StubProvider(
        ProviderCaps(
            provider="colab",
            max_slots=1,
            skus=[
                SkuSpec(
                    sku="colab-a100",
                    pool="colab-cu",
                    gpu="a100-40",
                    vram_gb=40,
                    max_runtime_minutes=1440,
                    units_per_hour=5.5,
                    speed_factor=2.0,
                )
            ],
        )
    )
    modal = _StubProvider(
        ProviderCaps(
            provider="modal",
            max_slots=10,
            skus=[
                SkuSpec(
                    sku="modal-l4",
                    pool="modal-free",
                    gpu="l4",
                    vram_gb=24,
                    max_runtime_minutes=1440,
                    units_per_hour=0.8,
                    speed_factor=1.0,
                )
            ],
        )
    )
    router = Router(providers=[local, colab, modal], ledger=ledger)

    for idx in range(2):
        hist_spec = JobSpec(
            job_id=f"hist-oom-{idx}",
            entry=["python", "train_oom.py", "--seed", str(idx)],
            resources=ResourceReq(min_vram_gb=16),
            est_minutes=30,
            max_minutes=120,
        )
        _seed_succeeded_attempt(
            ledger,
            hist_spec,
            provider="modal",
            sku="modal-l4",
            pool="modal-free",
            elapsed_sec=180.0,
            gpu_util_avg=2.0,
            vram_peak_gb=6.0,
            finished_at=now - timedelta(hours=idx + 1),
        )

    retry_spec = JobSpec(
        job_id="job-oom-retry-1",
        entry=["python", "train_oom.py", "--seed", "99"],
        resources=ResourceReq(min_vram_gb=25),
        est_minutes=30,
        max_minutes=120,
        extra={"_attempt": 2, "auto_downgrade_idle_gpu": True},
    )
    ledger.create_job(retry_spec, state=JobState.RUNNING)
    ledger.record_attempt(
        AttemptRecord(
            job_id=retry_spec.job_id,
            attempt=1,
            provider="modal",
            sku="modal-l4",
            pool="modal-free",
            state=AttemptState.FAILED,
            exit_code=1,
            failure=FailureClass.OOM,
            started_at=now - timedelta(minutes=5),
            finished_at=now - timedelta(minutes=1),
            elapsed_sec=240.0,
        )
    )

    retry_plan = router.explain(retry_spec, now=now)
    assert retry_plan.selected is not None
    assert retry_plan.selected.provider == "colab"
    assert retry_plan.selected.sku == "colab-a100"
    assert any(
        r.sku == "modal-l4" and r.reason == RejectReason.VRAM
        for r in retry_plan.rejects
    )
    retry_advice = retry_plan.extra["telemetry_advice"]
    assert retry_advice["recommended_gpu"] is None
    assert retry_advice["recommended_min_vram_gb"] is None
    assert "min_vram_gb" not in retry_advice["applied_overrides"]
    assert "gpu" not in retry_advice["applied_overrides"]

    explicit_floor_spec = JobSpec(
        job_id="job-oom-floor-explicit",
        entry=["python", "train_oom.py", "--seed", "100"],
        resources=ResourceReq(min_vram_gb=40),
        est_minutes=30,
        max_minutes=120,
        extra={"min_vram_floor": 25},
    )
    explicit_plan = router.explain(explicit_floor_spec, now=now)
    assert explicit_plan.selected is not None
    assert explicit_plan.selected.provider == "colab"
    assert explicit_plan.selected.sku == "colab-a100"
    assert explicit_plan.extra["telemetry_advice"]["recommended_min_vram_gb"] == 25
    assert explicit_plan.extra["telemetry_advice"]["applied_overrides"]["min_vram_gb"] == 25


def test_opt_in_cpu_downgrade_normalizes_multi_gpu_count(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ledger = Ledger(db_path=tmp_path / "multi_gpu_downgrade.db")
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=1.0,
            est_demand_per_day=1.0,
        )
    )

    modal = _StubProvider(
        ProviderCaps(
            provider="modal",
            max_slots=4,
            skus=[
                SkuSpec(
                    sku="modal-cpu",
                    pool="modal-free",
                    gpu="none",
                    gpus=1,
                    vram_gb=0,
                    max_runtime_minutes=1440,
                    units_per_hour=0.05,
                ),
                SkuSpec(
                    sku="modal-l4x2",
                    pool="modal-free",
                    gpu="l4",
                    gpus=2,
                    vram_gb=24,
                    max_runtime_minutes=1440,
                    units_per_hour=1.6,
                ),
            ],
        )
    )
    router = Router(providers=[modal], ledger=ledger)

    for idx in range(2):
        hist_spec = JobSpec(
            job_id=f"hist-multigpu-idle-{idx}",
            entry=["python", "cpu_multi.py", "--seed", str(idx)],
            resources=ResourceReq(min_vram_gb=16, gpus=2),
        )
        _seed_succeeded_attempt(
            ledger,
            hist_spec,
            provider="modal",
            sku="modal-l4x2",
            pool="modal-free",
            elapsed_sec=240.0,
            gpu_util_avg=1.0,
            vram_peak_gb=0.3,
            cpu_util_avg=90.0,
            finished_at=now - timedelta(hours=idx + 1),
        )

    spec = JobSpec(
        entry=["python", "cpu_multi.py", "--seed", "77"],
        resources=ResourceReq(min_vram_gb=16, gpus=2),
        est_minutes=30,
        max_minutes=60,
        extra={"auto_downgrade_idle_gpu": True},
    )
    plan = router.explain(spec, now=now)
    assert spec.resources.gpus == 2
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert plan.selected.sku == "modal-cpu"
    advice = plan.extra["telemetry_advice"]
    assert advice["recommended_gpu"] == "none"
    assert advice["recommended_min_vram_gb"] == 0
    assert advice["applied_overrides"]["gpus"] == 1


def test_compute_workload_signature_multiline_bash_and_skips_pip_install() -> None:
    cmd_a = (
        "set -euo pipefail\n"
        "export PYTHONUNBUFFERED=1\n"
        "python3 -m pip install -q torch numpy\n"
        "python3 scripts/train.py --exp-name exp_a --lr 1e-4\n"
    )
    cmd_b = (
        "set -euo pipefail\n"
        "export PYTHONUNBUFFERED=1\n"
        "python3 -m pip install -q torch numpy\n"
        "python3 scripts/train.py --exp-name exp_b --lr 1e-4\n"
    )
    cmd_mod = "python -m pip install -q scipy && python -m pkg.train --seed 7"
    cmd_cont = (
        "set -e\n"
        "python3 scripts/train.py \\\n"
        "  --exp-name exp_cont \\\n"
        "  --epochs 10"
    )

    sig_a = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_a]))
    sig_b = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_b]))
    sig_mod = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_mod]))
    sig_cont = compute_workload_signature(JobSpec(entry=["bash", "-c", cmd_cont]))

    assert sig_a == "train.py:exp_a"
    assert sig_b == "train.py:exp_b"
    assert sig_a != sig_b
    assert sig_mod == "m:pkg.train"
    assert sig_cont == "train.py:exp_cont"
