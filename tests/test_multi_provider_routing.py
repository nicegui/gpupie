from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gpupie import ColabProvider, LocalProvider, ModalProvider
from gpupie.cli import main as cli_main
from gpupie.models import (
    AttemptState,
    CodeRef,
    FailureClass,
    JobSpec,
    Pool,
    RejectReason,
    ResourceReq,
)
from gpupie.providers.modal import ModalLaunchRequest, ModalPollResult, modal_container_entry
from gpupie.runtime import build_runtime


class _StubModalBackend:
    def __init__(self, work_root: Path, *, execute_locally: bool = True) -> None:
        self.work_root = work_root
        self.execute_locally = execute_locally
        self.requests: list[ModalLaunchRequest] = []
        self._results: dict[str, ModalPollResult] = {}
        self._counter = 0

    def submit(self, request: ModalLaunchRequest) -> str:
        self._counter += 1
        remote_id = f"modal-sim-{self._counter}"
        self.requests.append(request)
        if self.execute_locally:
            payload = modal_container_entry(
                code_bundle=request.code_bundle,
                entry=request.entry,
                env_vars=request.env,
                inputs=request.inputs,
                job_timeout_sec=float(request.timeout_sec),
                rclone_conf=request.rclone_conf,
                work_root=str(self.work_root),
            )
            rc = int(payload.get("returncode", 1))
            ok = payload.get("exec_status") == "OK" and rc == 0
            self._results[remote_id] = ModalPollResult(
                state=AttemptState.SUCCEEDED if ok else AttemptState.FAILED,
                exit_code=rc,
                provider_signal=payload.get("provider_signal"),
                elapsed_sec=float(payload.get("elapsed_sec", 0.5)),
                message=str(payload.get("error", "")),
                log_tail=str(payload.get("log_tail", "")),
                outputs=dict(payload.get("files", {})),
            )
        else:
            self._results[remote_id] = ModalPollResult(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=1.0,
                log_tail="modal ok",
                outputs={"result.txt": b"from-modal"},
            )
        return remote_id

    def poll(self, remote_id: str) -> ModalPollResult:
        return self._results[remote_id]

    def cancel(self, remote_id: str) -> None:
        return None

    def list_active(self) -> list[str]:
        return []


def _pools_example_path() -> Path:
    return Path(__file__).resolve().parents[1] / "pools.example.yaml"


def test_a100_routes_colab_first_then_cooldown_failover_to_modal(tmp_path: Path, capsys) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "train.py").write_text(
        "import os, pathlib\n"
        "(pathlib.Path(os.environ['MAGPIE_OUT']) / 'model.txt').write_text('ok-modal')\n"
        "print('trained-on-modal')\n",
        encoding="utf-8",
    )

    colab_calls: list[str] = []

    def colab_capacity_transport(
        name: str, args: dict[str, Any], timeout: int | None
    ) -> tuple[bool, str, dict[str, Any] | None]:
        colab_calls.append(name)
        if name == "list_runtimes":
            return False, json.dumps({"runtimes": []}), {"runtimes": []}
        if name == "create_runtime":
            return True, "RESOURCE_EXHAUSTED: A100 capacity unavailable", None
        return False, "{}", {}

    modal_backend = _StubModalBackend(tmp_path / "modal-work", execute_locally=True)
    db_path = tmp_path / "failover.db"
    rt = build_runtime(
        db_path=db_path,
        pools_yaml=_pools_example_path(),
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[
            LocalProvider(runs_root=tmp_path / "runs"),
            ModalProvider(backend=modal_backend),
            ColabProvider(transport=colab_capacity_transport),
        ],
    )

    spec = JobSpec(
        entry=[sys.executable, "train.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="a100-40", min_vram_gb=40),
        est_minutes=60,
        max_minutes=60,
    )

    initial_plan = rt.router.explain(spec)
    assert initial_plan.selected is not None
    assert initial_plan.selected.provider == "colab"
    assert initial_plan.selected.sku == "colab-a100"
    assert any(q.provider == "modal" and q.sku == "modal-a100-80" for q in initial_plan.quotes)

    result = rt.runner.run(spec)
    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert result.attempts[0].provider == "colab"
    assert result.attempts[0].sku == "colab-a100"
    assert result.attempts[0].failure == FailureClass.CAPACITY
    assert result.attempts[1].provider == "modal"
    assert result.attempts[1].sku == "modal-a100-80"
    assert result.attempts[1].state == AttemptState.SUCCEEDED
    assert "model.txt" in result.artifacts
    assert "create_runtime" in colab_calls
    assert len(modal_backend.requests) == 1
    assert modal_backend.requests[0].sku == "modal-a100-80"

    rc = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(_pools_example_path()),
            "explain",
            "--gpu",
            "a100-40",
            "--min-vram",
            "40",
            "--entry",
            "python train.py",
        ]
    )
    assert rc == 0
    explain_after = json.loads(capsys.readouterr().out)
    assert explain_after["selected"]["provider"] == "modal"
    assert explain_after["selected"]["sku"] == "modal-a100-80"
    assert any(
        r["provider"] == "colab"
        and r["sku"] == "colab-a100"
        and r["reason"] == RejectReason.COOLDOWN.value
        for r in explain_after["rejects"]
    )


def test_l4_routes_across_modal_and_colab_by_shadow_price(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    rt = build_runtime(
        db_path=tmp_path / "l4-shadow.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[
            LocalProvider(runs_root=tmp_path / "runs"),
            ModalProvider(backend=_StubModalBackend(tmp_path / "m1", execute_locally=False)),
            ColabProvider(transport=lambda name, args, timeout: (False, "{}", {})),
        ],
    )
    rt.ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.833,
            cash_equiv_rate=1.0,
            est_demand_per_day=1.0,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )
    rt.ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=2.0,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )

    spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        est_minutes=30,
        max_minutes=60,
    )

    plan_colab_cheap = rt.router.explain(spec, now=now)
    assert plan_colab_cheap.selected is not None
    assert plan_colab_cheap.selected.provider == "colab"
    assert plan_colab_cheap.selected.sku == "colab-l4"
    assert {q.provider for q in plan_colab_cheap.quotes} == {"colab", "modal"}

    rt.ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.833,
            cash_equiv_rate=1.0,
            est_demand_per_day=0.05,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )
    rt.ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            used_metered=480.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=5.0,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )

    plan_modal_cheap = rt.router.explain(spec, now=now)
    assert plan_modal_cheap.selected is not None
    assert plan_modal_cheap.selected.provider == "modal"
    assert plan_modal_cheap.selected.sku == "modal-l4"
    assert {q.provider for q in plan_modal_cheap.quotes} == {"colab", "modal"}


def test_user_error_never_falls_back_to_second_provider(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "boom.py").write_text("raise ValueError('bad user input')\n", encoding="utf-8")

    modal_backend = _StubModalBackend(tmp_path / "modal-work", execute_locally=True)
    colab_called = False

    def colab_transport(
        name: str, args: dict[str, Any], timeout: int | None
    ) -> tuple[bool, str, dict[str, Any] | None]:
        nonlocal colab_called
        colab_called = True
        return False, "{}", {}

    rt = build_runtime(
        db_path=tmp_path / "user-err.db",
        pools_yaml=_pools_example_path(),
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[
            LocalProvider(runs_root=tmp_path / "runs"),
            ModalProvider(backend=modal_backend),
            ColabProvider(transport=colab_transport),
        ],
    )
    rt.ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.833,
            cash_equiv_rate=1.0,
            est_demand_per_day=0.05,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )
    rt.ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=600.0,
            used_metered=480.0,
            rollover_days=90,
            safety_cap_ratio=0.9,
            cash_equiv_rate=0.1,
            est_demand_per_day=5.0,
            shadow_k=2.0,
            min_reserved_vram_gb=0,
        )
    )

    spec = JobSpec(
        entry=[sys.executable, "boom.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        est_minutes=10,
        max_minutes=30,
    )

    plan = rt.router.explain(spec)
    assert plan.selected is not None
    assert plan.selected.provider == "modal"
    assert {q.provider for q in plan.quotes} == {"modal", "colab"}

    result = rt.runner.run(spec)
    assert result.status == "failed"
    assert result.failure == FailureClass.USER_ERROR
    assert len(result.attempts) == 1
    assert result.attempts[0].provider == "modal"
    assert len(modal_backend.requests) == 1
    assert colab_called is False


def test_cli_explain_l4_and_a100_smoke_shows_modal_and_colab(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli-multi.db"
    pools_yaml = _pools_example_path()

    rc_l4 = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "explain",
            "--gpu",
            "l4",
            "--min-vram",
            "24",
            "--entry",
            "python train.py",
        ]
    )
    assert rc_l4 == 0
    l4_out = json.loads(capsys.readouterr().out)
    assert l4_out["selected"]["provider"] == "modal"
    assert l4_out["selected"]["sku"] == "modal-l4"
    providers_seen_l4 = {q["provider"] for q in l4_out["quotes"]} | {r["provider"] for r in l4_out["rejects"]}
    assert {"modal", "colab", "local"}.issubset(providers_seen_l4)
    assert any(
        r["provider"] == "colab" and r["sku"] == "colab-l4" and r["reason"] == RejectReason.DISALLOWED.value
        for r in l4_out["rejects"]
    )

    rc_a100 = cli_main(
        [
            "--db",
            str(db_path),
            "--pools",
            str(pools_yaml),
            "explain",
            "--gpu",
            "a100-40",
            "--min-vram",
            "40",
            "--entry",
            "python train.py",
        ]
    )
    assert rc_a100 == 0
    a100_out = json.loads(capsys.readouterr().out)
    assert a100_out["selected"]["provider"] == "colab"
    assert a100_out["selected"]["sku"] == "colab-a100"
    assert any(q["provider"] == "modal" and q["sku"] == "modal-a100-80" for q in a100_out["quotes"])


def test_rclone_conf_passthrough_via_spec_extra_and_env(tmp_path: Path, monkeypatch) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "noop.py").write_text("print('ok')\n", encoding="utf-8")

    env_rclone = tmp_path / "env_rclone.conf"
    env_rclone.write_text("[r2]\ntype = s3\n", encoding="utf-8")
    extra_rclone = tmp_path / "extra_rclone.conf"
    extra_rclone.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

    monkeypatch.setenv("GPUPIE_RCLONE_CONFIG", str(env_rclone))
    rt_default = build_runtime(db_path=tmp_path / "rclone-env.db", pools_yaml=_pools_example_path())
    modal_default = next(p for p in rt_default.providers if p.name == "modal")
    assert isinstance(modal_default, ModalProvider)
    assert str(modal_default.rclone_config_path) == str(env_rclone)

    backend = _StubModalBackend(tmp_path / "modal-work", execute_locally=False)
    modal_provider = ModalProvider(backend=backend, rclone_config_path=env_rclone)
    spec = JobSpec(
        entry=[sys.executable, "noop.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        extra={"rclone_config": str(extra_rclone)},
    )
    modal_provider.launch(spec)
    assert len(backend.requests) == 1
    assert backend.requests[0].rclone_conf == b"[gdrive]\ntype = drive\n"


def test_t4_prefers_kaggle_free_pool_and_l4_overflows_to_hf_cash_when_free_exhausted(
    tmp_path: Path,
) -> None:
    rt = build_runtime(
        db_path=tmp_path / "kaggle-hf.db",
        pools_yaml=_pools_example_path(),
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
    )

    t4_spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        est_minutes=30,
        max_minutes=60,
        max_cash_usd=0.0,
    )
    t4_plan = rt.router.explain(t4_spec)
    assert t4_plan.selected is not None
    assert t4_plan.selected.provider == "kaggle"
    assert t4_plan.selected.sku == "kaggle-t4x2"
    assert any(
        r.provider == "hf_jobs" and r.sku == "hf-t4" and r.reason == RejectReason.CASH_CAP
        for r in t4_plan.rejects
    )

    future_exhaust = datetime(2099, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    rt.ledger.mark_pool_exhausted("modal-free", future_exhaust)
    rt.ledger.mark_pool_exhausted("colab-cu", future_exhaust)
    rt.ledger.mark_pool_exhausted("kaggle-weekly", future_exhaust)

    l4_overflow_spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        est_minutes=30,
        max_minutes=60,
        max_cash_usd=5.0,
    )
    l4_plan = rt.router.explain(l4_overflow_spec)
    assert l4_plan.selected is not None
    assert l4_plan.selected.provider == "gcp_vm"
    assert l4_plan.selected.sku == "gcp-l4"

    rt.ledger.mark_pool_exhausted("gcp-cash", future_exhaust)
    l4_hf_plan = rt.router.explain(l4_overflow_spec)
    assert l4_hf_plan.selected is not None
    assert l4_hf_plan.selected.provider == "hf_jobs"
    assert l4_hf_plan.selected.sku == "hf-l4"
