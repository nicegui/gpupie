from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

from gpupie.bootstrap import (
    BootstrapConfig,
    DataStageItem,
    build_bootstrap_wrapper_cmd,
    parse_bootstrap_config,
)
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    EnvRef,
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
    UsageEvent,
    utc_now,
)
from gpupie.router import Router
from gpupie.runner import JobRunner, QueueScheduler
from gpupie.telemetry_advisor import WebhookNotifier


class _StubProvider:
    def __init__(
        self,
        name: str = "colab",
        pool: str = "colab-cu",
        sku: str = "colab-t4",
        gpu: str = "t4",
        vram_gb: int = 16,
        units_per_hour: float = 2.0,
        exit_code: int = 0,
        elapsed_sec: float = 18.0,
        telemetry: dict[str, float] | None = None,
    ) -> None:
        self.name = name
        self.pool = pool
        self.sku = sku
        self.gpu = gpu
        self.vram_gb = vram_gb
        self.units_per_hour = units_per_hour
        self.exit_code = exit_code
        self.elapsed_sec = elapsed_sec
        self.telemetry = telemetry or {}
        self.received_specs: list[JobSpec] = []

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=2,
            skus=[
                SkuSpec(
                    sku=self.sku,
                    pool=self.pool,
                    gpu=self.gpu,
                    vram_gb=self.vram_gb,
                    cpu_cores=4,
                    mem_gb=16,
                    units_per_hour=self.units_per_hour,
                )
            ],
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Reject(provider=self.name, reason=RejectReason.UNSUPPORTED)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.received_specs.append(spec.model_copy(deep=True))
        return Handle(
            provider=self.name,
            sku=self.sku,
            pool=self.pool,
            job_id=spec.job_id,
            attempt=int(spec.extra.get("_attempt", 1)),
            remote_id=f"{self.name}-{spec.job_id}",
        )

    def poll(self, h: Handle) -> AttemptStatus:
        if self.exit_code == 0:
            return AttemptStatus(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=self.elapsed_sec,
                telemetry=dict(self.telemetry),
            )
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=self.exit_code,
            elapsed_sec=self.elapsed_sec,
            telemetry=dict(self.telemetry),
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        return "stub output"

    def fetch_outputs(self, h: Handle, dest: str) -> list[str]:
        return []

    def cancel(self, h: Handle) -> None:
        return

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


class _FakeHttpResponse:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _recording_notifier(url: str = "https://hooks.example.com/gpupie") -> tuple[WebhookNotifier, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def _opener(req: Any, timeout: float = 5.0) -> _FakeHttpResponse:
        body = json.loads(req.data.decode("utf-8"))
        calls.append({"url": req.full_url, "timeout": timeout, "payload": body})
        return _FakeHttpResponse(status=200)

    return WebhookNotifier(webhook_url=url, opener=_opener), calls


def test_parse_bootstrap_config_provider_rules_and_data_stage() -> None:
    spec = JobSpec(
        entry=["python", "train.py"],
        env=EnvRef(packages=["torch", "lightgbm"]),
    )

    assert parse_bootstrap_config(spec, provider_name="modal") is None
    assert parse_bootstrap_config(spec, provider_name="local") is None

    local_opt_in = spec.model_copy(update={"extra": {"install_packages_local": True}})
    cfg_local = parse_bootstrap_config(local_opt_in, provider_name="local")
    assert cfg_local is not None
    assert cfg_local.packages == ["torch", "lightgbm"]

    for provider_name in ("colab", "gcp_vm", "modelscope", "kaggle", "hf_jobs"):
        cfg = parse_bootstrap_config(spec, provider_name=provider_name)
        assert cfg is not None
        assert cfg.packages == ["torch", "lightgbm"]
        assert cfg.data_stage == []

    stage_spec = JobSpec(
        entry=["python", "train.py"],
        env=EnvRef(packages=["numpy"]),
        extra={
            "data_stage": [
                {"remote": "gdrive:datasets/train", "dest": "/tmp/train", "force": True},
                "/data/local_a -> /tmp/local_a",
            ],
            "max_parallel_stage": 2,
        },
    )
    cfg_modal = parse_bootstrap_config(stage_spec, provider_name="modal")
    assert cfg_modal is not None
    assert cfg_modal.packages == []
    assert cfg_modal.max_parallel_stage == 2
    assert cfg_modal.data_stage == [
        DataStageItem(remote="gdrive:datasets/train", dest="/tmp/train", force=True),
        DataStageItem(remote="/data/local_a", dest="/tmp/local_a", force=False),
    ]


def test_build_bootstrap_wrapper_cmd_data_stage_parallel_cache_force_and_fail_fast(tmp_path: Path) -> None:
    src_a = tmp_path / "src_a"
    src_a.mkdir()
    (src_a / "a.txt").write_text("alpha-v1", encoding="utf-8")

    src_b = tmp_path / "src_b"
    src_b.mkdir()
    (src_b / "b.txt").write_text("beta-v1", encoding="utf-8")

    src_file = tmp_path / "single.txt"
    src_file.write_text("single-v1", encoding="utf-8")

    dest_a = tmp_path / "dest_a"
    dest_b = tmp_path / "dest_b"
    dest_file = tmp_path / "nested" / "single.txt"

    cfg = BootstrapConfig(
        packages=[],
        data_stage=[
            DataStageItem(remote=str(src_a), dest=str(dest_a), force=False),
            DataStageItem(remote=str(src_b), dest=str(dest_b), force=False),
            DataStageItem(remote=str(src_file), dest=str(dest_file), force=False),
        ],
        max_parallel_stage=2,
    )
    cmd = build_bootstrap_wrapper_cmd([sys.executable, "-c", "import sys; sys.exit(7)"], cfg)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 7
    assert (dest_a / "a.txt").read_text(encoding="utf-8") == "alpha-v1"
    assert (dest_b / "b.txt").read_text(encoding="utf-8") == "beta-v1"
    assert dest_file.read_text(encoding="utf-8") == "single-v1"

    (src_a / "a.txt").write_text("alpha-v2", encoding="utf-8")
    (src_b / "b.txt").write_text("beta-v2", encoding="utf-8")

    cfg_skip_and_force = BootstrapConfig(
        packages=[],
        data_stage=[
            DataStageItem(remote=str(src_a), dest=str(dest_a), force=False),
            DataStageItem(remote=str(src_b), dest=str(dest_b), force=True),
        ],
        max_parallel_stage=2,
    )
    cmd2 = build_bootstrap_wrapper_cmd([sys.executable, "-c", "print('ok')"], cfg_skip_and_force)
    proc2 = subprocess.run(cmd2, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0
    assert (dest_a / "a.txt").read_text(encoding="utf-8") == "alpha-v1"
    assert (dest_b / "b.txt").read_text(encoding="utf-8") == "beta-v2"

    ran_marker = tmp_path / "entry_ran"
    cfg_missing = BootstrapConfig(
        packages=[],
        data_stage=[DataStageItem(remote=str(tmp_path / "does_not_exist"), dest=str(tmp_path / "out_missing"))],
    )
    cmd_fail = build_bootstrap_wrapper_cmd(
        [sys.executable, "-c", f"from pathlib import Path; Path({str(ran_marker)!r}).write_text('ran')"],
        cfg_missing,
    )
    proc_fail = subprocess.run(cmd_fail, capture_output=True, text=True, check=False)
    assert proc_fail.returncode != 0
    assert not ran_marker.exists()


def test_build_bootstrap_wrapper_cmd_package_cache_marker_skips_reinstall(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    install_log = tmp_path / "uv_calls.log"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        f"#!/bin/sh\necho \"$@\" >> {install_log}\nexit 0\n",
        encoding="utf-8",
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)

    cache_dir = tmp_path / "cache"
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["GPUPIE_CACHE_DIR"] = str(cache_dir)

    cfg1 = BootstrapConfig(packages=["scipy", "numpy"])
    cmd1 = build_bootstrap_wrapper_cmd([sys.executable, "-c", "print('run1')"], cfg1)
    assert cmd1[:2] == ["bash", "-lc"]
    proc1 = subprocess.run(["bash", "-c", cmd1[2]], env=env, capture_output=True, text=True, check=False)
    assert proc1.returncode == 0
    assert "run1" in proc1.stdout
    lines_after_first = install_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_after_first) == 1
    assert "pip install -q scipy numpy" in lines_after_first[0]

    cfg2 = BootstrapConfig(packages=["numpy", "scipy"])
    cmd2 = build_bootstrap_wrapper_cmd([sys.executable, "-c", "print('run2')"], cfg2)
    assert cmd2[:2] == ["bash", "-lc"]
    proc2 = subprocess.run(["bash", "-c", cmd2[2]], env=env, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0
    assert "run2" in proc2.stdout
    lines_after_second = install_log.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_after_second) == 1


def test_build_bootstrap_wrapper_cmd_falls_back_when_cache_dir_unwritable(tmp_path: Path) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IXUSR)

    ro_parent = tmp_path / "ro"
    ro_parent.mkdir()
    ro_parent.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        env = dict(os.environ)
        env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
        env["GPUPIE_CACHE_DIR"] = str(ro_parent / "cache")
        cfg = BootstrapConfig(packages=["numpy"])
        cmd = build_bootstrap_wrapper_cmd([sys.executable, "-c", "print('fallback_ok')"], cfg)
        proc = subprocess.run(["bash", "-c", cmd[2]], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert "fallback_ok" in proc.stdout
    finally:
        ro_parent.chmod(stat.S_IRWXU)


def test_runner_bootstrap_wraps_after_checkpoint_without_mutating_spec(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    ledger.upsert_pool(Pool(name="colab-cu", provider="colab", unit="cu", granted=100.0))
    provider = _StubProvider(name="colab", pool="colab-cu", sku="colab-t4")
    router = Router([provider], ledger)
    runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs")

    original_entry = ["python3", "train.py", "--epochs", "2"]
    spec = JobSpec(
        job_id="job-wrap-order",
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        env=EnvRef(packages=["einops"]),
        entry=list(original_entry),
        extra={
            "checkpoint_remote": str(tmp_path / "ckpt_remote"),
            "data_stage": [f"{tmp_path / 'src'} -> {tmp_path / 'dst'}"],
        },
    )
    result = runner.run(spec)
    assert result.status == "ok"
    assert spec.entry == original_entry

    launched = provider.received_specs[0]
    assert launched.entry[:2] == ["bash", "-lc"]
    outer_script = launched.entry[2]
    assert "_GPUPIE_PIP_MARKER" in outer_script
    assert "_gpupie_stage_item" in outer_script
    assert "exec bash -lc" in outer_script
    assert "MAGPIE_CKPT_REMOTE" in outer_script


def test_runner_and_scheduler_webhook_notifications_and_dedup(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GPUPIE_NOTIFY_ALL", raising=False)
    ledger = Ledger(tmp_path / "ledger.db")
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=100.0,
            used_metered=82.0,
            safety_cap_ratio=0.9,
        )
    )
    provider = _StubProvider(
        name="colab",
        pool="colab-cu",
        sku="colab-t4",
        gpu="t4",
        vram_gb=16,
        units_per_hour=2.0,
        elapsed_sec=36.0,
        telemetry={"gpu_util_avg": 78.5},
    )
    notifier, calls = _recording_notifier()
    router = Router([provider], ledger)
    runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs", notifier=notifier)

    spec_notify = JobSpec(
        job_id="job-notify-ok",
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        entry=["python", "eval.py"],
        extra={"notify": True},
    )
    res_ok = runner.run(spec_notify)
    assert res_ok.status == "ok"
    assert len(calls) == 1
    payload = calls[0]["payload"]
    assert payload["event"] == "job_completed"
    assert "job-notify-ok" in payload["text"]
    assert "colab/colab-t4" in payload["text"]
    assert "gpu_util_avg=78.5%" in payload["text"]
    assert payload["data"]["gpu_util_avg"] == 78.5

    provider.telemetry = {"gpu_util_avg": 1.0}
    idle_spec = JobSpec(
        job_id="job-idle-seed",
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
        entry=["python", "cpu_only_script.py"],
        extra={"auto_downgrade_idle_gpu": False},
    )
    ledger.create_job(idle_spec)
    for idx in (1, 2):
        ledger.record_attempt(
            AttemptRecord(
                job_id=idle_spec.job_id,
                attempt=idx,
                provider="colab",
                sku="colab-t4",
                pool="colab-cu",
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=30.0,
                gpu_util_avg=1.2,
            )
        )

    t0 = utc_now()
    runner.run(
        JobSpec(
            job_id="job-idle-1",
            resources=ResourceReq(gpu="t4", min_vram_gb=16),
            entry=["python", "cpu_only_script.py"],
            extra={"auto_downgrade_idle_gpu": False},
        ),
        now=t0,
    )
    idle_events = [c for c in calls if c["payload"]["event"] == "idle_gpu"]
    assert len(idle_events) == 1
    assert "cpu_only_script.py" in idle_events[0]["payload"]["text"]

    runner.run(
        JobSpec(
            job_id="job-idle-2",
            resources=ResourceReq(gpu="t4", min_vram_gb=16),
            entry=["python", "cpu_only_script.py"],
            extra={"auto_downgrade_idle_gpu": False},
        ),
        now=t0 + timedelta(hours=1),
    )
    idle_events = [c for c in calls if c["payload"]["event"] == "idle_gpu"]
    assert len(idle_events) == 1

    runner.run(
        JobSpec(
            job_id="job-idle-3",
            resources=ResourceReq(gpu="t4", min_vram_gb=16),
            entry=["python", "cpu_only_script.py"],
            extra={"auto_downgrade_idle_gpu": False},
        ),
        now=t0 + timedelta(hours=7),
    )
    idle_events = [c for c in calls if c["payload"]["event"] == "idle_gpu"]
    assert len(idle_events) == 2

    scheduler = QueueScheduler(runner)
    scheduler.tick_once(reconcile_usage=True)
    low_pool_events = [c for c in calls if c["payload"]["event"] == "low_pool_quota"]
    assert len(low_pool_events) == 1
    assert low_pool_events[0]["payload"]["data"]["pool"] == "colab-cu"

    scheduler.tick_once(reconcile_usage=True)
    low_pool_events = [c for c in calls if c["payload"]["event"] == "low_pool_quota"]
    assert len(low_pool_events) == 1


def test_zero_webhook_calls_when_env_unset(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("GPUPIE_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("GPUPIE_NOTIFY_ALL", raising=False)

    called = False

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("webhook opener should not be called when URL is unset")

    notifier = WebhookNotifier(opener=_fail_if_called)
    assert notifier.webhook_url is None

    ledger = Ledger(tmp_path / "ledger.db")
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=100.0,
            used_metered=85.0,
            safety_cap_ratio=0.9,
        )
    )
    provider = _StubProvider(name="colab", pool="colab-cu", sku="colab-t4", telemetry={"gpu_util_avg": 1.0})
    router = Router([provider], ledger)
    runner = JobRunner(router, ledger, outputs_root=tmp_path / "outputs", notifier=notifier)

    for idx in range(3):
        res = runner.run(
            JobSpec(
                job_id=f"job-noop-{idx}",
                resources=ResourceReq(gpu="t4", min_vram_gb=16),
                entry=["python", "noop.py"],
                extra={"notify": True, "auto_downgrade_idle_gpu": False},
            )
        )
        assert res.status == "ok"

    scheduler = QueueScheduler(runner)
    scheduler.tick_once(reconcile_usage=True)
    assert called is False
