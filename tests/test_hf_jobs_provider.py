from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    CodeRef,
    FailureClass,
    JobSpec,
    Pool,
    Provider,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
    SlotState,
)
from gpupie.providers.hf_jobs import (
    HF_JOBS_MAX_RUNTIME_MINUTES,
    HF_JOBS_OUTPUT_MARKER_BEGIN,
    HF_JOBS_OUTPUT_MARKER_END,
    CommandResult,
    CommandRunner,
    HFJobsAuthError,
    HFJobsProvider,
    compute_hf_timeout_minutes,
    resolve_hf_token,
)
from gpupie.router import Router


class FakeCommandRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, str] | None]] = []
        self.next_job_id = "hfjob-abc123"
        self.inspect_sequence: dict[str, list[dict[str, Any]]] = {}
        self.logs_by_id: dict[str, str] = {}
        self.ps_jobs: list[dict[str, Any]] = []
        self.cancelled_ids: list[str] = []
        self.rclone_files: dict[str, dict[str, bytes]] = {}

    def run(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        self.calls.append((list(args), dict(env) if env is not None else None))
        if args[:3] == ["hf", "jobs", "run"]:
            return CommandResult(
                returncode=0,
                stdout=f"Job started with ID: {self.next_job_id}\nhttps://huggingface.co/jobs/demo/{self.next_job_id}\n",
            )
        if args[:3] == ["hf", "jobs", "inspect"]:
            job_id = args[3]
            seq = self.inspect_sequence.get(job_id, [])
            if len(seq) > 1:
                payload = seq.pop(0)
            elif seq:
                payload = seq[0]
            else:
                payload = {"id": job_id, "status": {"stage": "RUNNING"}}
            return CommandResult(returncode=0, stdout=json.dumps([payload]))
        if args[:3] == ["hf", "jobs", "logs"]:
            job_id = args[3]
            return CommandResult(returncode=0, stdout=self.logs_by_id.get(job_id, ""))
        if args[:3] == ["hf", "jobs", "cancel"]:
            job_id = args[3]
            self.cancelled_ids.append(job_id)
            return CommandResult(returncode=0, stdout=f"Cancelled {job_id}\n")
        if args[:3] == ["hf", "jobs", "ps"]:
            return CommandResult(returncode=0, stdout=json.dumps(self.ps_jobs))
        if args[:2] == ["rclone", "copy"] and len(args) >= 4:
            remote_src, local_dest = args[2], Path(args[3])
            for rel, content in self.rclone_files.get(remote_src, {}).items():
                target = local_dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            return CommandResult(returncode=0, stdout="")
        return CommandResult(returncode=1, stderr=f"unexpected command: {args}")


def _hf_cash_pool(*, granted: float = 100.0, used_metered: float = 0.0) -> Pool:
    return Pool(
        name="hf-cash",
        provider="hf_jobs",
        unit="usd",
        granted=granted,
        used_metered=used_metered,
        safety_cap_ratio=0.9,
        cash_equiv_rate=1.0,
        is_cash=True,
    )


def _extract_env_flags(args: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    i = 0
    while i < len(args):
        if args[i] == "--env" and i + 1 < len(args):
            key, value = args[i + 1].split("=", 1)
            parsed[key] = value
            i += 2
        else:
            i += 1
    return parsed


def test_capabilities_and_protocol_conformance(tmp_path: Path) -> None:
    runner = FakeCommandRunner()
    assert isinstance(runner, CommandRunner)

    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")
    assert isinstance(provider, Provider)
    assert provider.name == "hf_jobs"
    assert provider.pool_name == "hf-cash"

    caps = provider.capabilities()
    assert caps.provider == "hf_jobs"
    assert caps.trust_class == "private"
    assert caps.max_slots == 4
    assert caps.supports_checkpoint is True

    by_sku = {sku.sku: sku for sku in caps.skus}
    expected = {
        "hf-t4": ("t4", 16, 1, 4.0, 15.0, 0.40, 0.6, "t4-small"),
        "hf-t4-medium": ("t4", 16, 1, 8.0, 30.0, 0.60, 0.65, "t4-medium"),
        "hf-l4": ("l4", 24, 1, 8.0, 30.0, 0.80, 1.0, "l4x1"),
        "hf-l4x4": ("l4", 24, 4, 48.0, 186.0, 3.80, 1.0, "l4x4"),
        "hf-a10g": ("a10", 24, 1, 4.0, 15.0, 1.00, 1.1, "a10g-small"),
        "hf-a10g-large": ("a10g", 24, 1, 12.0, 46.0, 1.50, 1.15, "a10g-large"),
        "hf-a10g-largex2": ("a10g", 24, 2, 24.0, 92.0, 3.00, 1.15, "a10g-largex2"),
        "hf-a10g-largex4": ("a10g", 24, 4, 48.0, 184.0, 5.00, 1.15, "a10g-largex4"),
        "hf-l40s": ("l40s", 48, 1, 8.0, 62.0, 1.80, 1.7, "l40sx1"),
        "hf-l40sx4": ("l40s", 48, 4, 48.0, 384.0, 8.30, 1.7, "l40sx4"),
        "hf-a100-large": ("a100-80", 80, 1, 12.0, 142.0, 2.50, 2.5, "a100-large"),
    }
    assert set(by_sku) == set(expected)

    for sku_name, (gpu, vram_gb, gpus, cpu_cores, mem_gb, rate, speed_factor, flavor) in expected.items():
        sku = by_sku[sku_name]
        assert sku.pool == "hf-cash"
        assert sku.gpu == gpu
        assert sku.vram_gb == vram_gb
        assert sku.gpus == gpus
        assert sku.cpu_cores == pytest.approx(cpu_cores)
        assert sku.mem_gb == pytest.approx(mem_gb)
        assert sku.units_per_hour == pytest.approx(rate)
        assert sku.speed_factor == pytest.approx(speed_factor)
        assert sku.max_runtime_minutes == HF_JOBS_MAX_RUNTIME_MINUTES
        assert sku.extra["flavor"] == flavor
        assert sku.extra["unit"] == "usd"


def test_quote_skus_vram_reject_and_cash_cap(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    provider = HFJobsProvider(runner=FakeCommandRunner(), token_path=tmp_path / "missing_token")
    state = QuotaState(pools={"hf-cash": _hf_cash_pool()})

    cash_blocked_spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=60,
        max_cash_usd=0.0,
    )
    rejected_cash = provider.quote(cash_blocked_spec, state, now=now)
    assert isinstance(rejected_cash, Reject)
    assert rejected_cash.reason == RejectReason.CASH_CAP

    for gpu, min_vram, expected_sku, expected_flavor in (
        ("t4", 16, "hf-t4", "t4-small"),
        ("l4", 24, "hf-l4", "l4x1"),
        ("a10", 24, "hf-a10g", "a10g-small"),
        ("l40s", 48, "hf-l40s", "l40sx1"),
    ):
        spec = JobSpec(
            entry=["python", "train.py"],
            resources=ResourceReq(gpu=gpu, min_vram_gb=min_vram),
            max_minutes=60,
            max_cash_usd=5.0,
        )
        quote = provider.quote(spec, state, now=now)
        assert isinstance(quote, Quote)
        assert quote.provider == "hf_jobs"
        assert quote.pool == "hf-cash"
        assert quote.sku == expected_sku
        assert quote.extra["flavor"] == expected_flavor
        assert 0.0 < quote.est_cash_usd <= 5.0
        assert quote.shadow_cost_usd == pytest.approx(quote.est_cash_usd)

    a100_quote = provider.quote(
        JobSpec(
            entry=["python", "train.py"],
            resources=ResourceReq(min_vram_gb=80),
            max_minutes=60,
            max_cash_usd=20.0,
        ),
        state,
        now=now,
    )
    assert isinstance(a100_quote, Quote)
    assert a100_quote.sku == "hf-a100-large"
    assert a100_quote.extra["flavor"] == "a100-large"

    vram_spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(min_vram_gb=120),
        max_minutes=60,
        max_cash_usd=20.0,
    )
    rejected_vram = provider.quote(vram_spec, state, now=now)
    assert isinstance(rejected_vram, Reject)
    assert rejected_vram.reason == RejectReason.VRAM

    full_slots_state = QuotaState(
        pools={"hf-cash": _hf_cash_pool()},
        slots={"hf_jobs": SlotState(provider="hf_jobs", active=4, limit=4)},
    )
    rejected_slots = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4"), max_cash_usd=5.0),
        full_slots_state,
        now=now,
    )
    assert isinstance(rejected_slots, Reject)
    assert rejected_slots.reason == RejectReason.NO_SLOT


def test_timeout_clamping() -> None:
    assert compute_hf_timeout_minutes(0) == 1
    assert compute_hf_timeout_minutes(-5) == 1
    assert compute_hf_timeout_minutes(120) == 120
    assert compute_hf_timeout_minutes(1440) == 1440
    assert compute_hf_timeout_minutes(5000) == 1440


def test_launch_poll_logs_cancel_lifecycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")
    runner = FakeCommandRunner()
    runner.next_job_id = "67c0ffee1234567890abcdef"
    runner.inspect_sequence[runner.next_job_id] = [
        {"id": runner.next_job_id, "status": {"stage": "RUNNING"}, "elapsed_sec": 45.0},
        {"id": runner.next_job_id, "status": {"stage": "COMPLETED", "exit_code": 0}, "elapsed_sec": 180.0},
    ]
    runner.logs_by_id[runner.next_job_id] = "line1\nline2\nline3\nline4\n"

    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")
    spec = JobSpec(
        job_id="job-hf-001",
        entry=["python", "train.py", "--epochs", "5"],
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=120,
        max_cash_usd=5.0,
        extra={"_attempt": 2},
    )

    handle = provider.launch(spec)
    assert handle.provider == "hf_jobs"
    assert handle.sku == "hf-l4"
    assert handle.pool == "hf-cash"
    assert handle.remote_id == "67c0ffee1234567890abcdef"
    assert handle.attempt == 2

    launch_args, launch_env = runner.calls[0]
    assert launch_env == {"HF_TOKEN": "hf_test_token_123"}
    assert launch_args[:4] == ["hf", "jobs", "run", "--detach"]
    flavor_idx = launch_args.index("--flavor")
    assert launch_args[flavor_idx + 1] == "l4x1"
    timeout_idx = launch_args.index("--timeout")
    assert launch_args[timeout_idx + 1] == "120m"
    assert launch_args[-4:] == ["python", "train.py", "--epochs", "5"]

    env_flags = _extract_env_flags(launch_args)
    assert env_flags["MAGPIE_IN"] == "/workspace/in"
    assert env_flags["MAGPIE_OUT"] == "/workspace/out"
    assert env_flags["MAGPIE_CKPT"] == "/workspace/ckpt"
    assert env_flags["MAGPIE_JOB_ID"] == "job-hf-001"
    assert env_flags["MAGPIE_ATTEMPT"] == "2"
    assert env_flags["MAGPIE_DEADLINE"].isdigit()

    status_running = provider.poll(handle)
    assert status_running.state == AttemptState.RUNNING
    assert status_running.elapsed_sec == pytest.approx(45.0)
    assert provider.reconcile_usage() == []

    status_done = provider.poll(handle)
    assert status_done.state == AttemptState.SUCCEEDED
    assert status_done.exit_code == 0
    assert status_done.elapsed_sec == pytest.approx(180.0)

    usage_events = provider.reconcile_usage()
    assert len(usage_events) == 1
    assert usage_events[0].pool == "hf-cash"
    assert usage_events[0].provider == "hf_jobs"
    assert usage_events[0].sku == "hf-l4"
    assert usage_events[0].unit == "usd"
    assert usage_events[0].units > 0.0
    assert provider.reconcile_usage() == []

    log_tail = provider.logs(handle, tail=2)
    assert log_tail == "line3\nline4"

    out_dir = tmp_path / "outputs"
    assert provider.fetch_outputs(handle, str(out_dir)) == []
    assert out_dir.is_dir()

    provider.cancel(handle)
    assert runner.cancelled_ids == ["67c0ffee1234567890abcdef"]


def test_missing_token_raises_auth_error_and_token_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    missing_path = tmp_path / "no_token"
    assert resolve_hf_token(token_path=missing_path) is None

    provider = HFJobsProvider(runner=FakeCommandRunner(), token_path=missing_path)
    spec = JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="t4"), max_cash_usd=2.0)

    with pytest.raises(HFJobsAuthError) as exc_info:
        provider.launch(spec)
    assert exc_info.value.provider_signal == "auth_missing_credentials"
    assert classify_failure(None, "", exc_info.value.provider_signal) == FailureClass.AUTH

    token_file = tmp_path / "token"
    token_file.write_text("hf_from_cache_file\n", encoding="utf-8")
    assert resolve_hf_token(token_path=token_file) == "hf_from_cache_file"

    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_from_legacy_env")
    assert resolve_hf_token(token_path=token_file) == "hf_from_legacy_env"

    monkeypatch.setenv("HF_TOKEN", "hf_from_primary_env")
    assert resolve_hf_token(token_path=token_file) == "hf_from_primary_env"


def test_reap_orphans_cancels_stale_untracked_jobs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_orphan")
    runner = FakeCommandRunner()
    runner.next_job_id = "job-tracked-live"

    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")
    spec = JobSpec(
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="t4"),
        max_minutes=30,
        max_cash_usd=2.0,
    )
    provider.launch(spec)

    runner.ps_jobs = [
        {"id": "job-tracked-live", "status": {"stage": "RUNNING"}},
        {"id": "job-orphan-1", "status": {"stage": "RUNNING"}},
        {"id": "job-orphan-2", "status": {"stage": "PENDING"}},
        {"id": "job-already-done", "status": {"stage": "COMPLETED"}},
    ]

    reaped = provider.reap_orphans()
    assert reaped == ["job-orphan-1", "job-orphan-2"]
    assert runner.cancelled_ids == ["job-orphan-1", "job-orphan-2"]


def test_hf_jobs_high_cpu_ram_and_multi_gpu_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    runner = FakeCommandRunner()
    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")
    state = QuotaState(pools={"hf-cash": _hf_cash_pool(granted=500.0)})

    cases = [
        (ResourceReq(gpu="t4", cpu=8, mem_gb=24), "hf-t4-medium", "t4-medium"),
        (ResourceReq(gpu="a10g", cpu=12, mem_gb=40), "hf-a10g-large", "a10g-large"),
        (ResourceReq(gpu="a10g", gpus=2), "hf-a10g-largex2", "a10g-largex2"),
        (ResourceReq(gpu="a10g", gpus=4, cpu=48), "hf-a10g-largex4", "a10g-largex4"),
        (ResourceReq(gpu="l4", gpus=4), "hf-l4x4", "l4x4"),
        (ResourceReq(gpu="l40s", gpus=4, mem_gb=300), "hf-l40sx4", "l40sx4"),
        (ResourceReq(gpu="a100-80", mem_gb=120), "hf-a100-large", "a100-large"),
    ]
    for req, expected_sku, expected_flavor in cases:
        spec = JobSpec(entry=["python", "train.py"], resources=req, max_minutes=60, max_cash_usd=20.0)
        q = provider.quote(spec, state, now=now)
        assert isinstance(q, Quote)
        assert q.sku == expected_sku
        assert q.extra["flavor"] == expected_flavor

    rej_cpu = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="t4", cpu=16), max_cash_usd=20.0),
        state,
        now=now,
    )
    assert isinstance(rej_cpu, Reject)
    assert rej_cpu.reason == RejectReason.INSUFFICIENT_CPU

    rej_mem = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="t4", mem_gb=64), max_cash_usd=20.0),
        state,
        now=now,
    )
    assert isinstance(rej_mem, Reject)
    assert rej_mem.reason == RejectReason.INSUFFICIENT_MEM

    ledger = Ledger(db_path=tmp_path / "hf_router.db")
    ledger.upsert_pool(_hf_cash_pool(granted=500.0))
    router = Router(providers=[provider], ledger=ledger)
    plan = router.explain(
        JobSpec(
            entry=["python", "train.py"],
            resources=ResourceReq(gpu="a10g", gpus=2, cpu=20, mem_gb=80),
            max_minutes=60,
            max_cash_usd=20.0,
        ),
        now=now,
    )
    assert plan.selected is not None
    assert plan.selected.sku == "hf-a10g-largex2"

    monkeypatch.setenv("HF_TOKEN", "hf_test_multi")
    handle = provider.launch(
        JobSpec(
            entry=["python", "train.py"],
            resources=ResourceReq(gpu="a10g", gpus=2, cpu=20, mem_gb=80),
            max_minutes=60,
            max_cash_usd=20.0,
        )
    )
    assert handle.sku == "hf-a10g-largex2"
    launch_args, _ = runner.calls[-1]
    assert launch_args[launch_args.index("--flavor") + 1] == "a10g-largex2"


def test_hf_a10g_alias_matches_a10_and_a10g(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    runner = FakeCommandRunner()
    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")
    state = QuotaState(pools={"hf-cash": _hf_cash_pool(granted=500.0)})

    for requested_gpu in ("a10", "a10g"):
        q = provider.quote(
            JobSpec(
                entry=["python", "train.py"],
                resources=ResourceReq(gpu=requested_gpu, min_vram_gb=24),
                max_minutes=60,
                max_cash_usd=10.0,
            ),
            state,
            now=now,
        )
        assert isinstance(q, Quote)
        assert q.sku == "hf-a10g"
        assert q.extra["flavor"] == "a10g-small"

    q_multi_a10 = provider.quote(
        JobSpec(
            entry=["python", "train.py"],
            resources=ResourceReq(gpu="a10", gpus=2),
            max_minutes=60,
            max_cash_usd=10.0,
        ),
        state,
        now=now,
    )
    assert isinstance(q_multi_a10, Quote)
    assert q_multi_a10.sku == "hf-a10g-largex2"

    monkeypatch.setenv("HF_TOKEN", "hf_test_a10_alias")
    for requested_gpu in ("a10", "a10g"):
        handle = provider.launch(
            JobSpec(
                entry=["python", "train.py"],
                resources=ResourceReq(gpu=requested_gpu, min_vram_gb=24),
                max_minutes=30,
                max_cash_usd=5.0,
                extra={"skip_code_bundle": True},
            )
        )
        assert handle.sku == "hf-a10g"
        launch_args, _ = runner.calls[-1]
        assert launch_args[launch_args.index("--flavor") + 1] == "a10g-small"


def test_hf_jobs_code_and_rclone_staging_and_wrapper_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_staging")
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "run.py").write_text(
        "\n".join(
            [
                "import json, os, pathlib, stat",
                "rclone_path = os.environ['RCLONE_CONFIG']",
                "assert stat.S_IMODE(os.stat(rclone_path).st_mode) == 0o600",
                "assert 'hf_rclone_secret' in pathlib.Path(rclone_path).read_text(encoding='utf-8')",
                "out_dir = pathlib.Path(os.environ['MAGPIE_OUT'])",
                "(out_dir / 'metrics.json').write_text(json.dumps({'acc': 0.99}), encoding='utf-8')",
                "pathlib.Path('results').mkdir(exist_ok=True)",
                "pathlib.Path('results/summary.json').write_text(json.dumps({'ok': True}), encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )
    rclone_file = tmp_path / "rclone.conf"
    rclone_file.write_text("[gdrive]\ntoken = hf_rclone_secret\n", encoding="utf-8")

    runner = FakeCommandRunner()
    runner.next_job_id = "hfjob-staged-1"
    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")

    spec = JobSpec(
        job_id="job-hf-stage",
        entry=[sys.executable, "scripts/run.py"],
        code=CodeRef(uri=str(repo)),
        resources=ResourceReq(gpu="a10g", min_vram_gb=24),
        max_minutes=30,
        max_cash_usd=5.0,
        extra={
            "rclone_config_path": str(rclone_file),
            "pull_globs": ["results/*.json"],
        },
    )
    handle = provider.launch(spec)
    assert handle.extra["code_staged"] is True
    assert handle.extra["rclone_staged"] is True

    launch_args, _ = runner.calls[0]
    env_flags = _extract_env_flags(launch_args)
    assert "GPUPIE_CODE_BUNDLE_B64" in env_flags
    assert "GPUPIE_RCLONE_CONF_B64" in env_flags
    assert env_flags["GPUPIE_PULL_GLOBS"] == '["results/*.json"]'

    bundle_raw = base64.b64decode(env_flags["GPUPIE_CODE_BUNDLE_B64"])
    with tarfile.open(fileobj=io.BytesIO(bundle_raw), mode="r:gz") as tf:
        assert "scripts/run.py" in tf.getnames()
    assert base64.b64decode(env_flags["GPUPIE_RCLONE_CONF_B64"]) == rclone_file.read_bytes()

    wrapper_idx = launch_args.index("-c")
    wrapper_code = launch_args[wrapper_idx + 1]
    run_env = dict(env_flags)
    run_env["GPUPIE_CODE_DIR"] = str(tmp_path / "sim_code")
    run_env["MAGPIE_IN"] = str(tmp_path / "sim_in")
    run_env["MAGPIE_OUT"] = str(tmp_path / "sim_out")
    run_env["MAGPIE_CKPT"] = str(tmp_path / "sim_ckpt")
    rclone_tmp = tmp_path / "sim_rclone.conf"
    run_env["GPUPIE_RCLONE_CONF_PATH"] = str(rclone_tmp)

    proc = subprocess.run(
        [sys.executable, "-c", wrapper_code, sys.executable, "scripts/run.py"],
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not rclone_tmp.exists()
    assert HF_JOBS_OUTPUT_MARKER_BEGIN in proc.stdout

    runner.logs_by_id[handle.remote_id] = proc.stdout
    dest = tmp_path / "fetched_outputs"
    pulled = provider.fetch_outputs(handle, str(dest))
    assert pulled == ["metrics.json", "results/summary.json"]
    assert json.loads((dest / "metrics.json").read_text(encoding="utf-8")) == {"acc": 0.99}
    assert json.loads((dest / "results" / "summary.json").read_text(encoding="utf-8")) == {"ok": True}

    skip_handle = provider.launch(
        JobSpec(
            job_id="job-hf-skip",
            entry=["python", "train.py"],
            code=CodeRef(uri=str(repo)),
            resources=ResourceReq(gpu="t4"),
            max_minutes=30,
            max_cash_usd=5.0,
            extra={"skip_code_bundle": True},
        )
    )
    assert skip_handle.extra["code_staged"] is False
    skip_args, _ = runner.calls[-1]
    assert "GPUPIE_CODE_BUNDLE_B64" not in _extract_env_flags(skip_args)


def test_hf_jobs_fetch_outputs_traversal_rejection_and_rclone_pull(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_outputs")
    runner = FakeCommandRunner()
    runner.next_job_id = "hfjob-inline-1"
    provider = HFJobsProvider(runner=runner, token_path=tmp_path / "missing_token")

    handle = provider.launch(
        JobSpec(
            job_id="job-hf-inline",
            entry=["python", "train.py"],
            resources=ResourceReq(gpu="t4"),
            max_minutes=30,
            max_cash_usd=5.0,
            extra={"skip_code_bundle": True},
        )
    )
    payload = {
        "nested/report.json": base64.b64encode(b'{"safe": true}').decode("ascii"),
        "../escape.txt": base64.b64encode(b"evil").decode("ascii"),
        "/etc/passwd": base64.b64encode(b"evil2").decode("ascii"),
        "a/../../escape2.txt": base64.b64encode(b"evil3").decode("ascii"),
    }
    runner.logs_by_id[handle.remote_id] = (
        f"training done\n{HF_JOBS_OUTPUT_MARKER_BEGIN}{json.dumps(payload)}{HF_JOBS_OUTPUT_MARKER_END}\n"
    )

    out_dir = tmp_path / "inline_out"
    pulled = provider.fetch_outputs(handle, str(out_dir))
    assert pulled == ["nested/report.json"]
    assert json.loads((out_dir / "nested" / "report.json").read_text(encoding="utf-8")) == {"safe": True}
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "escape2.txt").exists()

    rclone_file = tmp_path / "rclone.conf"
    rclone_file.write_text("[gdrive]\ntoken = tok\n", encoding="utf-8")
    runner.next_job_id = "hfjob-rclone-1"
    runner.rclone_files["gdrive:hf-out/job-rclone"] = {
        "checkpoints/best.txt": b"weights-ok",
        "metrics.csv": b"step,loss\n1,0.1\n",
    }
    rclone_handle = provider.launch(
        JobSpec(
            job_id="job-hf-rclone",
            entry=["python", "train.py"],
            resources=ResourceReq(gpu="t4"),
            max_minutes=30,
            max_cash_usd=5.0,
            extra={
                "skip_code_bundle": True,
                "rclone_config_path": str(rclone_file),
                "rclone_out_remote": "gdrive:hf-out/job-rclone",
            },
        )
    )
    rclone_dest = tmp_path / "rclone_out"
    rclone_pulled = provider.fetch_outputs(rclone_handle, str(rclone_dest))
    assert rclone_pulled == ["checkpoints/best.txt", "metrics.csv"]
    assert (rclone_dest / "checkpoints" / "best.txt").read_bytes() == b"weights-ok"
    rclone_calls = [c for c in runner.calls if c[0][:2] == ["rclone", "copy"]]
    assert len(rclone_calls) == 1
    assert rclone_calls[0][1] == {"RCLONE_CONFIG": str(rclone_file)}
