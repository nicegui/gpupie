from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from gpupie.checkpoint import (
    CheckpointConfig,
    build_checkpoint_wrapper_cmd,
    is_rclone_remote,
    parse_checkpoint_config,
)
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    CodeRef,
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


class NamedLocalProvider(LocalProvider):
    def __init__(
        self,
        provider_name: str,
        runs_root: Path,
        pool_name: str,
        sku_name: str,
        units_per_hour: float,
    ) -> None:
        super().__init__(runs_root=runs_root, pool_name=pool_name, auto_detect=False)
        self.name = provider_name
        self._sku_name = sku_name
        self._units_per_hour = units_per_hour

    def _build_skus(self) -> list[SkuSpec]:
        return [
            SkuSpec(
                sku=self._sku_name,
                pool=self.pool_name,
                gpu="none",
                vram_gb=0,
                gpus=1,
                cpu_cores=4.0,
                mem_gb=16.0,
                max_runtime_minutes=1440,
                units_per_hour=self._units_per_hour,
                setup_sec=0,
                speed_factor=1.0,
            )
        ]


class RecordingProvider:
    def __init__(
        self,
        caps: ProviderCaps,
        exit_code: int = 0,
        provider_signal: str | None = None,
    ) -> None:
        self.name = caps.provider
        self._caps = caps
        self.exit_code = exit_code
        self.provider_signal = provider_signal
        self.received_specs: list[JobSpec] = []

    def capabilities(self) -> ProviderCaps:
        return self._caps

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Reject(provider=self.name, reason=RejectReason.UNSUPPORTED)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.received_specs.append(spec.model_copy(deep=True))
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
            return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=0.2)
        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=self.exit_code,
            provider_signal=self.provider_signal,
            elapsed_sec=0.2,
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        return ""

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        Path(dest).mkdir(parents=True, exist_ok=True)
        return []

    def cancel(self, h: Handle) -> None:
        return None

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


def test_parse_checkpoint_config_defaults_and_expansion() -> None:
    unset_spec = JobSpec(job_id="job-unset", entry=["python", "train.py"])
    assert parse_checkpoint_config(unset_spec) is None

    empty_spec = JobSpec(job_id="job-empty", entry=["python", "train.py"], extra={"checkpoint_remote": "   "})
    assert parse_checkpoint_config(empty_spec) is None

    rclone_spec = JobSpec(
        job_id="job-abc123",
        entry=["python", "train.py"],
        extra={"checkpoint_remote": "gdrive:gpupie/ckpts/{job_id}"},
    )
    cfg = parse_checkpoint_config(rclone_spec)
    assert cfg == CheckpointConfig(
        remote_uri="gdrive:gpupie/ckpts/job-abc123",
        sync_interval_sec=120,
        local_dir="",
    )
    assert is_rclone_remote(cfg.remote_uri) is True

    custom_spec = JobSpec(
        job_id="job-xyz",
        entry=["python", "train.py"],
        extra={
            "checkpoint_remote": "/mnt/nfs/ckpts/{job_id}",
            "checkpoint_sync_interval_sec": 0,
            "checkpoint_dir": "/tmp/custom_ckpt",
        },
    )
    custom_cfg = parse_checkpoint_config(custom_spec)
    assert custom_cfg == CheckpointConfig(
        remote_uri="/mnt/nfs/ckpts/job-xyz",
        sync_interval_sec=1,
        local_dir="/tmp/custom_ckpt",
    )
    assert is_rclone_remote(custom_cfg.remote_uri) is False
    assert is_rclone_remote("/tmp/dir:with:colon") is False
    assert is_rclone_remote("relative/local/dir") is False


def test_build_checkpoint_wrapper_cmd_rclone_and_exit_code_preservation(tmp_path: Path) -> None:
    rclone_cmd = build_checkpoint_wrapper_cmd(
        ["python", "train.py"],
        CheckpointConfig(remote_uri="gdrive:gpupie/ckpts/job-1", sync_interval_sec=30),
    )
    assert rclone_cmd[:2] == ["bash", "-lc"]
    assert "rclone --config" in rclone_cmd[2]
    assert "gdrive:gpupie/ckpts/job-1" in rclone_cmd[2]

    local_remote = tmp_path / "remote_err"
    local_cmd = build_checkpoint_wrapper_cmd(
        [sys.executable, "-c", "import os, pathlib, sys; (pathlib.Path(os.environ['MAGPIE_CKPT_DIR']) / 'err.txt').write_text('saved'); sys.exit(42)"],
        CheckpointConfig(remote_uri=str(local_remote), sync_interval_sec=60),
    )
    proc = subprocess.run(local_cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 42
    assert (local_remote / "err.txt").read_text(encoding="utf-8") == "saved"


def test_cross_provider_preemption_and_checkpoint_resume(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "ckpt_failover.db")
    ledger.upsert_pool(Pool(name="pool-a", provider="prov-a", unit="usd", granted=50.0, cash_equiv_rate=0.5))
    ledger.upsert_pool(Pool(name="pool-b", provider="prov-b", unit="usd", granted=50.0, cash_equiv_rate=2.0))

    prov_a = NamedLocalProvider(
        provider_name="prov-a",
        runs_root=tmp_path / "runs-a",
        pool_name="pool-a",
        sku_name="sku-a",
        units_per_hour=1.0,
    )
    prov_b = NamedLocalProvider(
        provider_name="prov-b",
        runs_root=tmp_path / "runs-b",
        pool_name="pool-b",
        sku_name="sku-b",
        units_per_hour=1.0,
    )

    train_script = tmp_path / "train_resume.py"
    train_script.write_text(
        "\n".join(
            [
                "import json, os, pathlib, sys",
                "ckpt_dir = pathlib.Path(os.environ['MAGPIE_CKPT_DIR'])",
                "out_dir = pathlib.Path(os.environ['MAGPIE_OUT'])",
                "state_file = ckpt_dir / 'state.json'",
                "if not state_file.exists():",
                "    state_file.write_text(json.dumps({'step': 1, 'attempt': os.environ.get('MAGPIE_ATTEMPT')}))",
                "    print('checkpointed step=1 before preemption')",
                "    sys.exit(75)",
                "prev = json.loads(state_file.read_text())",
                "assert prev['step'] == 1, f'unexpected prev state: {prev}'",
                "final = {'step': 2, 'resumed_from': prev['step'], 'remote': os.environ.get('MAGPIE_CKPT_REMOTE')}",
                "state_file.write_text(json.dumps(final))",
                "(out_dir / 'final_state.json').write_text(json.dumps(final))",
                "print('resumed and completed step=2')",
            ]
        ),
        encoding="utf-8",
    )

    remote_root = tmp_path / "shared_ckpt_remote"
    router = Router(providers=[prov_a, prov_b], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    spec = JobSpec(
        job_id="job-resume-1",
        entry=[sys.executable, str(train_script)],
        code=CodeRef(uri=str(tmp_path)),
        extra={
            "checkpoint_remote": str(remote_root / "{job_id}"),
            "checkpoint_sync_interval_sec": 60,
        },
    )
    result = runner.run(spec)

    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert result.attempts[0].provider == "prov-a"
    assert result.attempts[0].failure == FailureClass.PREEMPTED
    assert result.attempts[0].exit_code == 75
    assert result.attempts[1].provider == "prov-b"
    assert result.attempts[1].state == AttemptState.SUCCEEDED
    assert result.outputs_uri is not None

    expected_remote = str(remote_root / "job-resume-1")
    final_out = json.loads((Path(result.outputs_uri) / "final_state.json").read_text(encoding="utf-8"))
    assert final_out == {"step": 2, "resumed_from": 1, "remote": expected_remote}

    remote_state = json.loads((remote_root / "job-resume-1" / "state.json").read_text(encoding="utf-8"))
    assert remote_state == {"step": 2, "resumed_from": 1, "remote": expected_remote}


def test_sigterm_trap_flushes_checkpoint_before_terminating(tmp_path: Path) -> None:
    remote_dir = tmp_path / "sigterm_remote"
    local_dir = tmp_path / "sigterm_local"
    ready_file = tmp_path / "ready.flag"

    script = tmp_path / "sigterm_worker.py"
    script.write_text(
        "\n".join(
            [
                "import json, os, pathlib, signal, sys, time",
                "ckpt_dir = pathlib.Path(os.environ['MAGPIE_CKPT_DIR'])",
                f"ready = pathlib.Path({str(ready_file)!r})",
                "def _on_term(signum, frame):",
                "    (ckpt_dir / 'sigterm_state.json').write_text(json.dumps({'flushed_on_sigterm': True, 'step': 99}))",
                "    sys.exit(75)",
                "signal.signal(signal.SIGTERM, _on_term)",
                "ready.write_text('ready')",
                "while True:",
                "    time.sleep(0.1)",
            ]
        ),
        encoding="utf-8",
    )

    cmd = build_checkpoint_wrapper_cmd(
        [sys.executable, str(script)],
        CheckpointConfig(remote_uri=str(remote_dir), sync_interval_sec=300, local_dir=str(local_dir)),
    )
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists():
            assert time.monotonic() < deadline, "worker did not become ready in time"
            assert proc.poll() is None, f"worker exited early: {proc.returncode}"
            time.sleep(0.05)

        os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)

    assert rc == 75
    flushed = json.loads((remote_dir / "sigterm_state.json").read_text(encoding="utf-8"))
    assert flushed == {"flushed_on_sigterm": True, "step": 99}


def test_no_double_wrapping_and_checkpointable_flag_across_retries(tmp_path: Path) -> None:
    ledger = Ledger(db_path=tmp_path / "no_double_wrap.db")
    ledger.upsert_pool(Pool(name="pool-a", provider="prov-a", unit="usd", granted=50.0, cash_equiv_rate=0.5))
    ledger.upsert_pool(Pool(name="pool-b", provider="prov-b", unit="usd", granted=50.0, cash_equiv_rate=2.0))

    prov_a = RecordingProvider(
        ProviderCaps(
            provider="prov-a",
            max_slots=1,
            skus=[
                SkuSpec(
                    sku="a-sku",
                    pool="pool-a",
                    gpu="l4",
                    vram_gb=24,
                    max_runtime_minutes=200,
                    units_per_hour=1.0,
                    setup_sec=5,
                )
            ],
        ),
        exit_code=75,
        provider_signal="preempted",
    )
    prov_b = RecordingProvider(
        ProviderCaps(
            provider="prov-b",
            max_slots=1,
            skus=[
                SkuSpec(
                    sku="b-sku",
                    pool="pool-b",
                    gpu="l4",
                    vram_gb=24,
                    max_runtime_minutes=200,
                    units_per_hour=1.0,
                    setup_sec=5,
                )
            ],
        ),
        exit_code=0,
    )

    router = Router(providers=[prov_a, prov_b], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    original_entry = ["python", "train.py", "--epochs", "10"]
    spec = JobSpec(
        job_id="job-nowrap-1",
        entry=list(original_entry),
        resources=ResourceReq(min_vram_gb=16),
        max_minutes=120,
        checkpointable=False,
        extra={
            "checkpoint_remote": "gdrive:gpupie/ckpts/{job_id}",
            "env": {"CUSTOM_VAR": "1"},
        },
    )
    result = runner.run(spec)

    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert spec.entry == original_entry
    assert spec.checkpointable is False
    assert "MAGPIE_CKPT_REMOTE" not in spec.extra.get("env", {})

    assert len(prov_a.received_specs) == 1
    assert len(prov_b.received_specs) == 1
    for attempt_spec in (prov_a.received_specs[0], prov_b.received_specs[0]):
        assert attempt_spec.checkpointable is True
        assert attempt_spec.extra["env"]["CUSTOM_VAR"] == "1"
        assert attempt_spec.extra["env"]["MAGPIE_CKPT_REMOTE"] == "gdrive:gpupie/ckpts/job-nowrap-1"
        assert attempt_spec.entry[:2] == ["bash", "-lc"]
        assert attempt_spec.entry[2].count("_gpupie_sync_pull()") == 1
        assert attempt_spec.entry[2].count("python train.py --epochs 10") == 1
