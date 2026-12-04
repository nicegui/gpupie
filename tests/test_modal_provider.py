from __future__ import annotations

import io
import json
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    CodeRef,
    DataRef,
    FailureClass,
    JobSpec,
    Pool,
    Provider,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
)
from gpupie.providers.modal import (
    MODAL_MAX_BUNDLE_FILE_BYTES,
    MODAL_STARTUP_TIMEOUT_SEC,
    CodeBundleError,
    ModalLaunchRequest,
    ModalPollResult,
    ModalProvider,
    ModalProviderError,
    SdkModalBackend,
    compute_modal_timeout_sec,
    compute_pessimistic_cost_usd,
    compute_pessimistic_rate_usd_per_hour,
    modal_container_entry,
    pack_code_bundle,
    resolve_modal_credentials,
)
from gpupie.router import Router
from gpupie.runner import JobRunner


class FakeModalBackend:
    def __init__(
        self,
        work_root: Path,
        *,
        execute_locally: bool = True,
        stay_running: bool = False,
        orphans: list[str] | None = None,
        forced_elapsed_sec: float | None = None,
    ) -> None:
        self.work_root = work_root
        self.execute_locally = execute_locally
        self.stay_running = stay_running
        self.forced_elapsed_sec = forced_elapsed_sec
        self.requests: list[ModalLaunchRequest] = []
        self.cancelled_ids: list[str] = []
        self._results: dict[str, ModalPollResult] = {}
        self._active: set[str] = set(orphans or [])
        self._counter = 0

    def submit(self, request: ModalLaunchRequest) -> str:
        self._counter += 1
        remote_id = f"fake-modal-{self._counter}"
        self.requests.append(request)

        if self.stay_running:
            self._active.add(remote_id)
            self._results[remote_id] = ModalPollResult(
                state=AttemptState.RUNNING,
                elapsed_sec=self.forced_elapsed_sec if self.forced_elapsed_sec is not None else 12.0,
                log_tail="still running...",
            )
            return remote_id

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
            elapsed = (
                self.forced_elapsed_sec
                if self.forced_elapsed_sec is not None
                else float(payload.get("elapsed_sec", 0.0))
            )
            exec_status = str(payload.get("exec_status", "FAILED"))
            rc = int(payload.get("returncode", 1))
            state = AttemptState.SUCCEEDED if exec_status == "OK" and rc == 0 else AttemptState.FAILED
            self._results[remote_id] = ModalPollResult(
                state=state,
                exit_code=rc,
                provider_signal=payload.get("provider_signal"),
                elapsed_sec=elapsed,
                message=str(payload.get("error", "")),
                log_tail=str(payload.get("log_tail", "")),
                outputs=dict(payload.get("files", {})),
            )
        else:
            self._results[remote_id] = ModalPollResult(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=self.forced_elapsed_sec if self.forced_elapsed_sec is not None else 60.0,
                log_tail="synthetic ok",
                outputs={"ok.txt": b"ok"},
            )
        return remote_id

    def poll(self, remote_id: str) -> ModalPollResult:
        return self._results[remote_id]

    def cancel(self, remote_id: str) -> None:
        self.cancelled_ids.append(remote_id)
        self._active.discard(remote_id)
        if remote_id in self._results:
            prev = self._results[remote_id]
            self._results[remote_id] = ModalPollResult(
                state=AttemptState.CANCELLED,
                elapsed_sec=prev.elapsed_sec,
                log_tail=prev.log_tail,
                message="cancelled by fake backend",
            )

    def list_active(self) -> list[str]:
        return sorted(self._active)


def _modal_pool(
    *,
    granted: float = 30.0,
    used_metered: float = 0.0,
    exhausted_until: datetime | None = None,
) -> Pool:
    return Pool(
        name="modal-free",
        provider="modal",
        unit="usd",
        granted=granted,
        used_metered=used_metered,
        safety_cap_ratio=0.9,
        cash_equiv_rate=1.0,
        est_demand_per_day=1.0,
        exhausted_until=exhausted_until,
    )


def test_capabilities_and_protocol_conformance(tmp_path: Path) -> None:
    provider = ModalProvider(backend=FakeModalBackend(tmp_path))
    assert isinstance(provider, Provider)
    assert provider.name == "modal"

    caps = provider.capabilities()
    assert caps.provider == "modal"
    assert caps.trust_class == "private"
    assert caps.supports_checkpoint is True

    by_sku = {sku.sku: sku for sku in caps.skus}
    assert set(by_sku) == {"modal-cpu", "modal-l4", "modal-a100-80"}

    assert by_sku["modal-l4"].pool == "modal-free"
    assert by_sku["modal-l4"].gpu == "l4"
    assert by_sku["modal-l4"].vram_gb == 24
    assert by_sku["modal-l4"].max_runtime_minutes == 1440
    assert by_sku["modal-l4"].units_per_hour == pytest.approx(0.95)

    assert by_sku["modal-a100-80"].pool == "modal-free"
    assert by_sku["modal-a100-80"].gpu == "a100-80"
    assert by_sku["modal-a100-80"].vram_gb == 80
    assert by_sku["modal-a100-80"].max_runtime_minutes == 1440
    assert by_sku["modal-a100-80"].units_per_hour == pytest.approx(2.95)

    assert by_sku["modal-cpu"].pool == "modal-free"
    assert by_sku["modal-cpu"].gpu == "none"
    assert by_sku["modal-cpu"].vram_gb == 0
    assert by_sku["modal-cpu"].max_runtime_minutes == 1440
    assert by_sku["modal-cpu"].units_per_hour == pytest.approx(0.25)

    custom = ModalProvider(
        backend=FakeModalBackend(tmp_path),
        rates_usd_per_hour={"modal-l4": 1.05},
    )
    custom_l4 = next(s for s in custom.capabilities().skus if s.sku == "modal-l4")
    assert custom_l4.units_per_hour == pytest.approx(1.05)


def test_quote_sku_selection_and_rejections(tmp_path: Path) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    provider = ModalProvider(backend=FakeModalBackend(tmp_path))
    state = QuotaState(pools={"modal-free": _modal_pool()})

    q_l4 = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4", min_vram_gb=24)),
        state,
        now=now,
    )
    assert isinstance(q_l4, Quote)
    assert q_l4.sku == "modal-l4"
    assert q_l4.vram_gb == 24
    assert q_l4.extra["hourly_rate_usd"] == pytest.approx(0.95)

    q_a100 = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(min_vram_gb=48)),
        state,
        now=now,
    )
    assert isinstance(q_a100, Quote)
    assert q_a100.sku == "modal-a100-80"
    assert q_a100.vram_gb == 80
    assert q_a100.extra["hourly_rate_usd"] == pytest.approx(2.95)

    q_cpu = provider.quote(
        JobSpec(entry=["python", "prep.py"], resources=ResourceReq(gpu="none", min_vram_gb=0)),
        state,
        now=now,
    )
    assert isinstance(q_cpu, Quote)
    assert q_cpu.sku == "modal-cpu"
    assert q_cpu.vram_gb == 0
    assert q_cpu.extra["hourly_rate_usd"] == pytest.approx(0.25)

    rej_vram = provider.quote(
        JobSpec(entry=["python", "huge.py"], resources=ResourceReq(min_vram_gb=120)),
        state,
        now=now,
    )
    assert isinstance(rej_vram, Reject)
    assert rej_vram.reason == RejectReason.VRAM

    rej_runtime = provider.quote(
        JobSpec(entry=["python", "long.py"], max_minutes=1200, checkpointable=False),
        state,
        now=now,
    )
    assert isinstance(rej_runtime, Reject)
    assert rej_runtime.reason == RejectReason.RUNTIME_LIMIT

    rej_runtime_ckpt = provider.quote(
        JobSpec(entry=["python", "too_long.py"], max_minutes=1500, checkpointable=True),
        state,
        now=now,
    )
    assert isinstance(rej_runtime_ckpt, Reject)
    assert rej_runtime_ckpt.reason == RejectReason.RUNTIME_LIMIT

    empty_state = QuotaState(pools={"modal-free": _modal_pool(granted=30.0, used_metered=26.9)})
    rej_empty = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4"), max_minutes=60),
        empty_state,
        now=now,
    )
    assert isinstance(rej_empty, Reject)
    assert rej_empty.reason == RejectReason.POOL_EMPTY

    exhausted_state = QuotaState(
        pools={"modal-free": _modal_pool(exhausted_until=now + timedelta(hours=2))}
    )
    rej_exhausted = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4")),
        exhausted_state,
        now=now,
    )
    assert isinstance(rej_exhausted, Reject)
    assert rej_exhausted.reason == RejectReason.POOL_EMPTY


def test_code_bundle_excludes_data_and_rejects_oversized_files(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / "__pycache__").mkdir()

    (repo / "src" / "train.py").write_text("print('hi')\n", encoding="utf-8")
    (repo / "config.yaml").write_text("lr: 0.001\n", encoding="utf-8")
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".venv" / "lib" / "pkg.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "__pycache__" / "train.cpython-312.pyc").write_bytes(b"\x00" * 128)
    (repo / "data.parquet").write_bytes(b"P" * (MODAL_MAX_BUNDLE_FILE_BYTES + 1024))
    (repo / "weights.pt").write_bytes(b"W" * (MODAL_MAX_BUNDLE_FILE_BYTES + 1024))
    (repo / "model.ckpt").write_bytes(b"C" * 1024)

    bundle = pack_code_bundle(repo)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tf:
        names = set(tf.getnames())

    assert names == {"src/train.py", "config.yaml"}

    (repo / "src" / "huge_blob.json").write_bytes(b"x" * (MODAL_MAX_BUNDLE_FILE_BYTES + 1))
    with pytest.raises(CodeBundleError, match="exceeds max"):
        pack_code_bundle(repo)


def test_full_lifecycle_timeout_billing_env_and_reap_orphans(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "train.py").write_text(
        "\n".join(
            [
                "import json, os, pathlib, sys",
                "in_val = (pathlib.Path(os.environ['MAGPIE_IN']) / 'cfg.txt').read_text(encoding='utf-8')",
                "out_dir = pathlib.Path(os.environ['MAGPIE_OUT'])",
                "ckpt_dir = pathlib.Path(os.environ['MAGPIE_CKPT'])",
                "assert ckpt_dir.is_dir()",
                "payload = {",
                "    'in_val': in_val,",
                "    'job_id': os.environ['MAGPIE_JOB_ID'],",
                "    'attempt': os.environ['MAGPIE_ATTEMPT'],",
                "    'deadline': int(os.environ['MAGPIE_DEADLINE']),",
                "}",
                "(out_dir / 'nested').mkdir(parents=True, exist_ok=True)",
                "(out_dir / 'nested' / 'result.json').write_text(json.dumps(payload), encoding='utf-8')",
                "print('stdout line 1')",
                "print('stderr line 2', file=sys.stderr)",
            ]
        ),
        encoding="utf-8",
    )
    input_file = tmp_path / "cfg.txt"
    input_file.write_text("alpha=42", encoding="utf-8")

    backend = FakeModalBackend(
        tmp_path / "remote_work",
        execute_locally=True,
        orphans=["orphan-modal-99"],
        forced_elapsed_sec=1800.0,
    )
    provider = ModalProvider(backend=backend)

    spec = JobSpec(
        job_id="job-modal-1",
        entry=[sys.executable, "train.py"],
        code=CodeRef(uri=str(code_dir)),
        inputs=[DataRef(name="cfg.txt", uri=str(input_file))],
        resources=ResourceReq(gpu="l4", min_vram_gb=24, cpu=6, mem_gb=24),
        max_minutes=90,
        extra={"_attempt": 2, "_sku": "modal-l4"},
    )

    handle = provider.launch(spec)
    assert handle.provider == "modal"
    assert handle.sku == "modal-l4"
    assert handle.pool == "modal-free"
    assert handle.attempt == 2

    assert len(backend.requests) == 1
    req = backend.requests[0]
    assert req.timeout_sec == compute_modal_timeout_sec(90) == 5460
    assert req.timeout_sec != 300
    assert req.startup_timeout_sec == MODAL_STARTUP_TIMEOUT_SEC == 300
    assert req.keep_warm == 0
    assert req.min_containers == 0
    assert req.gpu == "L4"
    assert req.cpu_cores == 6.0
    assert req.memory_mb == 24 * 1024

    status = provider.poll(handle)
    assert status.state == AttemptState.SUCCEEDED
    assert status.exit_code == 0
    assert status.elapsed_sec == pytest.approx(1800.0)

    log_text = provider.logs(handle, tail=10)
    assert "stdout line 1" in log_text
    assert "stderr line 2" in log_text

    dest = tmp_path / "fetched"
    written = provider.fetch_outputs(handle, str(dest))
    assert written == ["nested/result.json"]
    result_payload = json.loads((dest / "nested" / "result.json").read_text(encoding="utf-8"))
    assert result_payload["in_val"] == "alpha=42"
    assert result_payload["job_id"] == "job-modal-1"
    assert result_payload["attempt"] == "2"
    assert result_payload["deadline"] > 0

    expected_rate = compute_pessimistic_rate_usd_per_hour("modal-l4", cpu_cores=6.0, mem_gb=24.0)
    assert expected_rate > 0.95
    expected_cost = compute_pessimistic_cost_usd(1800.0, expected_rate, overhead_sec=30.0)
    usage_events = provider.reconcile_usage()
    assert len(usage_events) == 1
    assert usage_events[0].pool == "modal-free"
    assert usage_events[0].provider == "modal"
    assert usage_events[0].sku == "modal-l4"
    assert usage_events[0].unit == "usd"
    assert usage_events[0].source == "reconciled"
    assert usage_events[0].units == pytest.approx(expected_cost)
    assert provider.reconcile_usage() == []

    reaped = provider.reap_orphans()
    assert reaped == ["orphan-modal-99"]
    assert "orphan-modal-99" in backend.cancelled_ids


def test_cancel_and_reap_preserves_tracked_active_run(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "noop.py").write_text("print('noop')\n", encoding="utf-8")

    backend = FakeModalBackend(
        tmp_path / "remote",
        stay_running=True,
        orphans=["orphan-1"],
    )
    provider = ModalProvider(backend=backend)
    handle = provider.launch(
        JobSpec(
            job_id="job-cancel-1",
            entry=[sys.executable, "noop.py"],
            code=CodeRef(uri=str(code_dir)),
            resources=ResourceReq(gpu="l4", min_vram_gb=24),
            max_minutes=30,
        )
    )

    assert provider.poll(handle).state == AttemptState.RUNNING
    assert provider.reap_orphans() == ["orphan-1"]
    assert handle.remote_id not in backend.cancelled_ids

    provider.cancel(handle)
    assert handle.remote_id in backend.cancelled_ids
    assert provider.poll(handle).state == AttemptState.CANCELLED


def test_missing_credentials_and_missing_sdk_signals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODAL_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_TOKEN_SECRET", raising=False)

    missing_env = tmp_path / "missing.env"
    missing_toml = tmp_path / "missing.toml"
    assert resolve_modal_credentials(env_path=missing_env, toml_path=missing_toml) is None

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    sdk_backend = SdkModalBackend(env_path=missing_env, toml_path=missing_toml)
    provider = ModalProvider(backend=sdk_backend)
    spec = JobSpec(entry=[sys.executable, "run.py"], code=CodeRef(uri=str(code_dir)))

    with pytest.raises(ModalProviderError) as auth_exc:
        provider.launch(spec)
    assert classify_failure(None, str(auth_exc.value), auth_exc.value.provider_signal) == FailureClass.AUTH

    toml_path = tmp_path / "modal.toml"
    toml_path.write_text(
        '[default]\ntoken_id = "ak-test"\ntoken_secret = "as-secret"\nactive = true\n',
        encoding="utf-8",
    )
    assert resolve_modal_credentials(env_path=missing_env, toml_path=toml_path) == ("ak-test", "as-secret")

    sdk_backend_with_creds = SdkModalBackend(env_path=missing_env, toml_path=toml_path)
    monkeypatch.setitem(sys.modules, "modal", None)
    provider_no_sdk = ModalProvider(backend=sdk_backend_with_creds)
    with pytest.raises(ModalProviderError) as sdk_exc:
        provider_no_sdk.launch(spec)
    assert classify_failure(None, str(sdk_exc.value), sdk_exc.value.provider_signal) == FailureClass.INFRA_TRANSIENT


def test_modal_provider_with_job_runner_end_to_end(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "job.py").write_text(
        "\n".join(
            [
                "import os, pathlib",
                "(pathlib.Path(os.environ['MAGPIE_OUT']) / 'summary.txt').write_text('done', encoding='utf-8')",
                "print('runner e2e ok')",
            ]
        ),
        encoding="utf-8",
    )

    ledger = Ledger(db_path=tmp_path / "modal_e2e.db")
    ledger.upsert_pool(_modal_pool())

    backend = FakeModalBackend(tmp_path / "remote", execute_locally=True, forced_elapsed_sec=120.0)
    provider = ModalProvider(backend=backend)
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs")

    spec = JobSpec(
        job_id="job-modal-runner-1",
        entry=[sys.executable, "job.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=30,
    )
    result = runner.run(spec)
    assert result.status == "ok"
    assert result.attempts[0].provider == "modal"
    assert result.attempts[0].sku == "modal-l4"
    assert result.artifacts == ["summary.txt"]
    assert result.outputs_uri is not None
    assert (Path(result.outputs_uri) / "COMMITTED").exists()
    assert (Path(result.outputs_uri) / "summary.txt").read_text(encoding="utf-8") == "done"
    assert result.metered["modal-free"] > 0.0
