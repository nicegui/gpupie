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
    MODAL_LOG_TAIL_CHARS,
    MODAL_MAX_BUNDLE_FILE_BYTES,
    MODAL_MAX_OUTPUT_FILE_BYTES,
    MODAL_MAX_TOTAL_OUTPUT_BYTES,
    MODAL_SKU_GPU_MAP,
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
    stop_modal_app,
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
    assert set(by_sku) == {
        "modal-cpu",
        "modal-l4",
        "modal-l4x2",
        "modal-l40s",
        "modal-a100-80",
        "modal-a100-80x2",
        "modal-a100-80x4",
        "modal-h100",
        "modal-h100x2",
    }

    expected_specs = {
        "modal-cpu": ("none", 0, 1, 64.0, 256.0, None),
        "modal-l4": ("l4", 24, 1, 32.0, 128.0, "L4"),
        "modal-l4x2": ("l4", 24, 2, 64.0, 256.0, "L4:2"),
        "modal-l40s": ("l40s", 48, 1, 32.0, 128.0, "L40S"),
        "modal-a100-80": ("a100-80", 80, 1, 32.0, 128.0, "A100-80GB"),
        "modal-a100-80x2": ("a100-80", 80, 2, 64.0, 256.0, "A100-80GB:2"),
        "modal-a100-80x4": ("a100-80", 80, 4, 64.0, 256.0, "A100-80GB:4"),
        "modal-h100": ("h100", 80, 1, 32.0, 128.0, "H100"),
        "modal-h100x2": ("h100", 80, 2, 64.0, 256.0, "H100:2"),
    }
    for sku_name, (gpu, vram_gb, gpus, cpu_cores, mem_gb, modal_gpu) in expected_specs.items():
        spec = by_sku[sku_name]
        assert spec.pool == "modal-free"
        assert spec.gpu == gpu
        assert spec.vram_gb == vram_gb
        assert spec.gpus == gpus
        assert spec.cpu_cores == pytest.approx(cpu_cores)
        assert spec.mem_gb == pytest.approx(mem_gb)
        assert spec.max_runtime_minutes == 1440
        assert MODAL_SKU_GPU_MAP[sku_name] == modal_gpu

    assert by_sku["modal-l4"].units_per_hour == pytest.approx(0.95)
    assert by_sku["modal-a100-80"].units_per_hour == pytest.approx(2.95)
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

    q_l40s = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(min_vram_gb=48)),
        state,
        now=now,
    )
    assert isinstance(q_l40s, Quote)
    assert q_l40s.sku == "modal-l40s"
    assert q_l40s.vram_gb == 48

    q_a100 = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(min_vram_gb=80)),
        state,
        now=now,
    )
    assert isinstance(q_a100, Quote)
    assert q_a100.sku == "modal-a100-80"
    assert q_a100.vram_gb == 80
    assert q_a100.extra["hourly_rate_usd"] == pytest.approx(2.95)

    q_h100 = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="h100")),
        state,
        now=now,
    )
    assert isinstance(q_h100, Quote)
    assert q_h100.sku == "modal-h100"

    q_multi = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="a100-80", gpus=4)),
        state,
        now=now,
    )
    assert isinstance(q_multi, Quote)
    assert q_multi.sku == "modal-a100-80x4"

    q_high_cpu = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4", cpu=48, mem_gb=192)),
        state,
        now=now,
    )
    assert isinstance(q_high_cpu, Quote)
    assert q_high_cpu.sku == "modal-l4x2"

    rej_cpu = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4", cpu=128)),
        state,
        now=now,
    )
    assert isinstance(rej_cpu, Reject)
    assert rej_cpu.reason == RejectReason.INSUFFICIENT_CPU

    rej_mem = provider.quote(
        JobSpec(entry=["python", "train.py"], resources=ResourceReq(gpu="l4", mem_gb=512)),
        state,
        now=now,
    )
    assert isinstance(rej_mem, Reject)
    assert rej_mem.reason == RejectReason.INSUFFICIENT_MEM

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


def test_modal_cache_volume_and_env_forwarding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    import types

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    backend = FakeModalBackend(tmp_path / "remote", execute_locally=False)
    provider = ModalProvider(backend=backend, cache_volume_name="gpupie-cache", cache_mount_path="/cache")
    spec = JobSpec(
        job_id="job-env-1",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="h100", gpus=2),
        extra={
            "env": {
                "CUSTOM_FLAG": "enabled",
                "MAGPIE_JOB_ID": "spoofed",
                "MAGPIE_OUT": "/evil",
            }
        },
    )
    provider.launch(spec)
    req = backend.requests[0]
    assert req.sku == "modal-h100x2"
    assert req.gpu == "H100:2"
    assert req.cache_volume_name == "gpupie-cache"
    assert req.cache_mount_path == "/cache"
    assert req.env["HF_HOME"] == "/cache/hf"
    assert req.env["PIP_CACHE_DIR"] == "/cache/pip"
    assert req.env["TORCH_HOME"] == "/cache/torch"
    assert req.env["GPUPIE_CACHE_DIR"] == "/cache"
    assert req.env["CUSTOM_FLAG"] == "enabled"
    assert req.env["MAGPIE_JOB_ID"] == "job-env-1"
    assert "MAGPIE_OUT" not in req.env

    no_cache_backend = FakeModalBackend(tmp_path / "remote_nc", execute_locally=False)
    no_cache_provider = ModalProvider(backend=no_cache_backend, cache_volume_name=None)
    no_cache_provider.launch(
        JobSpec(
            job_id="job-nc-1",
            entry=[sys.executable, "run.py"],
            code=CodeRef(uri=str(code_dir)),
            resources=ResourceReq(gpu="l4"),
        )
    )
    nc_req = no_cache_backend.requests[0]
    assert nc_req.cache_volume_name is None
    assert "HF_HOME" not in nc_req.env
    assert "GPUPIE_CACHE_DIR" not in nc_req.env

    captured_fn_kwargs: list[dict[str, Any]] = []
    captured_spawn_args: list[tuple[Any, ...]] = []
    captured_volumes: list[tuple[str, bool]] = []

    def _make_fake_modal(*, with_volume: bool) -> Any:
        class _FakeImage:
            @classmethod
            def debian_slim(cls, python_version: str) -> _FakeImage:
                return cls()

            def apt_install(self, *pkgs: str) -> _FakeImage:
                return self

            def pip_install(self, *pkgs: str) -> _FakeImage:
                return self

        class _FakeCall:
            def get(self) -> dict[str, Any]:
                return {"exec_status": "OK", "returncode": 0, "log_tail": "done", "files": {}, "elapsed_sec": 1.0}

            def cancel(self) -> None:
                pass

        class _FakeRemoteFn:
            def spawn(self, *args: Any) -> _FakeCall:
                captured_spawn_args.append(args)
                return _FakeCall()

        class _FakeRunCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *exc: Any) -> None:
                return None

        class _FakeApp:
            def __init__(self, name: str) -> None:
                self.name = name

            def function(self, **kwargs: Any) -> Any:
                captured_fn_kwargs.append(kwargs)
                return lambda fn: _FakeRemoteFn()

            def run(self, client: Any = None) -> _FakeRunCtx:
                return _FakeRunCtx()

        class _FakeClient:
            @classmethod
            def from_credentials(cls, token_id: str, token_secret: str) -> _FakeClient:
                return cls()

        mod = types.SimpleNamespace(App=_FakeApp, Image=_FakeImage, Client=_FakeClient)
        if with_volume:
            class _FakeVolume:
                @classmethod
                def from_name(cls, name: str, create_if_missing: bool = False) -> str:
                    captured_volumes.append((name, create_if_missing))
                    return f"vol:{name}"

            mod.Volume = _FakeVolume
        return mod

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")

    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal(with_volume=True))
    sdk_backend = SdkModalBackend(cache_volume_name="gpupie-cache", cache_mount_path="/cache")
    sdk_provider = ModalProvider(backend=sdk_backend, cache_volume_name="gpupie-cache", cache_mount_path="/cache")
    h1 = sdk_provider.launch(
        JobSpec(
            job_id="job-sdk-vol",
            entry=[sys.executable, "run.py"],
            code=CodeRef(uri=str(code_dir)),
            resources=ResourceReq(gpu="l4"),
        )
    )
    for _ in range(50):
        if sdk_provider.poll(h1).state == AttemptState.SUCCEEDED:
            break
        time.sleep(0.02)
    assert sdk_provider.poll(h1).state == AttemptState.SUCCEEDED
    assert captured_volumes == [("gpupie-cache", True)]
    assert captured_fn_kwargs[0]["volumes"] == {"/cache": "vol:gpupie-cache"}
    assert captured_spawn_args[0][-4:] == (
        MODAL_MAX_OUTPUT_FILE_BYTES,
        MODAL_MAX_TOTAL_OUTPUT_BYTES,
        MODAL_LOG_TAIL_CHARS,
        "gpupie-cache",
    )

    captured_fn_kwargs.clear()
    captured_spawn_args.clear()
    monkeypatch.setitem(sys.modules, "modal", _make_fake_modal(with_volume=False))
    sdk_provider_novol = ModalProvider(
        backend=SdkModalBackend(cache_volume_name="gpupie-cache"),
        cache_volume_name="gpupie-cache",
    )
    h2 = sdk_provider_novol.launch(
        JobSpec(
            job_id="job-sdk-novol",
            entry=[sys.executable, "run.py"],
            code=CodeRef(uri=str(code_dir)),
            resources=ResourceReq(gpu="l4"),
        )
    )
    for _ in range(50):
        if sdk_provider_novol.poll(h2).state == AttemptState.SUCCEEDED:
            break
        time.sleep(0.02)
    assert sdk_provider_novol.poll(h2).state == AttemptState.SUCCEEDED
    assert "volumes" not in captured_fn_kwargs[0]
    assert captured_spawn_args[0][-1] is None


def test_modal_container_entry_standalone_honors_limits(tmp_path: Path) -> None:
    import types

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "big.py").write_text(
        "\n".join(
            [
                "import os, pathlib",
                "out = pathlib.Path(os.environ['MAGPIE_OUT'])",
                "(out / 'three_mb.bin').write_bytes(b'x' * (3 * 1024 * 1024))",
                "print('A' * 12000)",
            ]
        ),
        encoding="utf-8",
    )
    bundle = pack_code_bundle(code_dir)
    standalone_entry = types.FunctionType(
        modal_container_entry.__code__,
        {"__builtins__": __builtins__},
        name="gpupie_modal_entry",
        argdefs=modal_container_entry.__defaults__,
    )
    payload = standalone_entry(
        bundle,
        [sys.executable, "big.py"],
        {"MAGPIE_JOB_ID": "job-limits", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work"),
        (),
    )
    assert payload["exec_status"] == "OK"
    assert "three_mb.bin" in payload["files"]
    assert len(payload["files"]["three_mb.bin"]) == 3 * 1024 * 1024
    assert len(payload["log_tail"]) >= 12000


def test_modal_container_entry_commits_cache_volume_when_remote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import types

    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "ok.py").write_text("print('ok')\n", encoding="utf-8")
    (code_dir / "fail.py").write_text("import sys; sys.exit(2)\n", encoding="utf-8")
    bundle = pack_code_bundle(code_dir)

    committed: list[str] = []
    raise_on_commit = False

    class _FakeVolHandle:
        def __init__(self, name: str) -> None:
            self.name = name

        def commit(self) -> None:
            if raise_on_commit:
                raise RuntimeError("transient commit error")
            committed.append(self.name)

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str) -> _FakeVolHandle:
            return _FakeVolHandle(name)

    remote_modal = types.SimpleNamespace(is_local=lambda: False, Volume=_FakeVolume)
    monkeypatch.setitem(sys.modules, "modal", remote_modal)

    standalone_entry = types.FunctionType(
        modal_container_entry.__code__,
        {"__builtins__": __builtins__},
        name="gpupie_modal_entry",
        argdefs=modal_container_entry.__defaults__,
    )

    payload_ok = standalone_entry(
        bundle,
        [sys.executable, "ok.py"],
        {"MAGPIE_JOB_ID": "job-commit-ok", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_ok"),
        (),
        MODAL_MAX_OUTPUT_FILE_BYTES,
        MODAL_MAX_TOTAL_OUTPUT_BYTES,
        MODAL_LOG_TAIL_CHARS,
        "qstrategy-feature-cache",
    )
    assert payload_ok["exec_status"] == "OK"
    assert committed == ["qstrategy-feature-cache"]

    payload_fail = standalone_entry(
        bundle,
        [sys.executable, "fail.py"],
        {"MAGPIE_JOB_ID": "job-commit-fail", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_fail"),
        (),
        MODAL_MAX_OUTPUT_FILE_BYTES,
        MODAL_MAX_TOTAL_OUTPUT_BYTES,
        MODAL_LOG_TAIL_CHARS,
        "qstrategy-feature-cache",
    )
    assert payload_fail["exec_status"] == "FAILED"
    assert committed == ["qstrategy-feature-cache", "qstrategy-feature-cache"]

    raise_on_commit = True
    capsys.readouterr()
    payload_err = standalone_entry(
        bundle,
        [sys.executable, "ok.py"],
        {"MAGPIE_JOB_ID": "job-commit-err", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_err"),
        (),
        MODAL_MAX_OUTPUT_FILE_BYTES,
        MODAL_MAX_TOTAL_OUTPUT_BYTES,
        MODAL_LOG_TAIL_CHARS,
        "qstrategy-feature-cache",
    )
    assert payload_err["exec_status"] == "OK"
    commit_err_stderr = capsys.readouterr().err
    assert "[gpupie:modal] vol.commit failed: transient commit error" in commit_err_stderr
    raise_on_commit = False

    committed.clear()
    local_modal = types.SimpleNamespace(is_local=lambda: True, Volume=_FakeVolume)
    monkeypatch.setitem(sys.modules, "modal", local_modal)
    payload_local = standalone_entry(
        bundle,
        [sys.executable, "ok.py"],
        {"MAGPIE_JOB_ID": "job-commit-local", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_local"),
        (),
        MODAL_MAX_OUTPUT_FILE_BYTES,
        MODAL_MAX_TOTAL_OUTPUT_BYTES,
        MODAL_LOG_TAIL_CHARS,
        "qstrategy-feature-cache",
    )
    assert payload_local["exec_status"] == "OK"
    assert committed == []


def test_modal_cpu_8_quote_and_sdk_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time
    import types

    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    state = QuotaState(pools={"modal-free": _modal_pool()})
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    captured_fn_kwargs: list[dict[str, Any]] = []

    class _FakeImage:
        @classmethod
        def debian_slim(cls, python_version: str) -> _FakeImage:
            return cls()

        def apt_install(self, *pkgs: str) -> _FakeImage:
            return self

        def pip_install(self, *pkgs: str) -> _FakeImage:
            return self

    class _FakeCall:
        def get(self) -> dict[str, Any]:
            return {"exec_status": "OK", "returncode": 0, "log_tail": "done", "files": {}, "elapsed_sec": 1.0}

        def cancel(self) -> None:
            pass

    class _FakeRemoteFn:
        def spawn(self, *args: Any) -> _FakeCall:
            return _FakeCall()

    class _FakeRunCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **kwargs: Any) -> Any:
            captured_fn_kwargs.append(kwargs)
            return lambda fn: _FakeRemoteFn()

        def run(self, client: Any = None) -> _FakeRunCtx:
            return _FakeRunCtx()

    class _FakeClient:
        @classmethod
        def from_credentials(cls, token_id: str, token_secret: str) -> _FakeClient:
            return cls()

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str, create_if_missing: bool = False) -> str:
            return f"vol:{name}"

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")
    monkeypatch.setitem(
        sys.modules,
        "modal",
        types.SimpleNamespace(App=_FakeApp, Image=_FakeImage, Client=_FakeClient, Volume=_FakeVolume),
    )

    provider = ModalProvider(
        backend=SdkModalBackend(cache_volume_name="qstrategy-feature-cache"),
        cache_volume_name="qstrategy-feature-cache",
    )

    cpu_spec = JobSpec(
        job_id="job-cpu8-only",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="none", min_vram_gb=0, cpu=8, mem_gb=16),
        max_minutes=60,
    )
    q_cpu = provider.quote(cpu_spec, state, now=now)
    assert isinstance(q_cpu, Quote)
    assert q_cpu.sku == "modal-cpu"
    assert q_cpu.extra["hourly_rate_usd"] == pytest.approx(
        compute_pessimistic_rate_usd_per_hour("modal-cpu", cpu_cores=8.0, mem_gb=16.0)
    )

    l4_spec = JobSpec(
        job_id="job-cpu8-l4",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24, cpu=8, mem_gb=16),
        max_minutes=60,
    )
    q_l4 = provider.quote(l4_spec, state, now=now)
    assert isinstance(q_l4, Quote)
    assert q_l4.sku == "modal-l4"
    assert q_l4.extra["hourly_rate_usd"] == pytest.approx(
        compute_pessimistic_rate_usd_per_hour("modal-l4", cpu_cores=8.0, mem_gb=16.0)
    )

    handle = provider.launch(l4_spec)
    assert handle.extra["cpu_cores"] == pytest.approx(8.0)
    for _ in range(50):
        if provider.poll(handle).state == AttemptState.SUCCEEDED:
            break
        time.sleep(0.02)
    assert provider.poll(handle).state == AttemptState.SUCCEEDED
    assert captured_fn_kwargs[0]["cpu"] == pytest.approx(8.0)
    assert captured_fn_kwargs[0]["gpu"] == "L4"


def test_launch_honors_spec_extra_cache_volume_name_override(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    backend = FakeModalBackend(tmp_path / "work1", execute_locally=False)
    provider = ModalProvider(backend=backend, cache_volume_name="default-vol", cache_mount_path="/cache")

    spec_override = JobSpec(
        job_id="job-vol-override",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=30,
        extra={"cache_volume_name": "qstrategy-feature-cache"},
    )
    provider.launch(spec_override)
    assert backend.requests[0].cache_volume_name == "qstrategy-feature-cache"
    assert backend.requests[0].env["GPUPIE_CACHE_DIR"] == "/cache"

    spec_blank = JobSpec(
        job_id="job-vol-blank",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=30,
        extra={"cache_volume_name": "   "},
    )
    provider.launch(spec_blank)
    assert backend.requests[1].cache_volume_name == "default-vol"

    no_default_backend = FakeModalBackend(tmp_path / "work2", execute_locally=False)
    no_default_provider = ModalProvider(backend=no_default_backend, cache_volume_name=None, cache_mount_path="/cache")
    no_default_provider.launch(spec_override)
    assert no_default_backend.requests[0].cache_volume_name == "qstrategy-feature-cache"
    assert no_default_backend.requests[0].env["GPUPIE_CACHE_DIR"] == "/cache"


def test_stop_modal_app_cli_and_error_handling(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess as _subprocess

    invoked_cmds: list[list[str]] = []

    def _ok_run(cmd: list[str], **kwargs: Any) -> Any:
        invoked_cmds.append(cmd)
        return _subprocess.CompletedProcess(cmd, 0, stdout="Stopped app\n", stderr="")

    monkeypatch.setattr("gpupie.providers.modal.subprocess.run", _ok_run)
    assert stop_modal_app("ap-abc123", modal_bin="/usr/local/bin/modal") is True
    assert invoked_cmds == [["/usr/local/bin/modal", "app", "stop", "-y", "ap-abc123"]]

    assert stop_modal_app("pending-job-1", modal_bin="/usr/local/bin/modal") is False
    assert stop_modal_app("modal-job-1-abcd1234", modal_bin="/usr/local/bin/modal") is False
    assert len(invoked_cmds) == 1

    def _fail_run(cmd: list[str], **kwargs: Any) -> Any:
        return _subprocess.CompletedProcess(cmd, 1, stdout="", stderr="app not found")

    monkeypatch.setattr("gpupie.providers.modal.subprocess.run", _fail_run)
    assert stop_modal_app("ap-missing", modal_bin="/usr/local/bin/modal") is False
    assert "[gpupie:modal] modal app stop ap-missing failed: app not found" in capsys.readouterr().err

    def _boom_run(cmd: list[str], **kwargs: Any) -> Any:
        raise OSError("exec failed")

    monkeypatch.setattr("gpupie.providers.modal.subprocess.run", _boom_run)
    assert stop_modal_app("ap-boom", modal_bin="/usr/local/bin/modal") is False
    assert "[gpupie:modal] modal app stop ap-boom failed: exec failed" in capsys.readouterr().err


def test_reap_dead_pid_stops_orphan_modal_app_and_records_sdk_app_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess as _subprocess
    import threading as _threading
    import time as _time
    import types as _types

    from gpupie.models import JobState, utc_now
    from gpupie.runtime import Runtime
    from gpupie.web import reap_all_providers

    proc = _subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    dead_pid = proc.pid

    ledger = Ledger(tmp_path / "modal-reap.db")
    ledger.upsert_pool(_modal_pool())

    stopped_apps: list[str] = []

    def _stopper(app_id: str) -> bool:
        if app_id == "ap-raises":
            raise RuntimeError("cli crashed")
        stopped_apps.append(app_id)
        return True

    provider = ModalProvider(backend=FakeModalBackend(tmp_path / "work"), app_stopper=_stopper)
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)
    runtime = Runtime(ledger=ledger, router=router, runner=runner, providers=[provider])

    now_iso = utc_now().isoformat()
    for job_id, handle_id in [
        ("job-dead-modal", "ap-orphan1234"),
        ("job-dead-pending", "pending-job-dead-pending-1"),
        ("job-dead-boom", "ap-raises"),
    ]:
        ledger.create_job(JobSpec(job_id=job_id, entry=["echo", "x"]), state=JobState.RUNNING)
        with ledger._connection() as conn:
            conn.execute(
                """
                INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("modal", job_id, 1, handle_id, now_iso, dead_pid, now_iso),
            )

    payload = reap_all_providers(runtime)
    by_job = {item["job_id"]: item for item in payload["reaped_slots"]}
    assert set(by_job) == {"job-dead-modal", "job-dead-pending", "job-dead-boom"}
    assert by_job["job-dead-modal"]["reason"] == "dead_pid"
    assert by_job["job-dead-modal"].get("remote_stopped") is True
    assert by_job["job-dead-pending"].get("remote_stopped") is None
    assert by_job["job-dead-boom"].get("remote_stopped") is None
    assert stopped_apps == ["ap-orphan1234"]
    assert "[gpupie:modal] failed to stop reaped app ap-raises: cli crashed" in capsys.readouterr().err

    gate = _threading.Event()
    observed_slot_handles: list[str] = []

    class _FakeImage:
        @classmethod
        def debian_slim(cls, python_version: str) -> _FakeImage:
            return cls()

        def apt_install(self, *pkgs: str) -> _FakeImage:
            return self

        def pip_install(self, *pkgs: str) -> _FakeImage:
            return self

    class _FakeCall:
        def get(self) -> dict[str, Any]:
            gate.wait(timeout=5.0)
            return {"exec_status": "OK", "returncode": 0, "log_tail": "done", "files": {}, "elapsed_sec": 1.0}

        def cancel(self) -> None:
            gate.set()

    class _FakeRemoteFn:
        def spawn(self, *args: Any) -> _FakeCall:
            return _FakeCall()

    class _FakeRunCtx:
        def __init__(self, app: Any) -> None:
            self._app = app

        def __enter__(self) -> None:
            self._app.app_id = "ap-live9876"
            return None

        def __exit__(self, *exc: Any) -> None:
            return None

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name
            self.app_id: str | None = None

        def function(self, **kwargs: Any) -> Any:
            return lambda fn: _FakeRemoteFn()

        def run(self, client: Any = None) -> _FakeRunCtx:
            return _FakeRunCtx(self)

    class _FakeClient:
        @classmethod
        def from_credentials(cls, token_id: str, token_secret: str) -> _FakeClient:
            return cls()

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str, create_if_missing: bool = False) -> str:
            return f"vol:{name}"

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")
    monkeypatch.setitem(
        sys.modules,
        "modal",
        _types.SimpleNamespace(App=_FakeApp, Image=_FakeImage, Client=_FakeClient, Volume=_FakeVolume),
    )

    code_dir = tmp_path / "sdk_code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    sdk_ledger = Ledger(tmp_path / "sdk-app-id.db")
    sdk_ledger.upsert_pool(_modal_pool())
    sdk_provider = ModalProvider(backend=SdkModalBackend(), app_stopper=_stopper)
    sdk_router = Router(providers=[sdk_provider], ledger=sdk_ledger)
    sdk_runner = JobRunner(
        router=sdk_router,
        ledger=sdk_ledger,
        outputs_root=tmp_path / "sdk_outputs",
        poll_interval_sec=0.01,
    )

    spec = JobSpec(
        job_id="job-sdk-appid",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=30,
    )

    result_box: list[Any] = []
    t = _threading.Thread(target=lambda: result_box.append(sdk_runner.run(spec)), daemon=True)
    t.start()
    try:
        for _ in range(200):
            with sdk_ledger._connection() as conn:
                row = conn.execute(
                    "SELECT handle_id FROM active_slots WHERE job_id = ?",
                    ("job-sdk-appid",),
                ).fetchone()
            if row is not None and row["handle_id"] == "ap-live9876":
                observed_slot_handles.append(row["handle_id"])
                break
            _time.sleep(0.01)
    finally:
        gate.set()
        t.join(timeout=5.0)

    assert observed_slot_handles == ["ap-live9876"]
    assert len(result_box) == 1
    assert result_box[0].status == "ok"


def test_stop_modal_app_falls_back_to_venv_sibling_when_not_on_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as _subprocess

    sys_bin = tmp_path / "usr_bin"
    sys_bin.mkdir()
    real_python = sys_bin / "python3"
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")

    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_python = venv_bin / "python3"
    venv_python.symlink_to(real_python)
    venv_modal = venv_bin / "modal"
    venv_modal.write_text("#!/bin/sh\n", encoding="utf-8")

    invoked_cmds: list[list[str]] = []

    def _ok_run(cmd: list[str], **kwargs: Any) -> Any:
        invoked_cmds.append(cmd)
        return _subprocess.CompletedProcess(cmd, 0, stdout="Stopped\n", stderr="")

    monkeypatch.setattr("gpupie.providers.modal.subprocess.run", _ok_run)
    monkeypatch.setattr("gpupie.providers.modal.sys.executable", str(venv_python))
    monkeypatch.setattr("gpupie.providers.modal.shutil.which", lambda _: None)

    assert stop_modal_app("ap-venv123") is True
    assert invoked_cmds == [[str(venv_modal), "app", "stop", "-y", "ap-venv123"]]

    invoked_cmds.clear()
    monkeypatch.setattr("gpupie.providers.modal.shutil.which", lambda _: "/opt/bin/modal")
    assert stop_modal_app("ap-path456") is True
    assert invoked_cmds == [["/opt/bin/modal", "app", "stop", "-y", "ap-path456"]]

    invoked_cmds.clear()
    venv_modal.unlink()
    monkeypatch.setattr("gpupie.providers.modal.shutil.which", lambda _: None)
    assert stop_modal_app("ap-missing789") is False
    assert invoked_cmds == []


def test_modal_rate_limit_classified_as_capacity_not_quota_exhausted() -> None:
    from gpupie.providers.modal import _classify_modal_exception_signal

    class ResourceExhaustedError(Exception):
        pass

    transient_cases = [
        ResourceExhaustedError("App create rate limit exceeded. Please wait and retry."),
        ResourceExhaustedError("API token rate limit exceeded"),
        ResourceExhaustedError("rate_limit exceeded for workspace"),
        RuntimeError("HTTP 429 Too Many Requests"),
        RuntimeError("Please wait and retry your request"),
    ]
    for exc in transient_cases:
        signal = _classify_modal_exception_signal(exc)
        assert signal == "capacity_rate_limited"
        assert classify_failure(None, str(exc), signal) == FailureClass.CAPACITY

    token_bucket_exc = ResourceExhaustedError("token bucket exhausted")
    token_bucket_signal = _classify_modal_exception_signal(token_bucket_exc)
    assert not token_bucket_signal.startswith("auth_")
    assert classify_failure(None, str(token_bucket_exc), token_bucket_signal) == FailureClass.CAPACITY

    auth_cases = [
        RuntimeError("Invalid token provided"),
        RuntimeError("Expired token"),
        RuntimeError("Missing token for workspace"),
        RuntimeError("Unauthorized request"),
        RuntimeError("Unauthenticated client"),
        RuntimeError("Authentication failed"),
    ]
    for exc in auth_cases:
        signal = _classify_modal_exception_signal(exc)
        assert signal.startswith("auth_")
        assert classify_failure(None, str(exc), signal) == FailureClass.AUTH

    quota_cases = [
        ResourceExhaustedError("Out of free credit for this workspace"),
        RuntimeError("Billing account suspended"),
        RuntimeError("Workspace spending limit reached"),
        RuntimeError("Monthly spending cap reached"),
        RuntimeError("Monthly quota exceeded"),
        RuntimeError("Insufficient funds"),
    ]
    for exc in quota_cases:
        signal = _classify_modal_exception_signal(exc)
        assert signal.startswith("quota_")
        assert classify_failure(None, str(exc), signal) == FailureClass.QUOTA_EXHAUSTED


def test_modal_app_create_rate_limit_does_not_exhaust_pool_for_24h(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types as _types

    class ResourceExhaustedError(Exception):
        pass

    class _FakeImage:
        @classmethod
        def debian_slim(cls, python_version: str) -> _FakeImage:
            return cls()

        def apt_install(self, *pkgs: str) -> _FakeImage:
            return self

        def pip_install(self, *pkgs: str) -> _FakeImage:
            return self

    class _FakeRunCtx:
        def __enter__(self) -> None:
            raise ResourceExhaustedError("App create rate limit exceeded. Please wait and retry.")

        def __exit__(self, *exc: Any) -> None:
            return None

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **kwargs: Any) -> Any:
            return lambda fn: fn

        def run(self, client: Any = None) -> _FakeRunCtx:
            return _FakeRunCtx()

    class _FakeClient:
        @classmethod
        def from_credentials(cls, token_id: str, token_secret: str) -> _FakeClient:
            return cls()

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str, create_if_missing: bool = False) -> str:
            return f"vol:{name}"

    monkeypatch.setenv("MODAL_TOKEN_ID", "ak-test")
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "as-secret")
    monkeypatch.setitem(
        sys.modules,
        "modal",
        _types.SimpleNamespace(App=_FakeApp, Image=_FakeImage, Client=_FakeClient, Volume=_FakeVolume),
    )

    code_dir = tmp_path / "rate_limit_code"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    ledger = Ledger(tmp_path / "rate-limit.db")
    ledger.upsert_pool(_modal_pool(granted=30.0, used_metered=11.25))
    provider = ModalProvider(backend=SdkModalBackend())
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(
        router=router,
        ledger=ledger,
        outputs_root=tmp_path / "outputs",
        poll_interval_sec=0.01,
    )

    spec = JobSpec(
        job_id="job-modal-rate-limit",
        entry=[sys.executable, "run.py"],
        code=CodeRef(uri=str(code_dir)),
        resources=ResourceReq(gpu="l4", min_vram_gb=24),
        max_minutes=30,
    )
    res = runner.run(spec)
    assert res.status == "failed"
    assert res.failure == FailureClass.CAPACITY
    assert res.attempts[0].failure == FailureClass.CAPACITY
    assert "rate limit exceeded" in res.attempts[0].log_tail.lower()

    pool = ledger.get_pool("modal-free")
    assert pool is not None
    assert pool.exhausted_until is None
    state = ledger.get_quota_state()
    assert ("modal", "modal-l4") in state.cooldowns
    assert state.cooldowns[("modal", "modal-l4")].reason == "CAPACITY"
