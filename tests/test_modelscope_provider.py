from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from gpupie.models import (
    AttemptState,
    CodeRef,
    Cooldown,
    FailureClass,
    Handle,
    JobSpec,
    Pool,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
    SlotState,
    utc_now,
)
from gpupie.providers.modelscope import (
    AuthError,
    InfraTransientError,
    ModelScopeBackend,
    ModelScopeNotebookInfo,
    ModelScopeProvider,
)


class FakeModelScopeBackend:
    def __init__(
        self,
        notebooks: list[ModelScopeNotebookInfo] | None = None,
        *,
        list_error: Exception | None = None,
        execute_override: Any = None,
    ) -> None:
        self.notebooks = list(notebooks or [])
        self.list_error = list_error
        self.execute_override = execute_override
        self.executed_codes: list[str] = []
        self.list_calls = 0

    def list_notebooks(self) -> list[ModelScopeNotebookInfo]:
        self.list_calls += 1
        if self.list_error is not None:
            raise self.list_error
        return list(self.notebooks)

    def execute_code(
        self,
        notebook: ModelScopeNotebookInfo,
        code: str,
        timeout_sec: float = 60.0,
    ) -> tuple[bool, str, str]:
        self.executed_codes.append(code)
        if self.execute_override is not None:
            return self.execute_override(notebook, code, timeout_sec)
        buf = io.StringIO()
        ns: dict[str, Any] = {}
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<modelscope-fake>", "exec"), ns, ns)
            return True, buf.getvalue(), ""
        except Exception as exc:
            return False, buf.getvalue(), f"{type(exc).__name__}: {exc}"


def _make_state(
    *,
    remaining_hours: float = 36.0,
    used_hours: float = 0.0,
    active_slots: int = 0,
    slot_limit: int = 1,
    circuit_broken: set[str] | None = None,
    cooldowns: dict[tuple[str, str], Cooldown] | None = None,
) -> QuotaState:
    return QuotaState(
        pools={
            "modelscope-free": Pool(
                name="modelscope-free",
                provider="modelscope",
                unit="hour",
                granted=remaining_hours,
                used_metered=used_hours,
                safety_cap_ratio=0.9,
                cash_equiv_rate=0.4,
                is_cash=False,
                est_demand_per_day=2.0,
                shadow_k=2.0,
                min_reserved_vram_gb=0,
            )
        },
        slots={"modelscope": SlotState(provider="modelscope", active=active_slots, limit=slot_limit)},
        circuit_broken=set(circuit_broken or set()),
        cooldowns=dict(cooldowns or {}),
    )


def _make_spec(**kwargs: Any) -> JobSpec:
    defaults: dict[str, Any] = {
        "job_id": "job-ms-test",
        "entry": [sys.executable, "-c", "print('ok')"],
        "resources": ResourceReq(gpu="a10", min_vram_gb=16, cpu=4, mem_gb=16, gpus=1),
        "max_minutes": 30,
        "est_minutes": 10,
    }
    defaults.update(kwargs)
    return JobSpec(**defaults)


def test_capabilities_and_quote_skus_and_aliases() -> None:
    backend = FakeModelScopeBackend()
    assert isinstance(backend, ModelScopeBackend)
    provider = ModelScopeProvider(backend=backend)
    caps = provider.capabilities()

    assert provider.name == "modelscope"
    assert caps.provider == "modelscope"
    assert caps.trust_class == "private"
    assert caps.max_slots == 1
    assert {s.sku for s in caps.skus} == {"modelscope-a10", "modelscope-cpu"}

    state = _make_state()

    q_a10 = provider.quote(_make_spec(resources=ResourceReq(gpu="a10", min_vram_gb=24)), state)
    assert isinstance(q_a10, Quote)
    assert q_a10.sku == "modelscope-a10"
    assert q_a10.vram_gb == 24
    assert q_a10.pool == "modelscope-free"

    q_a10g = provider.quote(_make_spec(resources=ResourceReq(gpu="a10g", min_vram_gb=24)), state)
    assert isinstance(q_a10g, Quote)
    assert q_a10g.sku == "modelscope-a10"

    q_cpu = provider.quote(_make_spec(resources=ResourceReq(gpu="none", min_vram_gb=0, cpu=8, mem_gb=32)), state)
    assert isinstance(q_cpu, Quote)
    assert q_cpu.sku == "modelscope-cpu"
    assert q_cpu.est_cost_units == 0.0

    q_any_vram = provider.quote(_make_spec(resources=ResourceReq(gpu=None, min_vram_gb=20)), state)
    assert isinstance(q_any_vram, Quote)
    assert q_any_vram.sku == "modelscope-a10"


def test_quote_rejections() -> None:
    provider = ModelScopeProvider(backend=FakeModelScopeBackend())
    state = _make_state()

    rej_vram = provider.quote(_make_spec(resources=ResourceReq(gpu=None, min_vram_gb=40)), state)
    assert isinstance(rej_vram, Reject)
    assert rej_vram.reason == RejectReason.VRAM

    rej_cpu = provider.quote(_make_spec(resources=ResourceReq(gpu="a10", cpu=16)), state)
    assert isinstance(rej_cpu, Reject)
    assert rej_cpu.reason == RejectReason.INSUFFICIENT_CPU

    rej_mem = provider.quote(_make_spec(resources=ResourceReq(gpu="a10", mem_gb=64)), state)
    assert isinstance(rej_mem, Reject)
    assert rej_mem.reason == RejectReason.INSUFFICIENT_MEM

    rej_runtime = provider.quote(_make_spec(resources=ResourceReq(gpu="a10"), max_minutes=300, checkpointable=False), state)
    assert isinstance(rej_runtime, Reject)
    assert rej_runtime.reason == RejectReason.RUNTIME_LIMIT

    ok_ckpt = provider.quote(_make_spec(resources=ResourceReq(gpu="a10"), max_minutes=350, checkpointable=True), state)
    assert isinstance(ok_ckpt, Quote)

    rej_runtime_hard = provider.quote(
        _make_spec(resources=ResourceReq(gpu="a10"), max_minutes=400, checkpointable=True), state
    )
    assert isinstance(rej_runtime_hard, Reject)
    assert rej_runtime_hard.reason == RejectReason.RUNTIME_LIMIT

    rej_gpus = provider.quote(_make_spec(resources=ResourceReq(gpu="a10", gpus=2)), state)
    assert isinstance(rej_gpus, Reject)
    assert rej_gpus.reason == RejectReason.UNSUPPORTED

    rej_slot = provider.quote(_make_spec(), _make_state(active_slots=1, slot_limit=1))
    assert isinstance(rej_slot, Reject)
    assert rej_slot.reason == RejectReason.NO_SLOT

    rej_cb = provider.quote(_make_spec(), _make_state(circuit_broken={"modelscope"}))
    assert isinstance(rej_cb, Reject)
    assert rej_cb.reason == RejectReason.COOLDOWN

    rej_empty = provider.quote(_make_spec(), _make_state(remaining_hours=1.0, used_hours=0.9))
    assert isinstance(rej_empty, Reject)
    assert rej_empty.reason == RejectReason.POOL_EMPTY

    rej_cd = provider.quote(
        _make_spec(resources=ResourceReq(gpu="a10")),
        _make_state(
            cooldowns={
                ("modelscope", "modelscope-a10"): Cooldown(
                    provider="modelscope",
                    sku="modelscope-a10",
                    until=utc_now() + timedelta(minutes=10),
                    reason="transient",
                )
            }
        ),
    )
    assert isinstance(rej_cd, Reject)
    assert rej_cd.reason == RejectReason.COOLDOWN


def test_launch_raises_transient_when_notebook_stopped() -> None:
    stopped_nb = ModelScopeNotebookInfo(
        accelerator_type="GPU",
        status="Stopped",
        instance_id="dsw-stopped-1",
        jupyter_url=None,
        remaining_quota_sec=129600,
        cpu=8,
        memory=32,
        gpu_memory=24,
    )
    provider = ModelScopeProvider(backend=FakeModelScopeBackend([stopped_nb]))

    with pytest.raises(InfraTransientError) as exc_info:
        provider.launch(_make_spec(extra={"skip_code_bundle": True}))

    assert exc_info.value.failure_class == FailureClass.INFRA_TRANSIENT
    assert exc_info.value.provider_signal == "modelscope_notebook_stopped"
    assert "https://modelscope.cn/my/mynotebook" in str(exc_info.value)


def test_full_lifecycle_gpu_notebook_with_chunked_bundle_rclone_env_telemetry_and_outputs(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "local_ws"
    workspace.mkdir()
    (workspace / "helper.py").write_text("VALUE = 'from-bundle'\n", encoding="utf-8")
    (workspace / "payload.txt").write_text("x" * 2048, encoding="utf-8")
    (workspace / "run.py").write_text(
        (
            "import json, os, pathlib, time\n"
            "import helper\n"
            "out = pathlib.Path(os.environ['MAGPIE_OUT'])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "rclone_exists = os.path.isfile(os.environ.get('RCLONE_CONFIG', ''))\n"
            "print(f'hello {helper.VALUE} env={os.environ.get(\"CUSTOM_FLAG\")} rclone={rclone_exists}')\n"
            "time.sleep(0.35)\n"
            "(out / 'metrics.json').write_text(json.dumps({'ok': True, 'val': helper.VALUE}), encoding='utf-8')\n"
            "(out / 'nested').mkdir(exist_ok=True)\n"
            "(out / 'nested' / 'notes.txt').write_text('kept', encoding='utf-8')\n"
            "(out / 'skip.bin').write_bytes(b'ignored')\n"
        ),
        encoding="utf-8",
    )

    rclone_file = tmp_path / "rclone.conf"
    rclone_file.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    remote_root_base = tmp_path / "remote_workspace" / ".gpupie_runs"

    running_nb = ModelScopeNotebookInfo(
        accelerator_type="GPU",
        status="Running",
        instance_id="dsw-n3m5lo0teu889hbiv0",
        jupyter_url="https://dsw-gateway-cn-hangzhou.data.aliyun.com/dsw-2465126/lab/login?appId=MAAS&authCode=abc",
        remaining_quota_sec=129600,
        cpu=8,
        memory=32,
        gpu_memory=24,
    )
    backend = FakeModelScopeBackend([running_nb])
    provider = ModelScopeProvider(
        backend=backend,
        rclone_config_path=rclone_file,
        upload_raw_chunk_bytes=256,
        remote_runs_root=str(remote_root_base),
    )

    spec = _make_spec(
        job_id="job-e2e-ms",
        code=CodeRef(uri=str(workspace)),
        entry=[sys.executable, "run.py"],
        extra={
            "env": {"CUSTOM_FLAG": "alpha-42"},
            "pull_globs": ["*.json", "nested/*.txt"],
        },
    )

    handle = provider.launch(spec)
    assert handle.provider == "modelscope"
    assert handle.sku == "modelscope-a10"
    assert handle.remote_id == "dsw-n3m5lo0teu889hbiv0"
    assert handle.extra["pid"] is not None

    chunk_uploads = [c for c in backend.executed_codes if "base64.b64decode" in c and "code.tar.gz" in c]
    assert len(chunk_uploads) >= 2

    first_status = provider.poll(handle)
    assert first_status.state in (AttemptState.RUNNING, AttemptState.SUCCEEDED)

    final_status = first_status
    deadline = time.monotonic() + 10.0
    while final_status.state == AttemptState.RUNNING and time.monotonic() < deadline:
        time.sleep(0.1)
        final_status = provider.poll(handle)

    assert final_status.state == AttemptState.SUCCEEDED
    assert final_status.exit_code == 0
    assert "cpu_util_avg" in final_status.telemetry

    log_text = provider.logs(handle, tail=50)
    assert "hello from-bundle env=alpha-42 rclone=True" in log_text

    rclone_remote = Path(str(handle.extra["rclone_path"]))
    assert not rclone_remote.exists()

    dest_dir = tmp_path / "fetched_outputs"
    fetched = provider.fetch_outputs(handle, str(dest_dir))
    assert fetched == ["metrics.json", "nested/notes.txt"]
    assert json.loads((dest_dir / "metrics.json").read_text(encoding="utf-8")) == {
        "ok": True,
        "val": "from-bundle",
    }
    assert (dest_dir / "nested" / "notes.txt").read_text(encoding="utf-8") == "kept"
    assert not (dest_dir / "skip.bin").exists()

    assert provider.reap_orphans() == []


def test_fetch_outputs_rejects_path_traversal(tmp_path: Path) -> None:
    running_nb = ModelScopeNotebookInfo(
        accelerator_type="GPU",
        status="Running",
        instance_id="dsw-sec-1",
        jupyter_url="https://dsw-gateway-cn-hangzhou.data.aliyun.com/dsw-111/lab",
    )

    def _malicious_exec(nb: ModelScopeNotebookInfo, code: str, timeout_sec: float) -> tuple[bool, str, str]:
        payload = {
            "../escape.txt": base64.b64encode(b"evil").decode("ascii"),
            "/etc/passwd": base64.b64encode(b"evil2").decode("ascii"),
            "sub/../../escape2.txt": base64.b64encode(b"evil3").decode("ascii"),
            "safe/output.txt": base64.b64encode(b"good").decode("ascii"),
        }
        return True, json.dumps(payload), ""

    provider = ModelScopeProvider(backend=FakeModelScopeBackend([running_nb], execute_override=_malicious_exec))
    h = Handle(
        provider="modelscope",
        sku="modelscope-a10",
        pool="modelscope-free",
        job_id="job-sec",
        attempt=1,
        remote_id="dsw-sec-1",
        extra={
            "instance_id": "dsw-sec-1",
            "jupyter_url": running_nb.jupyter_url,
            "accelerator_type": "GPU",
            "out_dir": "/mnt/workspace/.gpupie_runs/job-sec/attempt-1/out",
        },
    )

    dest = tmp_path / "out_dest"
    written = provider.fetch_outputs(h, str(dest))
    assert written == ["safe/output.txt"]
    assert (dest / "safe" / "output.txt").read_bytes() == b"good"
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "escape2.txt").exists()


def test_cancel_terminates_detached_process(tmp_path: Path) -> None:
    running_nb = ModelScopeNotebookInfo(
        accelerator_type="CPU",
        status="Running",
        instance_id="dsw-cpu-1",
        jupyter_url="https://dsw-gateway-cn-hangzhou.data.aliyun.com/dsw-222/lab",
        remaining_quota_sec=-1,
        cpu=8,
        memory=32,
        gpu_memory=0,
    )
    backend = FakeModelScopeBackend([running_nb])
    provider = ModelScopeProvider(
        backend=backend,
        remote_runs_root=str(tmp_path / "remote_runs"),
    )
    spec = _make_spec(
        job_id="job-cancel-ms",
        resources=ResourceReq(gpu="none", min_vram_gb=0, cpu=4, mem_gb=8),
        entry=[sys.executable, "-c", "import time; time.sleep(30)"],
        extra={"skip_code_bundle": True},
    )
    handle = provider.launch(spec)
    assert handle.sku == "modelscope-cpu"
    assert provider.poll(handle).state == AttemptState.RUNNING

    provider.cancel(handle)
    deadline = time.monotonic() + 5.0
    status = provider.poll(handle)
    while status.state == AttemptState.RUNNING and time.monotonic() < deadline:
        time.sleep(0.1)
        status = provider.poll(handle)
    assert status.state == AttemptState.FAILED


def test_reconcile_usage_ok_and_auth_error() -> None:
    running_nb = ModelScopeNotebookInfo(
        accelerator_type="GPU",
        status="Running",
        instance_id="dsw-ok-1",
        jupyter_url="https://dsw-gateway-cn-hangzhou.data.aliyun.com/dsw-333/lab",
    )
    backend_ok = FakeModelScopeBackend([running_nb])
    provider_ok = ModelScopeProvider(backend=backend_ok)
    assert provider_ok.reconcile_usage() == []
    assert backend_ok.list_calls == 1

    backend_auth = FakeModelScopeBackend(
        list_error=AuthError("auth_modelscope_login_required", "not logged in")
    )
    provider_auth = ModelScopeProvider(backend=backend_auth)
    with pytest.raises(AuthError) as exc_info:
        provider_auth.reconcile_usage()
    assert exc_info.value.failure_class == FailureClass.AUTH
    assert exc_info.value.provider_signal == "auth_modelscope_login_required"
