from __future__ import annotations

import base64
import io
import json
import urllib.error
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from gpupie.classifier import classify_failure
from gpupie.models import (
    AttemptState,
    CodeRef,
    FailureClass,
    JobSpec,
    Lease,
    Pool,
    Provider,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    ResourceReq,
    utc_now,
)
from gpupie.providers.colab import (
    FORBIDDEN_ACCELERATORS,
    ColabAuthError,
    ColabCapacityError,
    ColabMCPClient,
    ColabProvider,
    ColabSlotOccupiedError,
    ColabTokenManager,
    ColabTransientError,
    _extract_remaining_cu,
)


def _colab_quota_state(remaining_cu: float = 400.0, granted: float = 500.0) -> QuotaState:
    return QuotaState(
        pools={
            "colab-cu": Pool(
                name="colab-cu",
                provider="colab",
                unit="cu",
                granted=granted,
                used_metered=max(0.0, granted - remaining_cu),
                safety_cap_ratio=1.0,
                cash_equiv_rate=0.1,
                is_cash=False,
                est_demand_per_day=10.0,
            )
        }
    )


class FakeHTTPResponse:
    def __init__(self, body: bytes, content_type: str = "application/json") -> None:
        self._body = body
        self.headers = {"Content-Type": content_type}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_capabilities_and_quote_a100_l4_t4_vram_runtime() -> None:
    provider = ColabProvider(transport=lambda name, args, timeout: (False, "{}", {}))
    assert isinstance(provider, Provider)
    assert provider.name == "colab"
    assert "T4" in FORBIDDEN_ACCELERATORS

    caps = provider.capabilities()
    assert caps.provider == "colab"
    assert caps.trust_class == "private"
    assert {sku.sku for sku in caps.skus} == {"colab-h100", "colab-a100", "colab-l4", "colab-cpu-highmem"}
    by_sku = {sku.sku: sku for sku in caps.skus}
    assert by_sku["colab-h100"].gpu == "h100"
    assert by_sku["colab-h100"].vram_gb == 80
    assert by_sku["colab-h100"].gpus == 1
    assert by_sku["colab-h100"].cpu_cores == pytest.approx(12.0)
    assert by_sku["colab-h100"].mem_gb == pytest.approx(167.0)
    assert by_sku["colab-h100"].pool == "colab-cu"
    assert by_sku["colab-h100"].max_runtime_minutes == 720
    assert by_sku["colab-h100"].units_per_hour == pytest.approx(11.8)
    assert by_sku["colab-h100"].speed_factor == pytest.approx(1.6)
    assert by_sku["colab-h100"].setup_sec == 45
    assert by_sku["colab-h100"].extra == {
        "variant": "VARIANT_GPU",
        "accelerator": "H100",
        "shape": "SHAPE_STANDARD",
    }
    assert by_sku["colab-a100"].vram_gb == 40
    assert by_sku["colab-a100"].cpu_cores == pytest.approx(12.0)
    assert by_sku["colab-a100"].mem_gb == pytest.approx(83.0)
    assert by_sku["colab-a100"].pool == "colab-cu"
    assert by_sku["colab-a100"].max_runtime_minutes == 1440
    assert by_sku["colab-a100"].units_per_hour == pytest.approx(8.9)
    assert by_sku["colab-a100"].extra["shape"] == "SHAPE_HIGHMEM"
    assert by_sku["colab-l4"].vram_gb == 24
    assert by_sku["colab-l4"].cpu_cores == pytest.approx(12.0)
    assert by_sku["colab-l4"].mem_gb == pytest.approx(53.0)
    assert by_sku["colab-l4"].pool == "colab-cu"
    assert by_sku["colab-l4"].max_runtime_minutes == 1440
    assert by_sku["colab-l4"].units_per_hour == pytest.approx(1.9)
    assert by_sku["colab-l4"].extra["shape"] == "SHAPE_STANDARD"
    assert by_sku["colab-cpu-highmem"].gpu == "none"
    assert by_sku["colab-cpu-highmem"].vram_gb == 0
    assert by_sku["colab-cpu-highmem"].gpus == 1
    assert by_sku["colab-cpu-highmem"].cpu_cores == pytest.approx(8.0)
    assert by_sku["colab-cpu-highmem"].mem_gb == pytest.approx(51.0)
    assert by_sku["colab-cpu-highmem"].pool == "colab-cu"
    assert by_sku["colab-cpu-highmem"].max_runtime_minutes == 720
    assert by_sku["colab-cpu-highmem"].units_per_hour == pytest.approx(0.11)
    assert by_sku["colab-cpu-highmem"].speed_factor == pytest.approx(1.0)
    assert by_sku["colab-cpu-highmem"].setup_sec == 20
    assert by_sku["colab-cpu-highmem"].extra == {
        "variant": "VARIANT_CPU",
        "accelerator": "NONE",
        "shape": "SHAPE_HIGHMEM",
    }

    state = _colab_quota_state()

    l4_quote = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="l4", min_vram_gb=16), max_minutes=60),
        state,
    )
    assert isinstance(l4_quote, Quote)
    assert l4_quote.sku == "colab-l4"
    assert l4_quote.pool == "colab-cu"
    assert l4_quote.vram_gb == 24

    a100_quote = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="a100-40", min_vram_gb=32), max_minutes=60),
        state,
    )
    assert isinstance(a100_quote, Quote)
    assert a100_quote.sku == "colab-a100"
    assert a100_quote.vram_gb == 40

    h100_quote = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(min_vram_gb=80), max_minutes=60),
        state,
    )
    assert isinstance(h100_quote, Quote)
    assert h100_quote.sku == "colab-h100"
    assert h100_quote.vram_gb == 80

    t4_reject = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="t4", min_vram_gb=16), max_minutes=60),
        state,
    )
    assert isinstance(t4_reject, Reject)
    assert t4_reject.reason == RejectReason.DISALLOWED

    vram_reject = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(min_vram_gb=96), max_minutes=60),
        state,
    )
    assert isinstance(vram_reject, Reject)
    assert vram_reject.reason == RejectReason.VRAM

    runtime_reject = provider.quote(
        JobSpec(
            entry=["python3", "train.py"],
            resources=ResourceReq(min_vram_gb=16),
            max_minutes=1300,
            checkpointable=False,
        ),
        state,
    )
    assert isinstance(runtime_reject, Reject)
    assert runtime_reject.reason == RejectReason.RUNTIME_LIMIT

    with pytest.raises(ValueError, match="Forbidden Colab accelerator"):
        provider.client.create_runtime(variant="VARIANT_GPU", accelerator="T4", shape="SHAPE_STANDARD")


def test_full_lifecycle_chunked_upload_popen_env_and_lease_reuse(tmp_path: Path) -> None:
    code_dir = tmp_path / "project"
    code_dir.mkdir()
    (code_dir / "train.py").write_text("print('hello')\n" + ("x" * 2048), encoding="utf-8")
    (code_dir / "helper.py").write_text("VALUE = 42\n" + ("y" * 2048), encoding="utf-8")

    calls: list[tuple[str, dict[str, Any]]] = []
    poll_responses = iter(
        [
            {"stdout": json.dumps({"done": False, "rc": None, "alive": True})},
            {"stdout": json.dumps({"done": True, "rc": 0, "alive": False})},
        ]
    )

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        calls.append((name, args))
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-a100-1"}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": "projects/p/locations/us/sessions/sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "54321\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                return False, "{}", next(poll_responses)
            if "json.dumps({'log': text})" in code:
                return False, "{}", {"stdout": json.dumps({"log": "epoch 1\nepoch 2\ndone"})}
            if "os.walk(root)" in code:
                encoded = base64.b64encode(b'{"acc": 0.99}').decode("ascii")
                return False, "{}", {"stdout": json.dumps({"metrics.json": encoded, "../escape.txt": encoded})}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport, upload_raw_chunk_bytes=60)
    spec = JobSpec(
        job_id="job-colab-001",
        resources=ResourceReq(gpu="a100-40", min_vram_gb=32),
        code=CodeRef(uri=str(code_dir)),
        entry=["python3", "train.py", "--epochs", "2"],
        max_minutes=90,
        extra={"_attempt": 2},
    )

    handle = provider.launch(spec)
    assert handle.provider == "colab"
    assert handle.sku == "colab-a100"
    assert handle.pool == "colab-cu"
    assert handle.remote_id == "projects/p/locations/us/runtimes/rt-a100-1"
    assert handle.workdir == "/tmp/gpupie_job-colab-001"
    assert handle.extra["pid"] == 54321
    assert handle.extra["pid_path"] == "/tmp/gpupie_job-colab-001/attempt_2.pid"
    assert handle.extra["log_path"] == "/tmp/gpupie_job-colab-001/attempt_2.log"
    assert handle.extra["rc_path"] == "/tmp/gpupie_job-colab-001/attempt_2.rc"
    assert handle.extra["reused_lease"] is False

    create_calls = [c for c in calls if c[0] == "create_runtime"]
    assert len(create_calls) == 1
    assert create_calls[0][1]["runtime"]["runtimeSpec"] == {
        "variant": "VARIANT_GPU",
        "accelerator": "A100",
        "shape": "SHAPE_HIGHMEM",
    }

    chunk_calls = [
        c for c in calls if c[0] == "execute_code" and "base64.b64decode" in str(c[1].get("code", ""))
    ]
    assert len(chunk_calls) >= 2
    for _, c_args in chunk_calls:
        code = str(c_args["code"])
        assert len(code.encode("utf-8")) <= 400_500

    launch_calls = [
        c for c in calls if c[0] == "execute_code" and "subprocess.Popen" in str(c[1].get("code", ""))
    ]
    assert len(launch_calls) == 1
    launch_code = str(launch_calls[0][1]["code"])
    assert "start_new_session=True" in launch_code
    for env_key in (
        "MAGPIE_IN",
        "MAGPIE_OUT",
        "MAGPIE_CKPT",
        "MAGPIE_JOB_ID",
        "MAGPIE_ATTEMPT",
        "MAGPIE_DEADLINE",
    ):
        assert env_key in launch_code
    assert "/tmp/gpupie_job-colab-001/in" in launch_code
    assert "/tmp/gpupie_job-colab-001/out" in launch_code
    assert "/tmp/gpupie_job-colab-001/ckpt" in launch_code

    s1 = provider.poll(handle)
    assert s1.state == AttemptState.RUNNING
    s2 = provider.poll(handle)
    assert s2.state == AttemptState.SUCCEEDED
    assert s2.exit_code == 0

    log_text = provider.logs(handle, tail=50)
    assert "epoch 2" in log_text

    out_dest = tmp_path / "fetched"
    artifacts = provider.fetch_outputs(handle, str(out_dest))
    assert artifacts == ["metrics.json"]
    assert (out_dest / "metrics.json").read_text(encoding="utf-8") == '{"acc": 0.99}'
    assert not (tmp_path / "escape.txt").exists()

    provider.cancel(handle)
    kill_calls = [c for c in calls if c[0] == "execute_code" and "os.killpg" in str(c[1].get("code", ""))]
    assert len(kill_calls) == 1

    valid_lease = Lease(
        lease_id="lease-a100-1",
        provider="colab",
        sku="colab-a100",
        env_hash=spec.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "projects/p/locations/us/runtimes/rt-a100-1",
            "session_name": "projects/p/locations/us/sessions/sess-1",
        },
    )
    handle2 = provider.launch(spec, lease=valid_lease)
    assert handle2.extra["reused_lease"] is True
    assert handle2.remote_id == "projects/p/locations/us/runtimes/rt-a100-1"
    assert len([c for c in calls if c[0] == "create_runtime"]) == 1


def test_precondition_check_failed_distinguishes_occupied_slot_vs_capacity_shortage() -> None:
    def occupied_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return True, "Precondition check failed.", None
        if name == "list_runtimes":
            return (
                False,
                "{}",
                {
                    "runtimes": [
                        {
                            "name": "projects/p/locations/us/runtimes/rt-warm-l4",
                            "state": "RUNNING",
                            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                        }
                    ]
                },
            )
        if name == "execute_code":
            return True, "FAILED_PRECONDITION: Precondition check failed.", None
        return False, "{}", {}

    occupied_provider = ColabProvider(transport=occupied_transport)
    spec = JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="a100-40", min_vram_gb=32))
    with pytest.raises(ColabSlotOccupiedError) as exc_info:
        occupied_provider.launch(spec)
    assert exc_info.value.failure_class == FailureClass.INFRA_TRANSIENT
    assert exc_info.value.occupied_runtimes == ["projects/p/locations/us/runtimes/rt-warm-l4"]
    assert classify_failure(None, str(exc_info.value), exc_info.value.provider_signal) == FailureClass.INFRA_TRANSIENT

    from gpupie.models import Handle

    dummy_handle = Handle(
        provider="colab",
        sku="colab-a100",
        pool="colab-cu",
        job_id="job-precond",
        attempt=1,
        remote_id="projects/p/locations/us/runtimes/rt-a100",
        extra={"session_name": "sess-1", "rc_path": "/tmp/a.rc", "pid_path": "/tmp/a.pid"},
    )
    poll_occupied = occupied_provider.poll(dummy_handle)
    assert poll_occupied.state == AttemptState.FAILED
    assert poll_occupied.extra["precondition_cause"] == "occupied_slot"
    assert classify_failure(poll_occupied.exit_code, poll_occupied.message, poll_occupied.provider_signal) == FailureClass.INFRA_TRANSIENT

    def capacity_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return True, "Precondition check failed.", None
        if name == "list_runtimes":
            return False, "{}", {"runtimes": []}
        if name == "execute_code":
            return True, "Precondition check failed.", None
        return False, "{}", {}

    capacity_provider = ColabProvider(transport=capacity_transport)
    with pytest.raises(ColabCapacityError) as cap_exc:
        capacity_provider.launch(spec)
    assert cap_exc.value.failure_class == FailureClass.CAPACITY
    assert classify_failure(None, str(cap_exc.value), cap_exc.value.provider_signal) == FailureClass.CAPACITY

    poll_cap = capacity_provider.poll(dummy_handle)
    assert poll_cap.state == AttemptState.FAILED
    assert poll_cap.extra["precondition_cause"] == "capacity_shortage"
    assert classify_failure(poll_cap.exit_code, poll_cap.message, poll_cap.provider_signal) == FailureClass.CAPACITY


def test_reap_orphans_deletes_stale_and_incompatible_but_preserves_active_lease() -> None:
    deleted: list[str] = []
    old_ts = (utc_now() - timedelta(hours=3)).isoformat()
    recent_ts = (utc_now() - timedelta(minutes=5)).isoformat()

    runtimes = [
        {
            "name": "rt-leased-a100",
            "state": "RUNNING",
            "createTime": old_ts,
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
        },
        {
            "name": "rt-forbidden-t4",
            "state": "RUNNING",
            "createTime": recent_ts,
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        },
        {
            "name": "rt-cpu-incompatible",
            "state": "RUNNING",
            "createTime": recent_ts,
            "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        },
        {
            "name": "rt-stale-l4",
            "state": "RUNNING",
            "createTime": old_ts,
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        },
        {
            "name": "rt-already-deleted",
            "state": "DELETED",
            "createTime": old_ts,
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        },
    ]

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "list_runtimes":
            return False, "{}", {"runtimes": runtimes}
        if name == "delete_runtime":
            deleted.append(str(args["name"]))
            return False, "{}", {}
        return False, "{}", {}

    active_lease = Lease(
        lease_id="lease-1",
        provider="colab",
        sku="colab-a100",
        env_hash="env-1",
        expires_at=utc_now() + timedelta(minutes=45),
        extra={"runtime_name": "rt-leased-a100"},
    )
    provider = ColabProvider(transport=fake_transport, active_leases=[active_lease], orphan_max_age_sec=3600)
    reaped = provider.reap_orphans()

    assert set(reaped) == {"rt-forbidden-t4", "rt-cpu-incompatible", "rt-stale-l4"}
    assert "rt-leased-a100" not in deleted
    assert "rt-already-deleted" not in deleted


@pytest.mark.parametrize(
    ("payload", "expected_remaining"),
    [
        ({"computeUnitsBalance": 412.5}, 412.5),
        ({"compute_units_balance": "305.25"}, 305.25),
        ({"subscription": {"remainingComputeUnits": 128}}, 128.0),
        ({"quota": {"cu_balance": "88.126"}}, 88.13),
        ({"userSubscription": {"balance": 50.0}}, 50.0),
    ],
)
def test_reconcile_usage_multi_field_cu_extraction(payload: dict[str, Any], expected_remaining: float) -> None:
    assert _extract_remaining_cu(payload) == expected_remaining

    provider = ColabProvider(
        transport=lambda name, args, timeout: (False, "{}", payload),
        granted_cu=500.0,
    )
    events = provider.reconcile_usage()
    assert len(events) == 1
    ev = events[0]
    assert ev.pool == "colab-cu"
    assert ev.provider == "colab"
    assert ev.unit == "cu"
    assert ev.source == "reconciled"
    assert ev.extra["remaining_cu"] == expected_remaining
    assert ev.units == pytest.approx(round(500.0 - expected_remaining, 2))


def test_reconcile_usage_auth_and_schema_errors() -> None:
    auth_provider = ColabProvider(
        transport=lambda name, args, timeout: (True, "Colab MCP HTTP 401: Unauthorized", None),
    )
    with pytest.raises(ColabAuthError) as auth_exc:
        auth_provider.reconcile_usage()
    assert auth_exc.value.failure_class == FailureClass.AUTH

    tier_only_provider = ColabProvider(
        transport=lambda name, args, timeout: (
            False,
            "{}",
            {"name": "subscription", "tier": "SUBSCRIPTION_TIER_PRO_PLUS"},
        ),
    )
    assert tier_only_provider.reconcile_usage() == []

    schema_provider = ColabProvider(
        transport=lambda name, args, timeout: (False, "{}", {}),
    )
    with pytest.raises(ColabTransientError) as schema_exc:
        schema_provider.reconcile_usage()
    assert schema_exc.value.failure_class == FailureClass.INFRA_TRANSIENT


def test_mcp_client_oauth_refresh_quota_header_and_sse_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GPUPIE_COLAB_TOKEN_CACHE", str(tmp_path / "token_cache.json"))
    adc_file = tmp_path / "adc.json"
    adc_file.write_text(
        json.dumps(
            {
                "client_id": "cid",
                "client_secret": "csec",
                "refresh_token": "rtok",
                "quota_project_id": "my-quota-proj",
            }
        ),
        encoding="utf-8",
    )

    seen_headers: list[dict[str, str]] = []
    token_calls = 0
    mcp_calls = 0

    def fake_urlopen(req: Any, timeout: int = 30) -> FakeHTTPResponse:
        nonlocal token_calls, mcp_calls
        url = req.full_url
        if "oauth2.googleapis.com/token" in url:
            token_calls += 1
            return FakeHTTPResponse(
                json.dumps({"access_token": f"tok-{token_calls}", "expires_in": 3600}).encode("utf-8")
            )
        mcp_calls += 1
        seen_headers.append(dict(req.header_items()))
        if mcp_calls == 1:
            raise urllib.error.HTTPError(
                url=url,
                code=401,
                msg="Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"expired"),
            )
        sse_body = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\\"computeUnitsBalance\\": 250.5}"}]}}\n\n'
        ).encode("utf-8")
        return FakeHTTPResponse(sse_body, content_type="text/event-stream")

    token_mgr = ColabTokenManager(adc_path=adc_file, urlopen=fake_urlopen)
    client = ColabMCPClient(token_manager=token_mgr, urlopen=fake_urlopen, sleep_fn=lambda _: None)
    sub = client.get_subscription()
    assert sub == {"computeUnitsBalance": 250.5}
    assert token_calls == 2
    assert mcp_calls == 2
    assert seen_headers[-1]["X-goog-user-project"] == "my-quota-proj"
    assert seen_headers[-1]["Authorization"] == "Bearer tok-2"


def test_colab_h100_and_cpu_highmem_quote_launch_and_router_match(tmp_path: Path) -> None:
    from gpupie.ledger import Ledger
    from gpupie.router import Router

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        calls.append((name, args))
        if name == "create_runtime":
            spec_obj = args["runtime"]["runtimeSpec"]
            return False, "{}", {"name": f"projects/p/locations/us/runtimes/rt-{spec_obj['accelerator'].lower()}"}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": "projects/p/locations/us/sessions/sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "12345\n"}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport)
    state = _colab_quota_state()

    h100_spec = JobSpec(
        job_id="job-h100",
        entry=["python3", "train.py"],
        resources=ResourceReq(gpu="h100", min_vram_gb=80, cpu=12, mem_gb=160),
        max_minutes=60,
    )
    h100_quote = provider.quote(h100_spec, state)
    assert isinstance(h100_quote, Quote)
    assert h100_quote.sku == "colab-h100"
    assert h100_quote.vram_gb == 80

    cpu_spec = JobSpec(
        job_id="job-cpu-highmem",
        entry=["python3", "prep.py"],
        resources=ResourceReq(gpu="none", gpus=1, min_vram_gb=0, cpu=8, mem_gb=48),
        max_minutes=60,
    )
    cpu_quote = provider.quote(cpu_spec, state)
    assert isinstance(cpu_quote, Quote)
    assert cpu_quote.sku == "colab-cpu-highmem"
    assert cpu_quote.vram_gb == 0

    ledger = Ledger(tmp_path / "ledger.sqlite")
    ledger.upsert_pool(state.pools["colab-cu"])
    router = Router(providers=[provider], ledger=ledger)
    plan = router.explain(cpu_spec)
    assert plan.selected is not None
    assert plan.selected.provider == "colab"
    assert plan.selected.sku == "colab-cpu-highmem"

    mem_spec = JobSpec(
        job_id="job-high-mem",
        entry=["python3", "train.py"],
        resources=ResourceReq(min_vram_gb=0, cpu=8, mem_gb=120),
        max_minutes=60,
    )
    mem_quote = provider.quote(mem_spec, state)
    assert isinstance(mem_quote, Quote)
    assert mem_quote.sku == "colab-h100"

    h100_handle = provider.launch(h100_spec)
    assert h100_handle.sku == "colab-h100"
    assert h100_handle.extra["variant"] == "VARIANT_GPU"
    assert h100_handle.extra["accelerator"] == "H100"
    assert h100_handle.extra["shape"] == "SHAPE_STANDARD"

    cpu_handle = provider.launch(cpu_spec)
    assert cpu_handle.sku == "colab-cpu-highmem"
    assert cpu_handle.extra["variant"] == "VARIANT_CPU"
    assert cpu_handle.extra["accelerator"] == "NONE"
    assert cpu_handle.extra["shape"] == "SHAPE_HIGHMEM"

    create_specs = [c[1]["runtime"]["runtimeSpec"] for c in calls if c[0] == "create_runtime"]
    assert create_specs == [
        {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"},
        {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_HIGHMEM"},
    ]


def test_colab_cpu_mem_rejections_and_lease_compatibility() -> None:
    provider = ColabProvider(transport=lambda name, args, timeout: (False, "{}", {}))
    state = _colab_quota_state()

    cpu_reject_all = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(min_vram_gb=16, cpu=16), max_minutes=60),
        state,
    )
    assert isinstance(cpu_reject_all, Reject)
    assert cpu_reject_all.reason == RejectReason.INSUFFICIENT_CPU

    cpu_reject_highmem = provider.quote(
        JobSpec(entry=["python3", "prep.py"], resources=ResourceReq(gpu="none", cpu=10), max_minutes=60),
        state,
    )
    assert isinstance(cpu_reject_highmem, Reject)
    assert cpu_reject_highmem.reason == RejectReason.INSUFFICIENT_CPU

    mem_reject_all = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(min_vram_gb=16, mem_gb=200), max_minutes=60),
        state,
    )
    assert isinstance(mem_reject_all, Reject)
    assert mem_reject_all.reason == RejectReason.INSUFFICIENT_MEM

    mem_reject_l4 = provider.quote(
        JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="l4", mem_gb=64), max_minutes=60),
        state,
    )
    assert isinstance(mem_reject_l4, Reject)
    assert mem_reject_l4.reason == RejectReason.INSUFFICIENT_MEM

    mem_reject_cpu = provider.quote(
        JobSpec(entry=["python3", "prep.py"], resources=ResourceReq(gpu="none", mem_gb=64), max_minutes=60),
        state,
    )
    assert isinstance(mem_reject_cpu, Reject)
    assert mem_reject_cpu.reason == RejectReason.INSUFFICIENT_MEM

    by_sku = {s.sku: s for s in provider.capabilities().skus}
    h100_sku = by_sku["colab-h100"]
    cpu_sku = by_sku["colab-cpu-highmem"]
    h100_job = JobSpec(entry=["python3", "train.py"], resources=ResourceReq(gpu="h100"))
    cpu_job = JobSpec(entry=["python3", "prep.py"], resources=ResourceReq(gpu="none"))

    matching_h100_lease = Lease(
        lease_id="lease-h100",
        provider="colab",
        sku="colab-h100",
        env_hash=h100_job.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "rt-h100",
            "variant": "VARIANT_GPU",
            "accelerator": "H100",
            "shape": "SHAPE_STANDARD",
        },
    )
    assert provider._is_lease_compatible(matching_h100_lease, h100_sku, h100_job) is True

    wrong_shape_lease = Lease(
        lease_id="lease-h100-bad-shape",
        provider="colab",
        sku="colab-h100",
        env_hash=h100_job.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "rt-h100",
            "variant": "VARIANT_GPU",
            "accelerator": "H100",
            "shape": "SHAPE_HIGHMEM",
        },
    )
    assert provider._is_lease_compatible(wrong_shape_lease, h100_sku, h100_job) is False

    wrong_variant_lease = Lease(
        lease_id="lease-cpu-bad-variant",
        provider="colab",
        sku="colab-cpu-highmem",
        env_hash=cpu_job.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "rt-cpu",
            "runtime_spec": {
                "variant": "VARIANT_GPU",
                "accelerator": "NONE",
                "shape": "SHAPE_HIGHMEM",
            },
        },
    )
    assert provider._is_lease_compatible(wrong_variant_lease, cpu_sku, cpu_job) is False

    wrong_accel_lease = Lease(
        lease_id="lease-h100-bad-accel",
        provider="colab",
        sku="colab-h100",
        env_hash=h100_job.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "rt-h100",
            "variant": "VARIANT_GPU",
            "accelerator": "A100",
            "shape": "SHAPE_STANDARD",
        },
    )
    assert provider._is_lease_compatible(wrong_accel_lease, h100_sku, h100_job) is False

    matching_cpu_lease = Lease(
        lease_id="lease-cpu",
        provider="colab",
        sku="colab-cpu-highmem",
        env_hash=cpu_job.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "rt-cpu-highmem",
            "variant": "VARIANT_CPU",
            "accelerator": "NONE",
            "shape": "SHAPE_HIGHMEM",
        },
    )
    assert provider._is_lease_compatible(matching_cpu_lease, cpu_sku, cpu_job) is True


def test_reap_orphans_preserves_recent_cpu_highmem_runtime() -> None:
    deleted: list[str] = []
    recent_ts = (utc_now() - timedelta(minutes=5)).isoformat()
    runtimes = [
        {
            "name": "rt-cpu-highmem-valid",
            "state": "RUNNING",
            "createTime": recent_ts,
            "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_HIGHMEM"},
        },
        {
            "name": "rt-cpu-standard-incompatible",
            "state": "RUNNING",
            "createTime": recent_ts,
            "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
        },
    ]

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "list_runtimes":
            return False, "{}", {"runtimes": runtimes}
        if name == "delete_runtime":
            deleted.append(str(args["name"]))
            return False, "{}", {}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport, orphan_max_age_sec=3600)
    reaped = provider.reap_orphans()
    assert reaped == ["rt-cpu-standard-incompatible"]
    assert deleted == ["rt-cpu-standard-incompatible"]


def test_reap_orphans_without_createtime_respects_connection_expire_time() -> None:
    deleted: list[str] = []
    future_exp = (utc_now() + timedelta(minutes=45)).isoformat()
    past_exp = (utc_now() - timedelta(minutes=5)).isoformat()
    runtimes = [
        {
            "name": "rt-active-no-createtime",
            "state": "RUNNING",
            "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_HIGHMEM"},
            "connectionInfo": {"expireTime": future_exp},
        },
        {
            "name": "rt-expired-no-createtime",
            "state": "RUNNING",
            "runtimeSpec": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_HIGHMEM"},
            "connectionInfo": {"expireTime": past_exp},
        },
    ]

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "list_runtimes":
            return False, "{}", {"runtimes": runtimes}
        if name == "delete_runtime":
            deleted.append(str(args["name"]))
            return False, "{}", {}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport, orphan_max_age_sec=3600)
    reaped = provider.reap_orphans()
    assert reaped == ["rt-expired-no-createtime"]
    assert deleted == ["rt-expired-no-createtime"]


def test_launch_mid_setup_failure_deletes_new_and_reused_runtime() -> None:
    deleted: list[tuple[str, bool]] = []
    fail_delete = False

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-fresh-1"}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": "projects/p/locations/us/sessions/sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return True, "kernel execution timed out", None
            return False, "{}", {"stdout": ""}
        if name == "delete_runtime":
            deleted.append((str(args["name"]), bool(args.get("allowMissing"))))
            if fail_delete:
                return True, "delete transient failure", None
            return False, "{}", {}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport)
    spec = JobSpec(job_id="job-launch-fail", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))

    with pytest.raises(ColabTransientError, match="kernel execution timed out"):
        provider.launch(spec)
    assert deleted == [("projects/p/locations/us/runtimes/rt-fresh-1", True)]
    assert "projects/p/locations/us/runtimes/rt-fresh-1" not in provider._active_runtimes

    deleted.clear()
    fail_delete = True
    with pytest.raises(ColabTransientError, match="kernel execution timed out"):
        provider.launch(spec)
    assert deleted == [("projects/p/locations/us/runtimes/rt-fresh-1", True)]
    assert "projects/p/locations/us/runtimes/rt-fresh-1" not in provider._active_runtimes

    deleted.clear()
    fail_delete = False
    reused_lease = Lease(
        lease_id="lease-l4-1",
        provider="colab",
        sku="colab-l4",
        env_hash=spec.env.env_hash,
        expires_at=utc_now() + timedelta(minutes=30),
        extra={
            "runtime_name": "projects/p/locations/us/runtimes/rt-leased-1",
            "session_name": "projects/p/locations/us/sessions/sess-leased",
        },
    )
    with pytest.raises(ColabTransientError, match="kernel execution timed out"):
        provider.launch(spec, lease=reused_lease)
    assert deleted == [("projects/p/locations/us/runtimes/rt-leased-1", True)]
    assert "projects/p/locations/us/runtimes/rt-leased-1" not in provider._active_runtimes
    assert "projects/p/locations/us/runtimes/rt-leased-1" not in provider._active_leases


def test_cancel_deletes_runtime_even_when_sigterm_fails_and_poll_discards_active_runtime() -> None:
    deleted: list[tuple[str, bool]] = []
    poll_mode = "exc"

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-cancel-1"}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": "projects/p/locations/us/sessions/sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "9999\n"}
            if "os.killpg" in code:
                return True, "runtime unreachable during sigterm", None
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                if poll_mode == "exc":
                    return True, "transient rpc timeout", None
                if poll_mode == "empty":
                    return False, "{}", {"stdout": ""}
                return False, "{}", {"stdout": "not-json"}
            return False, "{}", {"stdout": ""}
        if name == "delete_runtime":
            deleted.append((str(args["name"]), bool(args.get("allowMissing"))))
            return False, "{}", {}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport)
    spec = JobSpec(job_id="job-cancel-1", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))
    handle = provider.launch(spec)
    rt = handle.remote_id
    assert rt in provider._active_runtimes

    for mode in ("exc", "empty", "malformed"):
        poll_mode = mode
        provider._active_runtimes.add(rt)
        st = provider.poll(handle)
        assert st.state == AttemptState.FAILED
        assert rt not in provider._active_runtimes

    provider._active_runtimes.add(rt)
    provider.cancel(handle)
    assert rt not in provider._active_runtimes
    assert deleted == [(rt, True)]


def test_runner_cancels_failed_colab_attempt_before_retry_and_preserves_warm_lease_on_success(tmp_path: Path) -> None:
    from gpupie.ledger import Ledger
    from gpupie.router import Router
    from gpupie.runner import JobRunner

    active_runtimes: set[str] = set()
    created_seq = 0
    poll_attempt = 0
    deleted: list[str] = []

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        nonlocal created_seq, poll_attempt
        if name == "create_runtime":
            if active_runtimes:
                return True, "Precondition check failed.", None
            created_seq += 1
            rt_name = f"projects/p/locations/us/runtimes/rt-run-{created_seq}"
            active_runtimes.add(rt_name)
            return False, "{}", {"name": rt_name}
        if name == "list_runtimes":
            return (
                False,
                "{}",
                {
                    "runtimes": [
                        {
                            "name": rt,
                            "state": "RUNNING",
                            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
                        }
                        for rt in sorted(active_runtimes)
                    ]
                },
            )
        if name == "delete_runtime":
            rt_name = str(args["name"])
            active_runtimes.discard(rt_name)
            deleted.append(rt_name)
            return False, "{}", {}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": f"projects/p/locations/us/sessions/sess-{created_seq}", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "4242\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                poll_attempt += 1
                if poll_attempt == 1:
                    return True, "transient rpc timeout", None
                return False, "{}", {"stdout": json.dumps({"done": True, "rc": 0, "alive": False})}
            if "json.dumps({'log': text})" in code:
                return False, "{}", {"stdout": json.dumps({"log": "ok"})}
            if "os.walk(root)" in code:
                return False, "{}", {"stdout": "{}"}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    ledger = Ledger(tmp_path / "runner_colab.sqlite")
    ledger.upsert_pool(_colab_quota_state().pools["colab-cu"])
    provider = ColabProvider(transport=fake_transport)
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)

    spec = JobSpec(job_id="job-retry-clean", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))
    result = runner.run(spec)

    assert result.status == "ok"
    assert len(result.attempts) == 2
    assert result.attempts[0].failure == FailureClass.INFRA_TRANSIENT
    assert result.attempts[1].state == AttemptState.SUCCEEDED
    assert deleted == ["projects/p/locations/us/runtimes/rt-run-1"]
    assert active_runtimes == {"projects/p/locations/us/runtimes/rt-run-2"}
    warm = runner.warm_leases()
    assert len(warm) == 1
    assert warm[0].extra["runtime_name"] == "projects/p/locations/us/runtimes/rt-run-2"


def test_late_cancel_after_warm_lease_return_and_terminal_state_does_not_delete_runtime(tmp_path: Path) -> None:
    from gpupie.ledger import Ledger
    from gpupie.models import Handle, JobState
    from gpupie.router import Router
    from gpupie.runner import JobRunner

    deleted: list[str] = []
    cancel_calls: list[str] = []
    handle_present_during_return: list[bool] = []

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-shared-1"}
        if name == "delete_runtime":
            deleted.append(str(args["name"]))
            return False, "{}", {}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
                return False, "{}", {"session": "projects/p/locations/us/sessions/sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "7777\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                return False, "{}", {"stdout": json.dumps({"done": True, "rc": 0, "alive": False})}
            if "json.dumps({'log': text})" in code:
                return False, "{}", {"stdout": json.dumps({"log": "ok"})}
            if "os.walk(root)" in code:
                return False, "{}", {"stdout": "{}"}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    ledger = Ledger(tmp_path / "cancel_race.sqlite")
    ledger.upsert_pool(_colab_quota_state().pools["colab-cu"])
    provider = ColabProvider(transport=fake_transport)
    orig_cancel = provider.cancel
    orig_register_lease = provider.register_lease

    def spy_cancel(h: Handle) -> None:
        cancel_calls.append(h.remote_id)
        orig_cancel(h)

    provider.cancel = spy_cancel  # type: ignore[method-assign]
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)

    def register_and_race_cancel(lease: Lease) -> None:
        orig_register_lease(lease)
        with runner._lock:
            handle_present_during_return.append("job-a" in runner._active_handles)
        runner.cancel("job-a")

    provider.register_lease = register_and_race_cancel  # type: ignore[method-assign]

    spec_a = JobSpec(job_id="job-a", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))
    result_a = runner.run(spec_a)

    assert result_a.status == "ok"
    assert handle_present_during_return == [False]
    assert cancel_calls == []
    assert deleted == []

    stale_handle = Handle(
        provider="colab",
        sku="colab-l4",
        pool="colab-cu",
        job_id="job-a",
        attempt=1,
        remote_id="projects/p/locations/us/runtimes/rt-shared-1",
    )
    with runner._lock:
        runner._active_handles["job-a"] = ("colab", stale_handle)
    assert runner.cancel("job-a") is False
    assert cancel_calls == []
    assert deleted == []

    for term_job_id, term_state in [("job-failed", JobState.FAILED), ("job-canceled", JobState.CANCELLED)]:
        ledger.create_job(JobSpec(job_id=term_job_id, entry=["python3", "train.py"]), state=term_state)
        with runner._lock:
            runner._active_handles[term_job_id] = ("colab", stale_handle)
        assert runner.cancel(term_job_id) is False
    assert cancel_calls == []
    assert deleted == []
