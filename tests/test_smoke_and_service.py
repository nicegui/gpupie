from __future__ import annotations

import plistlib
import subprocess
from pathlib import Path

from gpupie.models import (
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    Lease,
    Pool,
    ProviderCaps,
    QuotaState,
    Quote,
    Reject,
    SkuSpec,
    StoreURI,
    UsageEvent,
)
from gpupie.providers.local import LocalProvider
from gpupie.runtime import build_runtime
from gpupie.service import (
    SERVICE_LABEL,
    install_service,
    render_launchd_plist,
    service_status,
    uninstall_service,
)
from gpupie.smoke import SmokeResult, run_provider_smoke


class _ProviderError(RuntimeError):
    def __init__(self, message: str, provider_signal: str) -> None:
        super().__init__(message)
        self.provider_signal = provider_signal


class _StubProvider:
    def __init__(
        self,
        name: str,
        *,
        sku: str = "t4-stub",
        pool: str = "stub-pool",
        probe_exc: Exception | None = None,
    ) -> None:
        self.name = name
        self._sku = sku
        self._pool = pool
        self._probe_exc = probe_exc

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=1,
            skus=[SkuSpec(sku=self._sku, pool=self._pool, gpu="t4", vram_gb=16)],
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Quote(
            provider=self.name,
            sku=self._sku,
            pool=self._pool,
            est_cost_units=0.0,
            shadow_cost_usd=0.0,
            est_start_sec=0,
            est_run_sec=60,
            vram_gb=16,
        )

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
        if self._probe_exc is not None:
            raise self._probe_exc
        return []


def test_smoke_probe_healthy_local(tmp_path: Path) -> None:
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[LocalProvider(runs_root=tmp_path / "runs")],
    )
    results = run_provider_smoke(runtime)
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, SmokeResult)
    assert result.provider == "local"
    assert result.ok is True
    assert result.mode == "probe"
    assert result.failure is None
    assert result.latency_ms >= 0.0
    assert runtime.ledger.get_quota_state().circuit_broken == set()


def test_smoke_live_healthy_local(tmp_path: Path) -> None:
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[LocalProvider(runs_root=tmp_path / "runs")],
    )
    results = run_provider_smoke(runtime, ["local"], live=True)
    assert len(results) == 1
    result = results[0]
    assert result.provider == "local"
    assert result.ok is True
    assert result.mode == "live"
    assert result.failure is None
    assert "gpupie-smoke-ok" in result.detail


def test_smoke_probe_auth_failure_trips_circuit_breaker(tmp_path: Path) -> None:
    auth_provider = _StubProvider(
        "modal",
        sku="modal-t4",
        pool="modal-free",
        probe_exc=_ProviderError("401 unauthorized token", provider_signal="auth_missing_credentials"),
    )
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[auth_provider],
    )
    runtime.ledger.upsert_pool(Pool(name="modal-free", provider="modal", unit="usd", granted=30.0))

    results = run_provider_smoke(runtime, ["modal"])
    assert len(results) == 1
    result = results[0]
    assert result.provider == "modal"
    assert result.ok is False
    assert result.mode == "probe"
    assert result.failure == FailureClass.AUTH
    assert "401" in result.detail
    assert "modal" in runtime.ledger.get_quota_state().circuit_broken


def test_smoke_probe_infra_transient_records_cooldown(tmp_path: Path) -> None:
    flaky_provider = _StubProvider(
        "colab",
        sku="colab-t4",
        pool="colab-pro",
        probe_exc=_ProviderError("503 upstream unavailable", provider_signal="transient_503"),
    )
    runtime = build_runtime(
        db_path=tmp_path / "ledger.db",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        providers=[flaky_provider],
    )
    runtime.ledger.upsert_pool(Pool(name="colab-pro", provider="colab", unit="cu", granted=100.0))

    results = run_provider_smoke(runtime, ["colab"])
    assert len(results) == 1
    result = results[0]
    assert result.provider == "colab"
    assert result.ok is False
    assert result.failure == FailureClass.INFRA_TRANSIENT
    state = runtime.ledger.get_quota_state()
    assert "colab" not in state.circuit_broken
    assert ("colab", "colab-t4") in state.cooldowns


def test_render_launchd_plist_valid_xml(tmp_path: Path) -> None:
    log_path = tmp_path / "ui.log"
    xml_text = render_launchd_plist(
        bin_path="/opt/gpupie/bin/gpm",
        host="127.0.0.1",
        port=7865,
        log_path=log_path,
    )
    parsed = plistlib.loads(xml_text.encode("utf-8"))
    assert parsed["Label"] == SERVICE_LABEL
    assert parsed["ProgramArguments"] == ["/opt/gpupie/bin/gpm", "ui", "--host", "127.0.0.1", "--port", "7865"]
    assert parsed["KeepAlive"] is True
    assert parsed["RunAtLoad"] is True
    assert parsed["StandardOutPath"] == str(log_path)
    assert parsed["StandardErrorPath"] == str(log_path)


def test_service_install_status_uninstall_round_trip(tmp_path: Path) -> None:
    plist_path = tmp_path / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
    log_path = tmp_path / "logs" / "ui.log"
    calls: list[list[str]] = []
    state = {"loaded": False}

    def fake_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(list(argv))
        if argv[:2] == ["launchctl", "bootout"]:
            was_loaded = state["loaded"]
            state["loaded"] = False
            return subprocess.CompletedProcess(argv, 0 if was_loaded else 3, "", "")
        if argv[:2] == ["launchctl", "bootstrap"]:
            state["loaded"] = True
            return subprocess.CompletedProcess(argv, 0, "", "")
        if argv[:2] == ["launchctl", "list"]:
            if state["loaded"]:
                return subprocess.CompletedProcess(argv, 0, '{\n\t"PID" = 4242;\n};\n', "")
            return subprocess.CompletedProcess(argv, 113, "", "Could not find service")
        return subprocess.CompletedProcess(argv, 0, "", "")

    installed = install_service(
        host="127.0.0.1",
        port=7865,
        plist_path=plist_path,
        bin_path="/opt/gpupie/bin/gpm",
        log_path=log_path,
        cmd_runner=fake_runner,
        uid=501,
    )
    assert installed["installed"] is True
    assert installed["label"] == SERVICE_LABEL
    assert installed["plist_path"] == str(plist_path)
    assert installed["url"] == "http://127.0.0.1:7865"
    assert installed["log_path"] == str(log_path)
    assert plist_path.exists()
    parsed = plistlib.loads(plist_path.read_bytes())
    assert parsed["ProgramArguments"] == ["/opt/gpupie/bin/gpm", "ui", "--host", "127.0.0.1", "--port", "7865"]
    assert ["launchctl", "bootstrap", "gui/501", str(plist_path)] in calls

    status_up = service_status(
        plist_path=plist_path,
        log_path=log_path,
        cmd_runner=fake_runner,
        check_port=False,
    )
    assert status_up["plist_exists"] is True
    assert status_up["loaded"] is True
    assert status_up["pid"] == 4242
    assert status_up["running"] is True

    removed = uninstall_service(
        plist_path=plist_path,
        cmd_runner=fake_runner,
        uid=501,
    )
    assert removed["uninstalled"] is True
    assert removed["removed_plist"] is True
    assert not plist_path.exists()

    status_down = service_status(
        plist_path=plist_path,
        log_path=log_path,
        cmd_runner=fake_runner,
        check_port=False,
    )
    assert status_down["plist_exists"] is False
    assert status_down["loaded"] is False
    assert status_down["pid"] is None
    assert status_down["running"] is False
