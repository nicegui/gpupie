from __future__ import annotations

import io
import json
import shlex
import stat
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs
from urllib.request import Request

import pytest
import yaml

from gpupie import get_provider_type
from gpupie.accounts import SUPPORTED_PROVIDER_TYPES, init_google_account, parse_providers_yaml
from gpupie.cli import main
from gpupie.mcp_server import GpupieMCPTools
from gpupie.models import (
    AttemptState, AttemptStatus, EnvRef, FailureClass, Handle, JobSpec, Lease, Pool,
    ResourceReq, UsageEvent, utc_now,
)
from gpupie.providers import ColabProvider, GcpVmProvider, HFJobsProvider, KaggleProvider, LocalProvider, SshHostProvider
from gpupie.providers import colab as colab_mod
from gpupie.providers.colab import ColabAuthError, ColabCapacityError
from gpupie.providers.gcp_vm import GCP_VM_DEFAULT_PROJECT, CommandResult, fetch_gcp_billing_summary
from gpupie.providers.hf_jobs import HFJobsAuthError
from gpupie.providers.kaggle import KaggleAuthError
from gpupie.runtime import Runtime, build_runtime
from gpupie.smoke import run_provider_smoke
from gpupie.web import GpupieRequestHandler


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for key in (
        "GPUPIE_SSH_HOST", "GPUPIE_SSH_POOL", "GPUPIE_SSH_PORT", "GPUPIE_SSH_MAX_SLOTS",
        "GPUPIE_GCP_ROAMING", "GPUPIE_WEBHOOK_URL", "GPUPIE_GCP_BILLING_SERVICE",
        "GPUPIE_GCP_BILLING_USE_NET", "GPUPIE_GCP_PROVISIONING_MODEL", "GPUPIE_RCLONE_CONFIG", "RCLONE_CONFIG",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GPUPIE_POOLS", str(tmp_path / "missing.yaml"))
    monkeypatch.setattr("gpupie.providers.local.DEFAULT_RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr("gpupie.runner.DEFAULT_OUTPUTS_ROOT", tmp_path / "outputs")


def test_colab_credentials_cache_and_metering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache.json"
    fallback = tmp_path / "fallback.json"
    monkeypatch.setattr("gpupie.providers.colab.DEFAULT_ADC_PATH", fallback)
    assert ColabProvider(adc_path="").client.token_manager.adc_path == fallback
    calls: list[str] = []

    def refresh(req: Request, timeout: int) -> io.BytesIO:
        assert req.data is not None
        token = parse_qs(req.data.decode())["refresh_token"][0]
        calls.append(token)
        return io.BytesIO(json.dumps({"access_token": f"access-{token}", "expires_in": 3600}).encode())

    for index, name in enumerate(("colab", "colab-ultra2"), start=1):
        config = tmp_path / name
        config.mkdir()
        adc = config / "application_default_credentials.json" if index == 1 else tmp_path / "alternate.json"
        adc.write_text(json.dumps({"client_id": "shared", "client_secret": "test", "refresh_token": name}))
        provider = ColabProvider(
            name=name, pool_name=f"{name}-cu", granted_cu=500 * index, gcloud_config_dir=config,
            adc_path=adc if index == 2 else None, token_cache_path=cache, quota_project=f"project-{index}",
            transport=lambda *args: (False, "{}", {"computeUnitsBalance": 300}),
        )
        assert provider.name == name and get_provider_type(provider) == "colab"
        assert provider.capabilities().extra["provider_type"] == "colab"
        assert provider.capabilities().extra["gcloud_config_dir"] == str(config)
        manager = provider.client.token_manager
        assert manager.adc_path == adc
        monkeypatch.setattr(manager, "_urlopen", refresh)
        assert manager.get_credentials() == (f"access-{name}", f"project-{index}")
        event, = provider.reconcile_usage()
        assert (event.provider, event.pool, event.units) == (name, f"{name}-cu", 500 * index - 300)
    assert len(json.loads(cache.read_text())["tokens"]) == 2
    restored = ColabProvider(gcloud_config_dir=tmp_path / "colab", token_cache_path=cache)
    monkeypatch.setattr(restored.client.token_manager, "_urlopen", refresh)
    assert restored.client.token_manager.get_credentials()[0] == "access-colab"
    assert calls == ["colab", "colab-ultra2"]


def test_colab_isolated_quota_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(colab_mod, "DEFAULT_QUOTA_PROJECT", "account1-proj")
    adc = tmp_path / "application_default_credentials.json"
    adc.write_text(json.dumps({
        "client_id": "test", "client_secret": "test", "refresh_token": "test",
        "quota_project_id": "account2-proj",
    }))
    provider = ColabProvider(
        name="colab-ultra2", gcloud_config_dir=tmp_path, quota_project=None,
        token_cache_path=tmp_path / "cache.json",
    )
    manager = provider.client.token_manager
    monkeypatch.setattr(manager, "_urlopen", Mock(return_value=io.BytesIO(b'{"access_token":"test"}')))
    assert manager.get_credentials()[1] == "account2-proj"
    assert ColabProvider().quota_project == "account1-proj"


@pytest.mark.parametrize("factory", [ColabProvider, GcpVmProvider])
def test_blank_provider_name(factory: type[ColabProvider] | type[GcpVmProvider]) -> None:
    with pytest.raises(ValueError):
        factory(name="  ")


def test_gcp_isolated_project_and_billing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUPIE_GCP_PROJECT", "account1-proj")
    monkeypatch.setenv("GPUPIE_GCP_BILLING_BQ_TABLE", "account1-proj.billing.export")
    default = GcpVmProvider()
    assert default.project == "account1-proj"
    assert default.billing_bq_table == "account1-proj.billing.export"
    assert default.enable_billing_api is True

    for provider in (
        GcpVmProvider(name="gcp_vm-ultra2"),
        GcpVmProvider(gcloud_config_dir=tmp_path),
        GcpVmProvider(gcloud_config="work"),
        GcpVmProvider(account="second@example.org"),
    ):
        assert provider.project == GCP_VM_DEFAULT_PROJECT
        assert provider.billing_bq_table is None
        assert provider.enable_billing_api is False


def test_gcp_cloudsdk_and_billing_environment(tmp_path: Path) -> None:
    calls: list[tuple[str, Mapping[str, str] | None]] = []

    def run(cmd: Sequence[str], *, env: Mapping[str, str] | None, **kwargs: Any) -> CommandResult:
        calls.append((cmd[0], env))
        return CommandResult(0, '[{"gross_cost_usd": 8}]' if cmd[0] == "bq" else "RUNNING")

    default = GcpVmProvider(runner=run)
    default._run_cmd(["gcloud"])
    assert calls == [("gcloud", None)]
    expected = {
        "CLOUDSDK_CONFIG": str(tmp_path), "CLOUDSDK_ACTIVE_CONFIG_NAME": "work",
        "CLOUDSDK_CORE_ACCOUNT": "second@example.org",
    }
    second = GcpVmProvider(
        name="gcp_vm-ultra2", gcloud_config_dir=tmp_path, account=" second@example.org ",
        gcloud_config=" work ", pool_name="second-cash", billing_bq_table="project.billing.export",
        project="proj-2", runner=run, enable_roaming=False,
    )
    assert default.name != second.name and default.provider_type == second.provider_type == "gcp_vm"
    assert second.capabilities().extra["account"] == "second@example.org"
    assert second.capabilities().extra["provider_type"] == "gcp_vm"
    event, = second.reconcile_usage()
    assert (event.provider, event.pool, event.units) == ("gcp_vm-ultra2", "second-cash", 8)
    assert calls[1:] == [("gcloud", expected), ("bq", expected)]
    second._run_cmd(["gcloud"], env={"CLOUDSDK_CORE_ACCOUNT": "override"})
    assert calls[-1] == ("gcloud", {**expected, "CLOUDSDK_CORE_ACCOUNT": "override"})

    def legacy(cmd: Sequence[str], *, timeout_sec: float) -> CommandResult:
        return CommandResult(0, "[]")

    assert fetch_gcp_billing_summary("billing.export", runner=legacy, env={}) is not None
    runner = Mock(run=run)
    assert fetch_gcp_billing_summary("billing.export", runner=runner, env=expected) is not None
    assert calls[-1] == ("bq", expected)


@pytest.mark.parametrize("as_list", [True, False])
def test_declarative_instances(tmp_path: Path, as_list: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUPIE_SSH_HOST", "first-node")
    entries = {
        "modal": {"type": "modal", "enabled": False},
        "colab": {"type": "colab", "gcloud_config_dir": "~/first", "max_slots": 4},
        "colab-ultra2": {"type": "colab", "quota_project": "proj-2", "options": {"rpc_timeout_sec": 91}},
        "gcp_vm-ultra2": {"type": "gcp_vm", "project": "proj-2", "zone": "us-west1-a", "max_slots": 3},
        "node2": {"type": "ssh_host", "host": "second-node", "path_prefix": "/gpu/bin"},
        "cpu2": {"type": "local", "auto_detect": False, "max_slots": 2},
    }
    path = tmp_path / "pools.yaml"
    path.write_text(yaml.safe_dump({
        "providers": [dict(name=k, **v) for k, v in entries.items()] if as_list else entries,
        "pools": [
            {"name": "colab-cu", "provider": "colab", "unit": "cu", "granted": 600},
            {"name": "bonus", "provider": "colab-ultra2", "unit": "cu", "granted": 700},
        ],
        "slots": {"colab": 2},
    }, sort_keys=False))
    rt = build_runtime(db_path=tmp_path / "db", pools_yaml=path)
    assert [p.name for p in rt.providers] == [
        "local", "colab", "kaggle", "hf_jobs", "gcp_vm", "modelscope", "ssh_host",
        "colab-ultra2", "gcp_vm-ultra2", "node2", "cpu2",
    ]
    primary = rt.router.get_provider("colab")
    assert isinstance(primary, ColabProvider)
    assert primary.gcloud_config_dir == Path.home() / "first"
    assert (primary.granted_cu, primary.max_slots) == (600, 2)
    second = rt.router.get_provider("colab-ultra2")
    assert isinstance(second, ColabProvider)
    assert (second.pool_name, second.granted_cu, second.quota_project) == ("bonus", 700, "proj-2")
    assert second.client.rpc_timeout_sec == 91
    vm = rt.router.get_provider("gcp_vm-ultra2")
    assert isinstance(vm, GcpVmProvider)
    assert (vm.pool_name, vm.project, vm.zone) == ("gcp_vm-ultra2-cash", "proj-2", "us-west1-a")
    assert rt.ledger.slot_overrides[vm.name] == vm.max_slots == 3
    node = rt.router.get_provider("node2")
    assert isinstance(node, SshHostProvider)
    assert (node.host, node.remote_path_prefix) == ("second-node", "/gpu/bin")
    assert node.capabilities().extra["provider_type"] == "ssh_host"
    pool = rt.ledger.get_pool("node2-free")
    assert pool and pool.unit == "none" and pool.provider == "node2"
    assert rt.router.resolve_provider_names("ssh_host") == ["ssh_host", "node2"]
    cpu = rt.router.get_provider("cpu2")
    assert isinstance(cpu, LocalProvider) and cpu.capabilities().provider == "cpu2"
    spec = JobSpec(entry=["true"], allow=["cpu2"], env=EnvRef(packages=["example"]))
    quote = rt.router.plan(spec).selected
    assert quote and rt.runner._prepare_attempt_spec(spec, quote, None).entry == spec.entry


@pytest.mark.parametrize("raw", [
    "providers: {bad: {type: bogus}}",
    "providers: {colab: {type: gcp_vm}}",
    "providers: [{name: ' hf_jobs ', type: kaggle}]",
    "providers: {ssh_host: {type: local, enabled: false}}",
    "providers: [{name: '  ', type: local}]",
    "providers: [{name: same, type: local}, {name: same, type: colab}]",
    "providers: {same: {type: local}, same: {type: colab}}",
])
def test_invalid_providers(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "pools.yaml"
    path.write_text(raw)
    with pytest.raises(ValueError):
        parse_providers_yaml(path)


def test_configured_credentials_reach_launch_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "default")
    monkeypatch.setenv("KAGGLE_KEY", "default-key")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "default-token")
    monkeypatch.setenv("HF_TOKEN", "default-hf")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "legacy-hf")
    kaggle_file = tmp_path / "kaggle.json"
    kaggle_file.write_text(json.dumps({"username": "second", "key": "second-key"}))
    (tmp_path / "access_token").write_text("unrelated-token")
    hf_file = tmp_path / "hf-token"
    hf_file.write_text("second-hf")
    path = tmp_path / "pools.yaml"
    path.write_text(yaml.safe_dump({"providers": {
        "contest": {"type": "kaggle", "username": "second", "kaggle_json_path": str(kaggle_file),
                    "work_root": str(tmp_path / "kernels")},
        "training": {"type": "hf_jobs", "options": {"namespace": "team", "token_path": str(hf_file)}},
    }}))
    rt = build_runtime(db_path=tmp_path / "db", pools_yaml=path)
    kaggle = rt.router.get_provider("contest")
    hf = rt.router.get_provider("training")
    assert isinstance(kaggle, KaggleProvider) and isinstance(hf, HFJobsProvider)
    assert kaggle.username == "second" and kaggle.kaggle_json_path == kaggle_file
    assert hf.namespace == "team" and hf.token_path == hf_file
    runner = Mock()
    runner.run.return_value = CommandResult(0, '{"id": "job-2"}')
    kaggle.runner = hf.runner = runner
    spec = JobSpec(entry=["train"], extra={"skip_code_bundle": True})
    assert kaggle.launch(spec).remote_id.startswith("second/")
    env = runner.run.call_args.kwargs["env"]
    assert env["KAGGLE_USERNAME"] == "second" and env["KAGGLE_KEY"] == "second-key"
    assert "KAGGLE_API_TOKEN" not in env
    assert hf.launch(spec).remote_id == "job-2"
    command = runner.run.call_args.args[0]
    assert command[command.index("--namespace") + 1] == "team"
    assert runner.run.call_args.kwargs["env"] == {"HF_TOKEN": "second-hf"}
    kaggle_file.unlink()
    hf_file.unlink()
    with pytest.raises(KaggleAuthError):
        kaggle.launch(spec)
    with pytest.raises(HFJobsAuthError):
        hf.launch(spec)
    assert runner.run.call_count == 2


@pytest.mark.parametrize(("family", "canonical", "suffix", "unit"), [
    ("modal", "modal-free", "free", "usd"),
    ("kaggle", "kaggle-weekly", "weekly", "hour"),
    ("hf_jobs", "hf-cash", "cash", "usd"),
    ("modelscope", "modelscope-free", "free", "hour"),
])
@pytest.mark.parametrize("ambiguous", [False, True])
def test_named_pool_isolation(
    tmp_path: Path, family: str, canonical: str, suffix: str, unit: str, ambiguous: bool,
) -> None:
    name = f"{family}-team"
    isolated = f"{name}-{suffix}"
    pools = [{"name": canonical, "provider": family, "unit": unit, "granted": 100}]
    if ambiguous:
        pools.extend({"name": key, "provider": name, "unit": unit, "granted": 100} for key in ("a", "b"))
    path = tmp_path / "pools.yaml"
    path.write_text(yaml.safe_dump({"providers": {name: {"type": family}}, "pools": pools}))
    rt = build_runtime(db_path=tmp_path / "db", pools_yaml=path)
    primary = rt.router.get_provider(family)
    secondary = rt.router.get_provider(name)
    assert primary and secondary
    assert {s.pool for s in primary.capabilities().skus} == {canonical}
    assert {s.pool for s in secondary.capabilities().skus} == {isolated}
    job = JobSpec(entry=["train"], allow=[name], max_cash_usd=10, est_minutes=1,
                  resources=ResourceReq(min_vram_gb=1))
    assert rt.router.plan(job).selected is None
    rt.ledger.upsert_pool(Pool(name=isolated, provider=name, unit=unit, granted=100))
    selected = rt.router.plan(job).selected
    assert selected and selected.pool == isolated
    for provider, pool, units in [(family, canonical, 1), (name, isolated, 3)]:
        rt.ledger.record_usage(UsageEvent(provider=provider, pool=pool, sku=selected.sku, units=units, unit=unit))
    totals = GpupieMCPTools(rt).gpu_spend(provider=family)["providers"]
    assert totals[family]["metered_by_unit"] == {unit: 1}
    assert totals[name]["metered_by_unit"] == {unit: 3}


def test_example_and_default_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPUPIE_SSH_HOST", "example")
    default = build_runtime(db_path=tmp_path / "default.db")
    assert tuple(get_provider_type(p) for p in default.providers) == SUPPORTED_PROVIDER_TYPES
    assert get_provider_type(SimpleNamespace(name="custom")) == "custom"
    root = Path(__file__).resolve().parents[1]
    assert parse_providers_yaml(root / "pools.example.yaml") == []
    rt = build_runtime(db_path=tmp_path / "db", pools_yaml=root / "pools.multi-account.example.yaml")
    assert rt.router.resolve_provider_names("colab") == ["colab-ultra1", "colab-ultra2"]
    assert rt.router.resolve_provider_names("gcp_vm") == ["gcp_vm-ultra1", "gcp_vm-ultra2"]


class OfflineColab(ColabProvider):
    def __init__(self, name: str) -> None:
        super().__init__(name=name, pool_name=f"{name}-cu", transport=lambda *args: (False, "{}", {"balance": 400}))
        self.error: Exception | None = None

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        if self.error:
            raise self.error
        return Handle(provider=self.name, pool=self.pool_name, sku=spec.extra["_sku"], job_id=spec.job_id,
                      attempt=spec.extra["_attempt"], remote_id="simulated")

    def poll(self, h: Handle) -> AttemptStatus:
        return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0)

    def logs(self, h: Handle, tail: int = 200) -> str:
        return self.name

    def fetch_outputs(self, h: Handle, dest: str) -> list[str]:
        return []


@pytest.fixture
def pair(tmp_path: Path) -> Runtime:
    rt = build_runtime(db_path=tmp_path / "db", providers=[OfflineColab("colab"), OfflineColab("colab-ultra2")])
    for provider in rt.providers:
        rt.ledger.upsert_pool(Pool(name=f"{provider.name}-cu", provider=provider.name, unit="cu", granted=500,
                                   cash_equiv_rate=0.1, est_demand_per_day=5))
    return rt


def _l4_job() -> JobSpec:
    return JobSpec(entry=["train"], resources=ResourceReq(gpu="l4"), allow=["colab"], est_minutes=10)


@pytest.mark.parametrize(("allow", "deny", "expected"), [
    ("colab", [], ["colab", "colab-ultra2"]),
    ("colab-ultra2", [], ["colab-ultra2"]),
    ("colab", ["colab-ultra2"], ["colab"]),
    ("colab", ["colab"], []),
])
def test_router_filters(pair: Runtime, allow: str, deny: list[str], expected: list[str]) -> None:
    plan = pair.router.plan(_l4_job().model_copy(update={"allow": [allow], "deny": deny}))
    assert [quote.provider for quote in plan.quotes] == expected
    if not expected:
        assert not any(s["kind"] == "allow" for s in plan.extra["recommended_action"]["suggestions"])
    assert pair.router.resolve_provider_names("  ") is None
    assert pair.router.resolve_provider_names("missing") == ["missing"]


def test_shadow_price_and_slot_overflow(pair: Runtime) -> None:
    spec = _l4_job()
    pair.ledger.record_usage(UsageEvent(provider="colab", pool="colab-cu", sku="colab-l4", units=200, unit="cu"))
    first, second = pair.router.plan(spec).quotes
    assert first.provider == "colab-ultra2" and first.shadow_cost_usd < second.shadow_cost_usd
    pair.ledger.record_usage(UsageEvent(provider="colab-ultra2", pool="colab-ultra2-cu", sku="colab-l4", units=350, unit="cu"))
    first, second = pair.router.plan(spec).quotes
    assert first.provider == "colab" and first.shadow_cost_usd < second.shadow_cost_usd
    assert pair.ledger.acquire_slot("colab", "busy", 1, "existing", 1)
    assert [q.provider for q in pair.router.plan(spec).quotes] == ["colab-ultra2"]


@pytest.mark.parametrize(("error", "failure"), [
    (ColabAuthError("unauthorized"), FailureClass.AUTH),
    (ColabCapacityError("unavailable"), FailureClass.CAPACITY),
])
def test_instance_failover(pair: Runtime, error: Exception, failure: FailureClass) -> None:
    primary = pair.providers[0]
    assert isinstance(primary, OfflineColab)
    primary.error = error
    result = pair.runner.run(_l4_job())
    assert result.status == "ok"
    assert [(a.provider, a.failure) for a in result.attempts] == [("colab", failure), ("colab-ultra2", None)]
    state = pair.ledger.get_quota_state()
    if failure == FailureClass.AUTH:
        assert state.circuit_broken == {"colab"}
    else:
        assert set(state.cooldowns) == {("colab", "colab-l4")}
    assert set(result.metered) == {"colab-ultra2-cu"}


def test_lease_isolation(pair: Runtime) -> None:
    now = utc_now()
    lease = Lease(provider="colab", sku="colab-l4", env_hash="env", lease_id="rt", expires_at=now + timedelta(hours=1))
    leases = pair.runner.lease_pool
    leases.return_lease(pair.providers[0], lease, now)
    assert leases.borrow("colab-ultra2", lease.sku, lease.env_hash, now) is None
    assert leases.borrow("colab", lease.sku, lease.env_hash, now) == lease


def test_smoke_expansion_and_pinning(pair: Runtime) -> None:
    results = run_provider_smoke(pair, ["colab"])
    assert [r.provider for r in results if r.ok] == ["colab", "colab-ultra2"]
    assert [r.provider for r in run_provider_smoke(pair, ["colab-ultra2"])] == ["colab-ultra2"]
    results = run_provider_smoke(pair, ["colab", "colab-ultra2", "absent"])
    assert len(results) == 3 and results[-1].detail == "provider not registered: absent"
    pair.ledger.record_usage(UsageEvent(provider="colab", pool="colab-cu", sku="colab-l4", units=300, unit="cu"))
    live = run_provider_smoke(pair, ["colab"], live=True)
    assert [(r.provider, r.detail) for r in live if r.ok] == [("colab", "colab"), ("colab-ultra2", "colab-ultra2")]
    assert pair.ledger.acquire_slot("colab", "busy", 1, "existing", 1)
    primary, secondary = run_provider_smoke(pair, ["colab"], live=True)
    assert not primary.ok and secondary.ok


def test_spend_filters(pair: Runtime, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pair.ledger.upsert_pool(Pool(name="other", provider="other", unit="cu", granted=500))
    for name, pool, amount in [("colab", "colab-cu", 2), ("colab-ultra2", "colab-ultra2-cu", 3), ("other", "other", 90)]:
        pair.ledger.record_usage(UsageEvent(provider=name, pool=pool, sku="l4", units=amount, unit="cu"))
    monkeypatch.setattr("gpupie.cli.build_runtime", lambda **kwargs: pair)
    tools = GpupieMCPTools(pair)
    for token, names, total in [("colab", ["colab", "colab-ultra2"], 5), ("colab-ultra2", ["colab-ultra2"], 3)]:
        summary = pair.ledger.summarize_spend(provider=token, providers=names)
        assert summary.metered_by_unit == {"cu": total}
        assert list(summary.providers) == names
        assert main(["spend", "--provider", token]) == 0
        cli = json.loads(capsys.readouterr().out)
        handler = Mock(path=f"/api/spend?provider={token}", server=SimpleNamespace(runtime=pair))
        GpupieRequestHandler.do_GET(handler)
        status, web = handler._send_json.call_args.args
        assert status == 200
        for payload in (cli, web, tools.gpu_spend(provider=token)):
            assert payload["provider_filter"] == token
            assert list(payload["providers"]) == names
            assert payload["metered_by_unit"] == {"cu": total}
    assert tools.gpu_spend(provider="absent")["providers"] == {}
    assert tools.gpu_spend(provider="colab", pool="colab-ultra2-cu")["metered_by_unit"] == {"cu": 3}


def test_account_commands_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "two accounts"
    args = ["account", "init", "ultra2", "--base-dir", str(root), "--project", "proj-2"]
    assert main(args) == 0
    data = json.loads(capsys.readouterr().out)
    config = root / "ultra2" / "gcloud"
    assert stat.S_IMODE(config.stat().st_mode) == 0o700
    assert not data["adc_exists"] and data["gcloud_config_dir"] == str(config)
    prefix = f"CLOUDSDK_CONFIG={shlex.quote(str(config))} gcloud"
    assert data["login_commands"] == [
        f"{prefix} auth login",
        f"{prefix} auth application-default login --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform",
        f"{prefix} config set project proj-2", f"{prefix} auth application-default set-quota-project proj-2",
        f"{prefix} services enable colaboratory.googleapis.com --project proj-2",
    ]
    config.chmod(0o755)
    Path(data["adc_path"]).write_text("{}")
    assert main([*args, "--yaml"]) == 0
    snippet = capsys.readouterr().out
    assert stat.S_IMODE(config.stat().st_mode) == 0o700
    assert yaml.safe_load(snippet) == data["pools_yaml_dict"] == yaml.safe_load(data["pools_yaml_snippet"])
    path = tmp_path / "pools.yaml"
    path.write_text(snippet)
    db = tmp_path / "db"
    rt = build_runtime(db_path=db, pools_yaml=path)
    assert rt.router.resolve_provider_names("colab") == ["colab", "colab-ultra2"]
    assert rt.router.resolve_provider_names("gcp_vm") == ["gcp_vm", "gcp_vm-ultra2"]
    assert main(["--db", str(db), "--pools", str(path), "explain", "--entry", "train", "--gpu", "l4", "--allow", "colab"]) == 0
    assert json.loads(capsys.readouterr().out)["selected"]["provider"] == "colab-ultra2"
    command = ["--db", str(db), "--pools", str(path), "account", "list"]
    assert main(command) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    colab = rows["colab-ultra2"]
    assert colab["pools"] == ["colab-ultra2-cu"] and colab["adc_exists"]
    assert colab["quota_project"] == "proj-2" and colab["adc_path"] == data["adc_path"]
    vm = rows["gcp_vm-ultra2"]
    assert vm["project"] == "proj-2" and vm["gcloud_config_dir"] == str(config)
    assert vm["provisioning_model"] == "SPOT" and vm["instance"] == "gpupie-l4"
    assert main([*command, "--table"]) == 0
    table = capsys.readouterr().out
    assert "colab-ultra2" in table and "gcp_vm-ultra2" in table and "proj-2" in table
    assert main([*args, "--no-gcp", "--yaml"]) == 0
    assert list(yaml.safe_load(capsys.readouterr().out)["providers"]) == ["colab-ultra2"]
    with pytest.raises(ValueError):
        init_google_account("../invalid", base_dir=root)
