from __future__ import annotations

import base64
import io
import sys
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from gpupie.bundle import WorkspaceBundleError
from gpupie.ledger import Ledger, PROVIDER_COOLDOWN_SKU
from gpupie.models import CodeRef, Cooldown, JobSpec, Pool, ProviderCaps, QuotaState, Quote, RejectReason, ResourceReq, SkuSpec, SlotState
from gpupie.providers._shared import (
    CommandResult, StagingSpec, SubprocessCommandRunner, build_magpie_env,
    evaluate_provider_quote, evaluate_sku, read_rclone_conf, resolve_rclone_conf_bytes,
    safe_extract_tar_gz, safe_rel_output_path,
)
from gpupie.providers.colab import ColabProvider
from gpupie.providers.gcp_vm import CommandResult as GcpCommandResult, CommandRunner as GcpCommandRunner, SubprocessCommandRunner as GcpSubprocessCommandRunner, GcpVmProvider
from gpupie.providers.hf_jobs import CommandResult as HfCommandResult, CommandRunner as HfCommandRunner, SubprocessCommandRunner as HfSubprocessCommandRunner, HFJobsProvider
from gpupie.providers.kaggle import CommandResult as KaggleCommandResult, CommandRunner as KaggleCommandRunner, SubprocessCommandRunner as KaggleSubprocessCommandRunner, KaggleProvider, KaggleProviderError
from gpupie.providers.local import LocalProvider
from gpupie.providers.modal import ModalProvider
from gpupie.providers.modelscope import ModelScopeProvider
from gpupie.providers.ssh_host import SshHostProvider
from gpupie.router import Router, compute_shadow_rate, gpu_matches

NOW = datetime.now(timezone.utc)


def job(**overrides: object) -> JobSpec:
    return JobSpec(entry=["python", "train.py"], **overrides)


def test_command_reexports_and_kaggle_errors(tmp_path: Path) -> None:
    assert GcpCommandResult is HfCommandResult is KaggleCommandResult is CommandResult
    assert GcpCommandRunner is HfCommandRunner is KaggleCommandRunner
    assert GcpSubprocessCommandRunner is HfSubprocessCommandRunner is SubprocessCommandRunner
    with pytest.raises(KaggleProviderError, match="binary not found"):
        KaggleSubprocessCommandRunner().run([str(tmp_path / "missing")])


def test_command_runner_input_cwd_env_and_error_hooks(tmp_path: Path) -> None:
    script = "import os,sys; print(os.getcwd()); print(os.environ['CUSTOM']); print(sys.stdin.read())"
    result = SubprocessCommandRunner(merge_os_env=False).run(
        [sys.executable, "-c", script], cwd=tmp_path,
        env={"CUSTOM": "set"}, input_text="payload",
    )
    assert result == CommandResult(0, f"{tmp_path}\nset\npayload\n")
    missing = SubprocessCommandRunner().run([str(tmp_path / "absent")])
    assert missing.returncode == 127
    timed = SubprocessCommandRunner(timeout_label="sample").run(
        [sys.executable, "-c", "import time; time.sleep(2)"], timeout_sec=0.01,
    )
    assert timed.returncode == 124
    assert "sample" in timed.stderr
    assert SubprocessCommandRunner(on_not_found=lambda exc: CommandResult(11)).run([str(tmp_path / "absent")]).returncode == 11
    assert SubprocessCommandRunner(on_timeout=lambda exc: CommandResult(12)).run(
        [sys.executable, "-c", "import time; time.sleep(2)"], timeout_sec=0.01,
    ).returncode == 12


def test_rclone_config_precedence_and_env_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = tmp_path / "provider.conf"
    override = tmp_path / "override.conf"
    provider.write_bytes(b"provider")
    override.write_bytes(b"override")
    monkeypatch.setenv("RCLONE_CONFIG", str(provider))
    assert read_rclone_conf(None) is None
    assert read_rclone_conf(None, allow_env_default=True) == b"provider"
    assert read_rclone_conf(tmp_path / "missing") is None
    assert resolve_rclone_conf_bytes(job(extra={"rclone_conf": "direct"}), provider) == b"direct"
    assert resolve_rclone_conf_bytes(job(extra={"rclone_conf": b"binary"}), provider) == b"binary"
    for key in ("rclone_config_path", "rclone_config", "rclone_conf_path"):
        assert resolve_rclone_conf_bytes(job(extra={key: str(override)}), provider) == b"override"
    assert resolve_rclone_conf_bytes(job(), provider) == b"provider"


def test_staging_bundle_env_and_skip(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "train.py").write_text("print('hi')\n")
    (workspace / "ignored.tmp").write_text("ignore")
    spec = job(
        job_id="stage-1", code=CodeRef(uri=str(workspace), extra={"exclude_globs": ["*.tmp"]}),
        extra={"rclone_conf": "[remote]", "env": {"CUSTOM": 7, "MAGPIE_OUT": "spoof"}, "magpie_out": "/custom/out"},
    )
    staged = StagingSpec.from_job_spec(
        spec, in_dir="/in", out_dir="/out", ckpt_dir="/ckpt", code_dir="/code",
        attempt=3, deadline=100, rclone_remote_path="/config", strip_magpie=True,
    )
    assert staged.code_bundle == base64.b64decode(staged.code_bundle_b64)
    with tarfile.open(fileobj=io.BytesIO(staged.code_bundle), mode="r:gz") as archive:
        names = archive.getnames()
        assert any(name.endswith("train.py") for name in names)
        assert not any(name.endswith("ignored.tmp") for name in names)
    assert staged.rclone_bytes == b"[remote]"
    assert staged.rclone_conf_b64 == base64.b64encode(b"[remote]").decode()
    assert staged.env_vars["RCLONE_CONFIG"] == "/config"
    assert staged.env_vars["MAGPIE_OUT"] == staged.out_dir == "/custom/out"
    assert staged.env_vars["MAGPIE_ATTEMPT"] == "3"
    assert staged.env_vars["MAGPIE_DEADLINE"] == "100"
    assert staged.env_vars["CUSTOM"] == "7"
    skipped = StagingSpec.from_job_spec(
        spec.model_copy(update={"extra": {"skip_code_bundle": True}}),
        in_dir="/in", out_dir="/out", ckpt_dir="/ckpt", code_dir="/code",
    )
    assert skipped.code_bundle is None and skipped.code_bundle_b64 == ""
    assert skipped.rclone_bytes is None
    with pytest.raises(WorkspaceBundleError, match="exceeds max"):
        StagingSpec.from_job_spec(
            spec, in_dir="/in", out_dir="/out", ckpt_dir="/ckpt", code_dir="/code",
            max_file_bytes=3, strict_max_size=True,
        )


def test_build_magpie_env_validation() -> None:
    spec = job(extra={"env": {"BAD-NAME": "x", "MAGPIE_IN": "fake", "NORMAL": "yes"}})
    with pytest.raises(ValueError, match="Invalid environment variable"):
        build_magpie_env(spec, in_dir="/i", out_dir="/o", ckpt_dir="/c", validate_names=True)
    env = build_magpie_env(spec, in_dir="/i", out_dir="/o", ckpt_dir="/c", strip_magpie=True, attempt=4, deadline=42)
    assert env["MAGPIE_IN"] == "/i" and env["MAGPIE_CKPT"] == "/c"
    assert env["MAGPIE_ATTEMPT"] == "4" and env["MAGPIE_DEADLINE"] == "42"
    assert env["NORMAL"] == "yes"


@pytest.mark.parametrize("raw", ["", "/absolute", "./a", "a/../b", "a//b", "a/./b", "..\\escape"])
def test_invalid_output_paths(raw: str) -> None:
    assert safe_rel_output_path(raw) is None


def test_safe_paths_and_archive_members(tmp_path: Path) -> None:
    assert safe_rel_output_path("sub\\file.txt") == "sub/file.txt"
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, content in (("./sub/keep.txt", b"keep"), ("sub/skip.bin", b"skip"), ("../escape.txt", b"bad"), ("/absolute.txt", b"bad"), ("sub\\..\\escape.txt", b"bad")):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
        for kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
            info = tarfile.TarInfo("link.txt")
            info.type = kind
            info.linkname = "../escape.txt"
            archive.addfile(info)
    dest = tmp_path / "out"
    assert safe_extract_tar_gz(stream.getvalue(), dest, pull_globs=["*.txt"]) == ["sub/keep.txt"]
    assert (dest / "sub/keep.txt").read_bytes() == b"keep"
    assert not (tmp_path / "escape.txt").exists()
    assert not (dest / "link.txt").exists()


def test_evaluate_sku_cooldowns_runtime_cash_and_missing_pool() -> None:
    sku = SkuSpec(sku="gpu", pool="cash", gpu="l4", vram_gb=24, units_per_hour=2, max_runtime_minutes=100)
    spec = job(resources=ResourceReq(gpu="l4"), max_minutes=50, max_cash_usd=10)
    state = QuotaState(pools={"cash": Pool(name="cash", provider="p", unit="usd", granted=100, is_cash=True)})
    for key in (PROVIDER_COOLDOWN_SKU, sku.sku):
        state.cooldowns[("p", key)] = Cooldown(provider="p", sku=key, until=NOW + timedelta(minutes=1))
        assert evaluate_sku("p", sku, spec, state, NOW).reason == RejectReason.COOLDOWN
        state.cooldowns.clear()
    assert evaluate_sku("p", sku, spec.model_copy(update={"max_minutes": 101, "checkpointable": True}), state, NOW).reason == RejectReason.RUNTIME_LIMIT
    assert evaluate_sku("p", sku, spec.model_copy(update={"max_minutes": 81}), state, NOW).reason == RejectReason.RUNTIME_LIMIT
    quote = evaluate_sku("p", sku, spec, state, NOW)
    assert isinstance(quote, Quote)
    assert quote.est_cash_usd == quote.shadow_cost_usd == quote.est_cost_units
    assert evaluate_sku("p", sku, spec, QuotaState(), NOW).reason == RejectReason.POOL_EMPTY
    free = sku.model_copy(update={"units_per_hour": 0})
    untracked = evaluate_sku("p", free, spec, QuotaState(), NOW)
    assert isinstance(untracked, Quote) and untracked.est_cash_usd == untracked.shadow_cost_usd == 0
    assert evaluate_sku("p", free, spec, QuotaState(), NOW, sku_hourly_rate=lambda sku, spec: 1).reason == RejectReason.POOL_EMPTY


def test_router_provider_parity_for_drifts(tmp_path: Path) -> None:
    providers = [
        GcpVmProvider(), HFJobsProvider(), KaggleProvider(), LocalProvider(runs_root=tmp_path / "local"),
        ModalProvider(), ModelScopeProvider(), ColabProvider(), SshHostProvider(),
    ]
    ledger = Ledger(tmp_path / "router.db")
    router = Router(providers, ledger)
    for provider in providers:
        caps = provider.capabilities()
        sku = caps.skus[0]
        pool = Pool(name=sku.pool, provider=provider.name, unit="usd", granted=10000, is_cash=True)
        state = QuotaState(pools={sku.pool: pool})
        resources = ResourceReq(gpu=sku.gpu if sku.gpu != "rtx3060" else None, min_vram_gb=0)
        spec = job(resources=resources, max_cash_usd=1000, max_minutes=60, allow=[provider.name])
        for scenario in ("normal", "cooldown", "hard_cap", "cash_fallback", "missing_pool"):
            current = spec
            current_state = state.model_copy(deep=True)
            if scenario == "cooldown":
                current_state.cooldowns[(provider.name, PROVIDER_COOLDOWN_SKU)] = Cooldown(provider=provider.name, sku=PROVIDER_COOLDOWN_SKU, until=NOW + timedelta(hours=1))
            elif scenario == "hard_cap":
                current = current.model_copy(update={"max_minutes": sku.max_runtime_minutes + 1, "checkpointable": True})
            elif scenario == "cash_fallback":
                current = current.model_copy(update={"max_cash_usd": 0.001})
            elif scenario == "missing_pool":
                current_state.pools.clear()
            direct = provider.quote(current, current_state, now=NOW) if provider.name in ("gcp_vm", "hf_jobs", "kaggle", "modal", "ssh_host") else provider.quote(current, current_state)
            plan = router.explain_with_state(current, current_state, now=NOW)
            routed = next((q for q in plan.quotes if q.provider == provider.name and q.sku == getattr(direct, "sku", None)), None)
            if isinstance(direct, Quote):
                assert routed is not None, (provider.name, scenario, plan.rejects)
                assert (direct.est_cost_units, direct.est_cash_usd, direct.shadow_cost_usd, direct.extra) == (
                    routed.est_cost_units, routed.est_cash_usd, routed.shadow_cost_usd, routed.extra,
                )
            else:
                assert any(rej.provider == provider.name and rej.reason == direct.reason for rej in plan.rejects), (provider.name, scenario)
    colab = ColabProvider()
    forbidden = job(resources=ResourceReq(gpu="t4"), allow=["colab"])
    state = QuotaState()
    assert colab.validate_spec(forbidden).reason == RejectReason.DISALLOWED
    assert colab.quote(forbidden, state).reason == RejectReason.DISALLOWED
    assert any(r.reason == RejectReason.DISALLOWED for r in Router([colab], ledger).explain_with_state(forbidden, state, NOW).rejects)


@pytest.mark.parametrize("factory", [
    GcpVmProvider, HFJobsProvider, KaggleProvider, LocalProvider,
    ModalProvider, ModelScopeProvider, ColabProvider, SshHostProvider,
])
def test_all_providers_share_quote_path(factory: type, tmp_path: Path) -> None:
    provider = LocalProvider(runs_root=tmp_path / "local") if factory is LocalProvider else factory()
    caps = provider.capabilities()
    state = QuotaState(pools={
        sku.pool: Pool(name=sku.pool, provider=provider.name, unit="usd", granted=10000, is_cash=True)
        for sku in caps.skus
    })
    spec = job(max_minutes=30, max_cash_usd=1000, allow=[provider.name])
    direct = provider.quote(spec, state)
    plan = Router([provider], Ledger(tmp_path / "parity.db")).explain_with_state(spec, state)
    if isinstance(direct, Quote):
        assert any(
            quote.sku == direct.sku and quote.est_cost_units == direct.est_cost_units
            and quote.extra == direct.extra and quote.reasons == direct.reasons
            for quote in plan.quotes
        ), provider.name
    else:
        assert any(rej.reason == direct.reason for rej in plan.rejects), provider.name


def test_provider_quote_reject_priority_slots_and_sorting(tmp_path: Path) -> None:
    class ProviderStub:
        name = "stub"

        def capabilities(self) -> ProviderCaps:
            return ProviderCaps(provider=self.name, max_slots=1, skus=[
                SkuSpec(sku="metered", pool="missing", vram_gb=8, units_per_hour=2),
                SkuSpec(sku="small", pool="free", vram_gb=0),
            ])

    provider = ProviderStub()
    spec = job(resources=ResourceReq(min_vram_gb=4))
    state = QuotaState()
    assert evaluate_provider_quote(provider, spec, state, NOW).reason == RejectReason.POOL_EMPTY
    state.slots[provider.name] = SlotState(provider=provider.name, active=1, limit=1)
    assert evaluate_provider_quote(provider, spec, state, NOW).reason == RejectReason.NO_SLOT
    state.slots.clear()
    state.circuit_broken.add(provider.name)
    assert evaluate_provider_quote(provider, spec, state, NOW).reason == RejectReason.COOLDOWN
    local = LocalProvider(auto_detect=False, runs_root=tmp_path / "local")
    local.mps_available = True
    local.mps_vram_gb = 16
    free_state = QuotaState(pools={local.pool_name: Pool(name=local.pool_name, provider=local.name, unit="none", granted=0)})
    local_quote = local.quote(job(), free_state)
    assert isinstance(local_quote, Quote) and local_quote.sku == "local-cpu"
    assert local_quote.reasons == ["local execution"]


def test_provider_reject_priority_and_modal_rate() -> None:
    provider = ModalProvider()
    sku = provider.capabilities().skus[0]
    spec = job(resources=ResourceReq(gpu=sku.gpu), max_cash_usd=100, max_minutes=60)
    rate = provider.sku_hourly_rate(sku, spec)
    quote = evaluate_sku(provider.name, sku, spec, QuotaState(pools={sku.pool: Pool(name=sku.pool, provider=provider.name, unit="usd", granted=1000, is_cash=True)}), NOW, provider=provider)
    assert isinstance(quote, Quote)
    assert quote.extra["hourly_rate_usd"] == rate
    assert any("pessimistic_rate" in reason for reason in quote.reasons)
    assert evaluate_provider_quote(provider, spec, QuotaState(), NOW).reason == RejectReason.POOL_EMPTY
    assert gpu_matches("a10", "a10g")
    assert compute_shadow_rate(Pool(name="free", provider="p", unit="none", granted=0), NOW)[0] == 0
