from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from gpupie.ledger import Ledger
from gpupie.models import Pool, Provider
from gpupie.providers import (
    ColabProvider,
    GcpVmProvider,
    HFJobsProvider,
    KaggleProvider,
    LocalProvider,
    ModalProvider,
    ModelScopeProvider,
    SshHostProvider,
)
from gpupie.router import Router
from gpupie.runner import JobRunner

DEFAULT_POOLS_YAML = Path.home() / ".config" / "gpupie" / "pools.yaml"


@dataclass
class Runtime:
    ledger: Ledger
    router: Router
    runner: JobRunner
    providers: list[Provider]


def build_runtime(
    db_path: str | Path | None = None,
    pools_yaml: str | Path | None = None,
    runs_root: str | Path | None = None,
    outputs_root: str | Path | None = None,
    providers: list[Provider] | None = None,
    rclone_config_path: str | Path | None = None,
) -> Runtime:
    ledger = Ledger(db_path=db_path)

    yaml_candidate = pools_yaml or os.environ.get("GPUPIE_POOLS")
    if yaml_candidate:
        candidate_path = Path(yaml_candidate).expanduser()
        if candidate_path.exists():
            ledger.load_pools_yaml(candidate_path, preserve_usage=True)
    elif DEFAULT_POOLS_YAML.exists():
        ledger.load_pools_yaml(DEFAULT_POOLS_YAML, preserve_usage=True)

    if ledger.get_pool("local-default") is None:
        ledger.upsert_pool(
            Pool(
                name="local-default",
                provider="local",
                unit="none",
                granted=0.0,
                safety_cap_ratio=1.0,
                cash_equiv_rate=0.0,
            ),
            preserve_usage=True,
        )

    effective_rclone = (
        rclone_config_path
        if rclone_config_path is not None
        else os.environ.get("GPUPIE_RCLONE_CONFIG") or os.environ.get("RCLONE_CONFIG")
    )

    slot_overrides = ledger.slot_overrides

    def _slot_kwargs(provider_name: str) -> dict[str, int]:
        if provider_name in slot_overrides:
            return {"max_slots": slot_overrides[provider_name]}
        return {}

    active_providers = (
        providers
        if providers is not None
        else [
            LocalProvider(runs_root=runs_root, **_slot_kwargs("local")),
            ModalProvider(rclone_config_path=effective_rclone, **_slot_kwargs("modal")),
            ColabProvider(rclone_config_path=effective_rclone, **_slot_kwargs("colab")),
            KaggleProvider(rclone_config_path=effective_rclone, **_slot_kwargs("kaggle")),
            HFJobsProvider(**_slot_kwargs("hf_jobs")),
            GcpVmProvider(rclone_config_path=effective_rclone, **_slot_kwargs("gcp_vm")),
            ModelScopeProvider(rclone_config_path=effective_rclone, **_slot_kwargs("modelscope")),
        ]
    )
    if providers is None and os.environ.get("GPUPIE_SSH_HOST", "").strip():
        ssh_provider = SshHostProvider(rclone_config_path=effective_rclone, **_slot_kwargs("ssh_host"))
        if ledger.get_pool(ssh_provider.pool_name) is None:
            ledger.upsert_pool(
                Pool(
                    name=ssh_provider.pool_name,
                    provider="ssh_host",
                    unit="none",
                    granted=0.0,
                    safety_cap_ratio=1.0,
                    cash_equiv_rate=0.0,
                ),
                preserve_usage=True,
            )
        active_providers.append(ssh_provider)
    router = Router(providers=active_providers, ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=outputs_root)
    return Runtime(ledger=ledger, router=router, runner=runner, providers=active_providers)
