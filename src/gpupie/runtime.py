from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from gpupie.accounts import (
    SUPPORTED_PROVIDER_TYPES,
    ProviderInstanceConfig,
    build_provider_from_config,
    parse_providers_yaml,
)
from gpupie.ledger import Ledger
from gpupie.models import Pool, Provider
from gpupie.router import Router
from gpupie.runner import JobRunner

DEFAULT_POOLS_YAML = Path.home() / ".config" / "gpupie" / "pools.yaml"


@dataclass
class Runtime:
    ledger: Ledger
    router: Router
    runner: JobRunner
    providers: list[Provider]


def _provider_configs(path: Path | None) -> list[ProviderInstanceConfig]:
    configs = {
        name: ProviderInstanceConfig(name=name, type=name)
        for name in SUPPORTED_PROVIDER_TYPES if name != "ssh_host"
    }
    if os.environ.get("GPUPIE_SSH_HOST", "").strip():
        configs["ssh_host"] = ProviderInstanceConfig(
            name="ssh_host", type="ssh_host", pool=os.environ.get("GPUPIE_SSH_POOL", "").strip() or "ssh-free",
        )
    if path:
        for cfg in parse_providers_yaml(path):
            configs[cfg.name] = cfg
    return [cfg for cfg in configs.values() if cfg.enabled]


def build_runtime(
    db_path: str | Path | None = None,
    pools_yaml: str | Path | None = None,
    runs_root: str | Path | None = None,
    outputs_root: str | Path | None = None,
    providers: list[Provider] | None = None,
    rclone_config_path: str | Path | None = None,
) -> Runtime:
    ledger = Ledger(db_path=db_path)
    candidate = Path(pools_yaml or os.environ.get("GPUPIE_POOLS") or DEFAULT_POOLS_YAML).expanduser()
    loaded_yaml_path = candidate if candidate.exists() else None
    configs = _provider_configs(loaded_yaml_path) if providers is None else []
    if loaded_yaml_path:
        ledger.load_pools_yaml(loaded_yaml_path, preserve_usage=True)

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

    if providers is None:
        effective_rclone = (
            rclone_config_path
            if rclone_config_path is not None
            else os.environ.get("GPUPIE_RCLONE_CONFIG") or os.environ.get("RCLONE_CONFIG")
        )
        providers = []
        for cfg in configs:
            if cfg.max_slots is not None:
                ledger.slot_overrides.setdefault(cfg.name, cfg.max_slots)
            providers.append(build_provider_from_config(
                cfg, ledger=ledger, runs_root=runs_root, effective_rclone=effective_rclone,
                slot_overrides=ledger.slot_overrides,
            ))
    router = Router(providers=providers, ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=outputs_root)
    return Runtime(ledger=ledger, router=router, runner=runner, providers=providers)
