from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from gpupie.ledger import Ledger
from gpupie.models import Pool, Provider, get_provider_type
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

SUPPORTED_PROVIDER_TYPES = ("local", "modal", "colab", "kaggle", "hf_jobs", "gcp_vm", "modelscope", "ssh_host")


class ProviderInstanceConfig(BaseModel):
    name: str
    type: str
    enabled: bool = True
    pool: str | None = None
    max_slots: int | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        if not name.strip():
            raise ValueError("Provider name must be non-empty")
        return name.strip()

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        if value not in SUPPORTED_PROVIDER_TYPES:
            raise ValueError(f"Unsupported provider type: {value}")
        return value

    @model_validator(mode="after")
    def validate_family(self) -> ProviderInstanceConfig:
        if self.name in SUPPORTED_PROVIDER_TYPES and self.name != self.type:
            raise ValueError(f"Provider name {self.name!r} is reserved for type {self.name!r}")
        return self


class _ProviderLoader(yaml.SafeLoader):
    def construct_document(self, node: yaml.Node) -> Any:
        if isinstance(node, yaml.MappingNode):
            names: set[str] = set()
            for key, value in node.value:
                if key.value != "providers" or not isinstance(value, yaml.MappingNode):
                    continue
                for name, _ in value.value:
                    if not isinstance(name, yaml.ScalarNode):
                        raise ValueError("Provider name must be a string")
                    if name.value in names:
                        raise ValueError(f"Duplicate provider name: {name.value}")
                    names.add(name.value)
        return super().construct_document(node)


def parse_providers_yaml(yaml_path: str | Path) -> list[ProviderInstanceConfig]:
    data = yaml.load(Path(yaml_path).expanduser().read_text(encoding="utf-8"), Loader=_ProviderLoader)
    if not isinstance(data, dict) or data.get("providers") is None:
        return []
    raw = data["providers"]
    if not isinstance(raw, (dict, list)):
        raise ValueError("providers must be a mapping or list")
    entries = raw.items() if isinstance(raw, dict) else ((None, item) for item in raw)
    configs: dict[str, ProviderInstanceConfig] = {}
    for name, entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Provider entry must be a mapping")
        fields = {k: v for k, v in entry.items() if k in ProviderInstanceConfig.model_fields}
        if isinstance(raw, dict):
            if "name" in fields and fields["name"] != name:
                raise ValueError(f"Provider name does not match mapping key: {name}")
            fields["name"] = name
        if fields.get("name") in SUPPORTED_PROVIDER_TYPES:
            fields.setdefault("type", fields["name"])
        cfg = ProviderInstanceConfig.model_validate(fields)
        inline = {k: v for k, v in entry.items() if k not in ProviderInstanceConfig.model_fields}
        cfg.options = {**inline, **cfg.options}
        if cfg.name in configs:
            raise ValueError(f"Duplicate provider name: {cfg.name}")
        configs[cfg.name] = cfg
    return list(configs.values())


_POOL_SUFFIX = {
    "local": "default", "modal": "free", "colab": "cu", "kaggle": "weekly",
    "hf_jobs": "cash", "gcp_vm": "cash", "modelscope": "free", "ssh_host": "free",
}
_CANONICAL_POOLS = {"hf_jobs": "hf-cash", "gcp_vm": "gcp-cash", "ssh_host": "ssh-free"}


def _pool_name(cfg: ProviderInstanceConfig, ledger: Ledger) -> str:
    if cfg.pool:
        return cfg.pool
    pools = ledger.list_pools()
    bound = [p.name for p in pools if p.provider == cfg.name]
    if len(bound) == 1:
        return bound[0]
    fallback = f"{cfg.name}-{_POOL_SUFFIX[cfg.type]}"
    if cfg.name == cfg.type:
        fallback = _CANONICAL_POOLS.get(cfg.type, fallback)
    elif fallback in _CANONICAL_POOLS.values():
        fallback = f"{cfg.type}-{fallback}"
    if any(p.name == fallback and p.provider != cfg.name for p in pools):
        raise ValueError(f"Pool {fallback!r} belongs to another provider, specify a pool for {cfg.name!r}")
    return fallback


_HARDWARE_OPTIONS = {
    "sku_name", "gpu", "vram_gb", "gpus", "cpu_cores", "mem_gb", "units_per_hour",
    "setup_sec", "speed_factor", "max_runtime_minutes",
}
_PROVIDER_OPTIONS = {
    "colab": {
        "gcloud_config_dir", "adc_path", "quota_project", "token_cache_path", "mcp_url",
        "rpc_timeout_sec", "orphan_max_age_sec", "granted_cu",
    },
    "gcp_vm": _HARDWARE_OPTIONS | {
        "gcloud_config_dir", "gcloud_config", "account", "project", "zone", "instance", "base_snapshot",
        "provisioning_model", "candidate_zones", "enable_roaming", "auto_stop", "use_iap", "machine_type",
        "accelerator_spec", "boot_disk_type", "boot_disk_size", "billing_bq_table", "billing_service",
        "billing_use_net_cost", "enable_billing_api", "known_hosts_path",
    },
    "kaggle": {"kaggle_json_path", "username", "work_root", "cli_timeout_sec", "kaggle_bin", "env"},
    "hf_jobs": {"token_path", "namespace", "rates_usd_per_hour", "default_image", "cli_bin", "rclone_bin"},
    "ssh_host": _HARDWARE_OPTIONS | {"host", "port", "remote_path_prefix"},
    "local": {"gpu", "vram_gb", "cpu_cores", "mem_gb", "mps_vram_gb", "auto_detect"},
}


def build_provider_from_config(
    cfg: ProviderInstanceConfig,
    *,
    ledger: Ledger,
    runs_root: str | Path | None,
    effective_rclone: str | Path | None,
    slot_overrides: Mapping[str, int],
) -> Provider:
    pool_name = _pool_name(cfg, ledger)
    allowed = _PROVIDER_OPTIONS.get(cfg.type, set())
    kwargs = {key: value for key, value in cfg.options.items() if key in allowed}
    kwargs["pool_name"] = pool_name
    if "kaggle_json_path" in kwargs or "token_path" in kwargs:
        kwargs["credentials_file_only"] = True
    slots = slot_overrides.get(cfg.name, cfg.max_slots)
    if slots is not None:
        kwargs["max_slots"] = slots
    if cfg.type != "local":
        kwargs["rclone_config_path"] = cfg.options.get("rclone_config_path", effective_rclone)
    if cfg.type == "colab":
        if "granted_cu" not in kwargs:
            pool = ledger.get_pool(pool_name)
            if pool and pool.granted > 0:
                kwargs["granted_cu"] = pool.granted
        return ColabProvider(name=cfg.name, **kwargs)
    if cfg.type == "gcp_vm":
        return GcpVmProvider(name=cfg.name, **kwargs)
    if cfg.type == "ssh_host":
        if "path_prefix" in cfg.options:
            kwargs.setdefault("remote_path_prefix", cfg.options["path_prefix"])
        ssh = SshHostProvider(name=cfg.name, **kwargs)
        if ledger.get_pool(ssh.pool_name) is None:
            ledger.upsert_pool(Pool(
                name=ssh.pool_name, provider=cfg.name, unit="none", granted=0.0, safety_cap_ratio=1.0,
            ), preserve_usage=True)
        return ssh
    provider: Provider
    if cfg.type == "local":
        provider = LocalProvider(runs_root=cfg.options.get("runs_root", runs_root), **kwargs)
    else:
        factory = {
            "modal": ModalProvider, "kaggle": KaggleProvider,
            "hf_jobs": HFJobsProvider, "modelscope": ModelScopeProvider,
        }[cfg.type]
        provider = factory(**kwargs)
    provider.name = cfg.name
    return provider


def describe_provider_accounts(providers: Sequence[Provider], ledger: Ledger) -> list[dict[str, Any]]:
    pools = ledger.list_pools()
    rows: list[dict[str, Any]] = []
    for provider in providers:
        row: dict[str, Any] = {
            "name": provider.name,
            "provider_type": get_provider_type(provider),
            "max_slots": provider.capabilities().max_slots,
            "pools": [p.name for p in pools if p.provider == provider.name],
        }
        for field in (
            "gcloud_config_dir", "adc_path", "quota_project", "project", "zone", "instance",
            "provisioning_model", "billing_bq_table", "gcloud_config", "account",
        ):
            value = getattr(provider, field, None)
            if value is not None:
                row[field] = str(value)
        if "adc_path" in row:
            row["adc_exists"] = Path(row["adc_path"]).is_file()
        rows.append(row)
    return rows


def init_google_account(
    alias: str,
    *,
    base_dir: str | Path | None = None,
    project: str = "",
    colab_cu: float = 500.0,
    gcp_usd: float = 100.0,
    instance: str = "gpupie-l4",
    base_snapshot: str = "gpupie-l4-base-snap",
    zone: str = "us-central1-c",
    provisioning_model: str = "SPOT",
    include_colab: bool = True,
    include_gcp: bool = True,
) -> dict[str, Any]:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", alias):
        raise ValueError("Account alias must match ^[a-z0-9][a-z0-9_-]{0,31}$")
    root = Path(base_dir).expanduser() if base_dir else Path.home() / ".config" / "gpupie" / "accounts"
    config_dir = root / alias / "gcloud"
    config_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(config_dir, 0o700)
    adc_path = config_dir / "application_default_credentials.json"
    prefix = f"CLOUDSDK_CONFIG={shlex.quote(str(config_dir))} gcloud"
    adc_cmd = f"{prefix} auth application-default login"
    if include_colab:
        adc_cmd += " --scopes=https://www.googleapis.com/auth/colaboratory,https://www.googleapis.com/auth/cloud-platform"
    commands = [f"{prefix} auth login", adc_cmd]
    if project:
        quoted = shlex.quote(project)
        commands.extend([
            f"{prefix} config set project {quoted}",
            f"{prefix} auth application-default set-quota-project {quoted}",
            f"{prefix} services enable colaboratory.googleapis.com --project {quoted}",
        ])

    pools: list[dict[str, Any]] = []
    providers: dict[str, dict[str, Any]] = {}
    if include_colab:
        name = f"colab-{alias}"
        pools.append({
            "name": f"{name}-cu", "provider": name, "unit": "cu", "granted": colab_cu,
            "safety_cap_ratio": 0.9, "cash_equiv_rate": 0.1, "est_demand_per_day": 5.0,
        })
        providers[name] = {
            "type": "colab", "pool": f"{name}-cu", "gcloud_config_dir": str(config_dir),
            "quota_project": project,
        }
    if include_gcp:
        name = f"gcp_vm-{alias}"
        pools.append({
            "name": f"{name}-cash", "provider": name, "unit": "usd", "granted": gcp_usd,
            "safety_cap_ratio": 0.9, "cash_equiv_rate": 1.0, "is_cash": True,
        })
        providers[name] = {
            "type": "gcp_vm", "pool": f"{name}-cash", "gcloud_config_dir": str(config_dir),
            **({"project": project} if project else {}),
            "zone": zone, "instance": instance, "base_snapshot": base_snapshot, "provisioning_model": provisioning_model,
        }
    config = {"pools": pools, "providers": providers, "slots": {name: 1 for name in providers}}
    return {
        "alias": alias, "gcloud_config_dir": str(config_dir), "adc_path": str(adc_path),
        "adc_exists": adc_path.is_file(), "project": project, "login_commands": commands,
        "pools_yaml_dict": config, "pools_yaml_snippet": yaml.safe_dump(config, sort_keys=False),
    }
