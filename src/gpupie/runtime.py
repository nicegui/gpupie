from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from gpupie.ledger import Ledger
from gpupie.models import Pool, Provider
from gpupie.providers.local import LocalProvider
from gpupie.router import Router
from gpupie.runner import JobRunner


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
) -> Runtime:
    ledger = Ledger(db_path=db_path)

    yaml_candidate = pools_yaml or os.environ.get("GPUPIE_POOLS")
    if yaml_candidate and Path(yaml_candidate).expanduser().exists():
        ledger.load_pools_yaml(Path(yaml_candidate).expanduser(), preserve_usage=True)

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

    active_providers = providers if providers is not None else [LocalProvider(runs_root=runs_root)]
    router = Router(providers=active_providers, ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=outputs_root)
    return Runtime(ledger=ledger, router=router, runner=runner, providers=active_providers)
