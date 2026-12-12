from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

StoreURI = str
KnownGpuType = Literal["none", "mps", "t4", "l4", "a10", "a10g", "l40s", "a100-40", "a100-80", "h100"]
GpuType = KnownGpuType | str
BillingSource = Literal["actual_api", "estimated_local", "mixed", "none"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FailureClass(StrEnum):
    USER_ERROR = "USER_ERROR"
    OOM = "OOM"
    CAPACITY = "CAPACITY"
    QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"
    PREEMPTED = "PREEMPTED"
    DEADLINE = "DEADLINE"
    INFRA_TRANSIENT = "INFRA_TRANSIENT"
    AUTH = "AUTH"


class RejectReason(StrEnum):
    VRAM = "VRAM"
    INSUFFICIENT_CPU = "INSUFFICIENT_CPU"
    INSUFFICIENT_MEM = "INSUFFICIENT_MEM"
    RUNTIME_LIMIT = "RUNTIME_LIMIT"
    TRUST = "TRUST"
    COOLDOWN = "COOLDOWN"
    POOL_EMPTY = "POOL_EMPTY"
    NO_SLOT = "NO_SLOT"
    DISALLOWED = "DISALLOWED"
    CASH_CAP = "CASH_CAP"
    UNSUPPORTED = "UNSUPPORTED"


class AttemptState(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobState(StrEnum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResourceReq(BaseModel):
    gpu: GpuType | None = None
    min_vram_gb: int = 0
    cpu: int = 2
    mem_gb: int = 8
    gpus: int = 1
    extra: dict[str, Any] = Field(default_factory=dict)


class CodeRef(BaseModel):
    uri: str = "."
    sha256: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class EnvRef(BaseModel):
    env_hash: str = "default"
    lockfile: str | None = None
    packages: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class DataRef(BaseModel):
    name: str
    uri: str
    sha256: str | None = None
    size_gb: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)


class JobSpec(BaseModel):
    job_id: str = Field(default_factory=lambda: f"job-{uuid4().hex[:12]}")
    kind: str = "batch"
    resources: ResourceReq = Field(default_factory=ResourceReq)
    code: CodeRef = Field(default_factory=CodeRef)
    env: EnvRef = Field(default_factory=EnvRef)
    entry: list[str]
    inputs: list[DataRef] = Field(default_factory=list)
    est_minutes: int | None = None
    max_minutes: int = 60
    checkpointable: bool = False
    urgency: Literal["batch", "interactive"] = "batch"
    trust_class: Literal["private", "any"] = "private"
    allow: list[str] | None = None
    deny: list[str] = Field(default_factory=list)
    max_cash_usd: float = 0.0
    outputs_dest: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Pool(BaseModel):
    name: str
    provider: str
    unit: Literal["hour", "usd", "cu", "none"]
    granted: float
    used_metered: float = 0.0
    used_reconciled: float | None = None
    resets_at: datetime | None = None
    rollover_days: int = 0
    safety_cap_ratio: float = 0.9
    cash_equiv_rate: float = 0.0
    is_cash: bool = False
    est_demand_per_day: float = 0.0
    shadow_k: float = 2.0
    min_reserved_vram_gb: int = 0
    exhausted_until: datetime | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def effective_granted(self) -> float:
        return self.granted * self.safety_cap_ratio

    @property
    def used_effective(self) -> float:
        if self.used_reconciled is not None:
            return max(self.used_metered, self.used_reconciled)
        return self.used_metered

    @property
    def remaining(self) -> float:
        if self.unit == "none":
            return float("inf")
        return max(0.0, self.effective_granted - self.used_effective)


class SlotState(BaseModel):
    provider: str
    active: int = 0
    limit: int = 1
    extra: dict[str, Any] = Field(default_factory=dict)


class Cooldown(BaseModel):
    provider: str
    sku: str
    until: datetime
    failures: int = 1
    reason: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class QuotaState(BaseModel):
    pools: dict[str, Pool] = Field(default_factory=dict)
    slots: dict[str, SlotState] = Field(default_factory=dict)
    cooldowns: dict[tuple[str, str], Cooldown] = Field(default_factory=dict)
    circuit_broken: set[str] = Field(default_factory=set)
    extra: dict[str, Any] = Field(default_factory=dict)


class SkuSpec(BaseModel):
    sku: str
    pool: str
    gpu: GpuType = "none"
    vram_gb: int = 0
    gpus: int = 1
    cpu_cores: float = 0.0
    mem_gb: float = 0.0
    max_runtime_minutes: int = 1440
    units_per_hour: float = 0.0
    setup_sec: int = 0
    speed_factor: float = 1.0
    extra: dict[str, Any] = Field(default_factory=dict)


class ProviderCaps(BaseModel):
    provider: str
    trust_class: Literal["private", "untrusted_p2p"] = "private"
    max_slots: int = 1
    skus: list[SkuSpec] = Field(default_factory=list)
    supports_checkpoint: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class Quote(BaseModel):
    provider: str
    sku: str
    pool: str
    est_cost_units: float
    shadow_cost_usd: float
    est_cash_usd: float = 0.0
    est_start_sec: int
    est_run_sec: int
    score: float = 0.0
    vram_gb: int = 0
    reasons: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class Reject(BaseModel):
    provider: str
    sku: str | None = None
    pool: str | None = None
    reason: RejectReason
    detail: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class RoutingPlan(BaseModel):
    job_id: str
    quotes: list[Quote] = Field(default_factory=list)
    rejects: list[Reject] = Field(default_factory=list)
    selected: Quote | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Handle(BaseModel):
    provider: str
    sku: str
    pool: str
    job_id: str
    attempt: int
    remote_id: str
    started_at: datetime = Field(default_factory=utc_now)
    workdir: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Lease(BaseModel):
    lease_id: str
    provider: str
    sku: str
    env_hash: str
    expires_at: datetime
    extra: dict[str, Any] = Field(default_factory=dict)


class AttemptStatus(BaseModel):
    state: AttemptState
    remote_handle_id: str | None = None
    exit_code: int | None = None
    provider_signal: str | None = None
    elapsed_sec: float = 0.0
    message: str = ""
    telemetry: dict[str, float] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class AttemptRecord(BaseModel):
    job_id: str
    attempt: int
    provider: str
    sku: str
    pool: str
    state: AttemptState
    exit_code: int | None = None
    failure: FailureClass | None = None
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    elapsed_sec: float = 0.0
    cost_units: float = 0.0
    log_tail: str = ""
    gpu_util_avg: float | None = None
    vram_peak_gb: float | None = None
    cpu_util_avg: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class UsageEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid4().hex)
    pool: str
    provider: str
    sku: str
    job_id: str | None = None
    attempt: int | None = None
    units: float
    unit: str
    source: Literal["metered", "reconciled"] = "metered"
    recorded_at: datetime = Field(default_factory=utc_now)
    extra: dict[str, Any] = Field(default_factory=dict)
    reconcile_mode: Literal["delta", "snapshot"] = "delta"
    actual_billing: bool = False

    @model_validator(mode="after")
    def derive_reconciliation(self) -> UsageEvent:
        if "reconcile_mode" not in self.model_fields_set:
            mode = self.extra.get("reconcile_mode")
            if mode in ("delta", "snapshot"):
                object.__setattr__(self, "reconcile_mode", mode)
            elif self.extra.get("snapshot") is True or (self.source == "reconciled" and self.job_id is None):
                object.__setattr__(self, "reconcile_mode", "snapshot")
        if "actual_billing" not in self.model_fields_set:
            actual = self.extra.get("actual_billing")
            if isinstance(actual, bool):
                object.__setattr__(self, "actual_billing", actual)
            elif self.source == "reconciled" and self.unit == "usd":
                billing_source = self.extra.get("billing_source")
                if isinstance(billing_source, str) and billing_source.strip().lower() not in ("", "estimated_local", "none"):
                    object.__setattr__(self, "actual_billing", True)
        return self


class SkuSpend(BaseModel):
    sku: str
    unit: str
    metered_units: float = 0.0
    est_usd: float = 0.0
    jobs_count: int = 0
    events_count: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class PoolSpend(BaseModel):
    pool: str
    provider: str
    unit: str
    metered_units: float = 0.0
    reconciled_units: float | None = None
    est_usd: float = 0.0
    actual_usd: float | None = None
    billing_source: BillingSource = "none"
    cash_equiv_rate: float = 0.0
    is_cash: bool = False
    jobs_count: int = 0
    events_count: int = 0
    by_sku: dict[str, SkuSpend] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class ProviderSpend(BaseModel):
    provider: str
    metered_by_unit: dict[str, float] = Field(default_factory=dict)
    est_usd: float = 0.0
    actual_usd: float | None = None
    billing_source: BillingSource = "none"
    jobs_count: int = 0
    events_count: int = 0
    pools: dict[str, PoolSpend] = Field(default_factory=dict)
    by_sku: dict[str, SkuSpend] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class SpendSummary(BaseModel):
    generated_at: datetime = Field(default_factory=utc_now)
    since: datetime | None = None
    until: datetime | None = None
    provider_filter: str | None = None
    pool_filter: str | None = None
    metered_by_unit: dict[str, float] = Field(default_factory=dict)
    est_usd: float = 0.0
    actual_usd: float | None = None
    billing_source: BillingSource = "none"
    jobs_count: int = 0
    events_count: int = 0
    providers: dict[str, ProviderSpend] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class RunResult(BaseModel):
    job_id: str
    status: Literal["ok", "failed", "cancelled"]
    failure: FailureClass | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    outputs_uri: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    metered: dict[str, float] = Field(default_factory=dict)
    log_tail: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class LeaseAwareProvider(Protocol):
    def register_lease(self, lease: Lease) -> None: ...

    def release_lease(self, runtime_or_lease_id: str) -> None: ...

    def build_lease(self, handle: Handle, spec: JobSpec) -> Lease | None: ...


@runtime_checkable
class ReapableSlotProvider(Protocol):
    def stop_reaped_slot(self, slot: Mapping[str, Any]) -> bool: ...


def get_provider_type(provider: Any) -> str:
    return getattr(provider, "provider_type", None) or getattr(provider, "name", "")


@runtime_checkable
class Provider(Protocol):
    name: str

    def capabilities(self) -> ProviderCaps: ...

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject: ...

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle: ...

    def poll(self, h: Handle) -> AttemptStatus: ...

    def logs(self, h: Handle, tail: int = 200) -> str: ...

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]: ...

    def cancel(self, h: Handle) -> None: ...

    def reap_orphans(self) -> list[str]: ...

    def reconcile_usage(self) -> list[UsageEvent]: ...
