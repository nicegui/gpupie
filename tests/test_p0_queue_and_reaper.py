from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

from gpupie.cli import main as cli_main
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptRecord,
    AttemptState,
    AttemptStatus,
    Handle,
    JobSpec,
    JobState,
    Lease,
    Pool,
    ProviderCaps,
    Quote,
    QuotaState,
    Reject,
    ResourceReq,
    SkuSpec,
    UsageEvent,
    utc_now,
)
from gpupie.router import Router
from gpupie.runner import JobRunner, QueueScheduler
from gpupie.runtime import Runtime
from gpupie.web import build_job_detail_payload, build_overview_payload


class TelemetryStubProvider:
    def __init__(
        self,
        name: str = "stubgpu",
        pool: str = "stub-pool",
        sku: str = "stub-t4",
        telemetry: dict[str, float] | None = None,
        max_slots: int = 1,
        orphans: list[str] | None = None,
    ) -> None:
        self.name = name
        self.pool = pool
        self.sku = sku
        self.telemetry = telemetry or {}
        self.max_slots = max_slots
        self.orphans = list(orphans or [])
        self.launch_count = 0

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku=self.sku,
                    pool=self.pool,
                    gpu="t4",
                    vram_gb=16,
                    cpu_cores=4,
                    mem_gb=16,
                    units_per_hour=1.0,
                )
            ],
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return Quote(
            provider=self.name,
            sku=self.sku,
            pool=self.pool,
            est_cost_units=0.1,
            shadow_cost_usd=0.05,
            est_start_sec=1,
            est_run_sec=5,
            vram_gb=16,
        )

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        self.launch_count += 1
        return Handle(
            provider=self.name,
            sku=self.sku,
            pool=self.pool,
            job_id=spec.job_id,
            attempt=int(spec.extra.get("_attempt", 1)),
            remote_id=f"remote-{spec.job_id}-{self.launch_count}",
        )

    def poll(self, h: Handle) -> AttemptStatus:
        return AttemptStatus(
            state=AttemptState.SUCCEEDED,
            exit_code=0,
            elapsed_sec=12.5,
            telemetry=dict(self.telemetry),
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        return "stub ok"

    def fetch_outputs(self, h: Handle, dest: str) -> list[str]:
        return []

    def cancel(self, h: Handle) -> None:
        return

    def reap_orphans(self) -> list[str]:
        return list(self.orphans)

    def reconcile_usage(self) -> list[UsageEvent]:
        return []


def _get_dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=10)
    return proc.pid


def test_sqlite_schema_migration_adds_missing_columns_idempotently(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE active_slots (
            provider TEXT NOT NULL,
            job_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            handle_id TEXT NOT NULL,
            acquired_at TEXT NOT NULL,
            PRIMARY KEY (provider, job_id, attempt)
        );
        CREATE TABLE attempts (
            job_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            provider TEXT NOT NULL,
            sku TEXT NOT NULL,
            pool TEXT NOT NULL,
            state TEXT NOT NULL,
            exit_code INTEGER,
            failure TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            elapsed_sec REAL NOT NULL DEFAULT 0.0,
            cost_units REAL NOT NULL DEFAULT 0.0,
            log_tail TEXT NOT NULL DEFAULT '',
            extra_json TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY (job_id, attempt)
        );
        """
    )
    conn.commit()
    conn.close()

    ledger = Ledger(db_path)
    Ledger(db_path)

    with ledger._connection() as verify_conn:
        slot_cols = {row["name"] for row in verify_conn.execute("PRAGMA table_info(active_slots)").fetchall()}
        attempt_cols = {row["name"] for row in verify_conn.execute("PRAGMA table_info(attempts)").fetchall()}

    assert {"pid", "heartbeat_at"} <= slot_cols
    assert {"gpu_util_avg", "vram_peak_gb", "cpu_util_avg"} <= attempt_cols


def test_reap_stale_slots_reaps_dead_pending_and_expired_heartbeat_keeps_live(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "reap.db")
    now = utc_now()
    dead_pid = _get_dead_pid()
    live_pid = os.getpid()

    for jid in ("job-dead", "job-pending", "job-hb", "job-live"):
        ledger.create_job(JobSpec(job_id=jid, entry=["echo", jid]), state=JobState.RUNNING)

    with ledger._connection() as conn:
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("local", "job-dead", 1, "run-dead", now.isoformat(), dead_pid, now.isoformat()),
        )
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "local",
                "job-pending",
                1,
                "pending-job-pending-1",
                (now - timedelta(seconds=400)).isoformat(),
                live_pid,
                now.isoformat(),
            ),
        )
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "modal",
                "job-hb",
                1,
                "remote-hb-1",
                (now - timedelta(seconds=900)).isoformat(),
                live_pid,
                (now - timedelta(seconds=700)).isoformat(),
            ),
        )
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "colab",
                "job-live",
                1,
                "remote-live-1",
                (now - timedelta(seconds=100)).isoformat(),
                live_pid,
                (now - timedelta(seconds=10)).isoformat(),
            ),
        )

    reaped = ledger.reap_stale_slots(
        pending_timeout_sec=300,
        heartbeat_timeout_sec=600,
        check_pid=True,
        now=now,
    )
    reasons_by_job = {item["job_id"]: item["reason"] for item in reaped}
    assert reasons_by_job == {
        "job-dead": "dead_pid",
        "job-pending": "pending_timeout",
        "job-hb": "heartbeat_timeout",
    }

    for stale_id in ("job-dead", "job-pending", "job-hb"):
        job = ledger.get_job(stale_id)
        assert job is not None
        assert job["state"] == JobState.FAILED
        assert job["result"] is not None
        assert job["result"].extra.get("error") == "stale slot reaped"

    live_job = ledger.get_job("job-live")
    assert live_job is not None
    assert live_job["state"] == JobState.RUNNING

    quota = ledger.get_quota_state(slot_limits={"local": 2, "modal": 1, "colab": 1}, now=now)
    assert quota.slots["local"].active == 0
    assert quota.slots["modal"].active == 0
    assert quota.slots["colab"].active == 1

    ledger.heartbeat_slot("colab", "job-live", 1, now=now + timedelta(seconds=30))
    reaped_after_hb = ledger.reap_stale_slots(
        pending_timeout_sec=300,
        heartbeat_timeout_sec=600,
        check_pid=True,
        now=now + timedelta(seconds=500),
    )
    assert reaped_after_hb == []


def test_queue_scheduler_claims_and_executes_queued_job_and_reaps_zombie_slot(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "queue.db")
    ledger.upsert_pool(
        Pool(name="stub-pool", provider="stubgpu", unit="hour", granted=10.0, safety_cap_ratio=1.0)
    )
    provider = TelemetryStubProvider(
        telemetry={"gpu_util_avg": 78.5, "vram_peak_gb": 11.2, "cpu_util_avg": 42.0},
        max_slots=1,
    )
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)

    dead_pid = _get_dead_pid()
    ledger.create_job(JobSpec(job_id="job-zombie", entry=["echo", "z"]), state=JobState.RUNNING)
    with ledger._connection() as conn:
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("stubgpu", "job-zombie", 1, "remote-z", utc_now().isoformat(), dead_pid, utc_now().isoformat()),
        )

    spec = JobSpec(
        job_id="job-queued-1",
        entry=["python", "train.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
    )
    ledger.create_job(spec, state=JobState.QUEUED)
    queued = ledger.list_queued_jobs()
    assert [s.job_id for s in queued] == ["job-queued-1"]

    scheduler = QueueScheduler(runner, poll_interval_sec=0.05)
    summary = scheduler.tick_once()
    assert len(summary["reaped_slots"]) == 1
    assert summary["reaped_slots"][0]["job_id"] == "job-zombie"
    assert summary["dispatched"] == ["job-queued-1"]
    assert ledger.claim_queued_job("job-queued-1") is False

    waited = runner.wait("job-queued-1", max_sec=5.0)
    assert waited["state"] == "ok"
    assert len(waited["attempts"]) == 1
    attempt = waited["attempts"][0]
    assert attempt["gpu_util_avg"] == 78.5
    assert attempt["vram_peak_gb"] == 11.2
    assert attempt["cpu_util_avg"] == 42.0


def test_attempt_telemetry_persistence_and_web_payloads(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "telemetry.db")
    ledger.upsert_pool(
        Pool(name="stub-pool", provider="stubgpu", unit="hour", granted=10.0, safety_cap_ratio=1.0)
    )
    provider = TelemetryStubProvider(
        telemetry={"gpu_util_avg": 9.5, "vram_peak_gb": 2.4, "cpu_util_avg": 85.0},
    )
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)
    rt = Runtime(ledger=ledger, router=router, runner=runner, providers=[provider])

    spec = JobSpec(
        job_id="job-low-gpu",
        entry=["python", "idle.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
    )
    res = runner.run(spec)
    assert res.status == "ok"
    assert len(res.attempts) == 1
    assert res.attempts[0].gpu_util_avg == 9.5
    assert res.attempts[0].vram_peak_gb == 2.4
    assert res.attempts[0].cpu_util_avg == 85.0

    persisted = ledger.get_attempts("job-low-gpu")
    assert len(persisted) == 1
    assert persisted[0].gpu_util_avg == 9.5
    assert persisted[0].vram_peak_gb == 2.4
    assert persisted[0].cpu_util_avg == 85.0

    listed = ledger.list_attempts(job_id="job-low-gpu")
    assert len(listed) == 1
    assert listed[0].vram_peak_gb == 2.4

    overview = build_overview_payload(rt)
    job_entry = next(j for j in overview["jobs"] if j["job_id"] == "job-low-gpu")
    assert job_entry["attempts"][0]["gpu_util_avg"] == 9.5
    assert job_entry["attempts"][0]["vram_peak_gb"] == 2.4
    assert job_entry["attempts"][0]["cpu_util_avg"] == 85.0

    detail = build_job_detail_payload(rt, "job-low-gpu")
    assert detail is not None
    assert detail["attempts"][0]["gpu_util_avg"] == 9.5

    direct_record = AttemptRecord(
        job_id="job-direct",
        attempt=1,
        provider="stubgpu",
        sku="stub-t4",
        pool="stub-pool",
        state=AttemptState.SUCCEEDED,
        gpu_util_avg=51.0,
        vram_peak_gb=8.0,
        cpu_util_avg=20.0,
    )
    ledger.record_attempt(direct_record)
    fetched = ledger.get_attempts("job-direct")
    assert fetched[0].gpu_util_avg == 51.0
    assert fetched[0].vram_peak_gb == 8.0
    assert fetched[0].cpu_util_avg == 20.0


def test_cli_reap_reaps_stale_slots_and_provider_orphans(tmp_path: Path, capsys, monkeypatch) -> None:
    db_path = tmp_path / "cli-reap.db"
    ledger = Ledger(db_path)
    dead_pid = _get_dead_pid()
    ledger.create_job(JobSpec(job_id="job-cli-stale", entry=["echo", "x"]), state=JobState.RUNNING)
    with ledger._connection() as conn:
        conn.execute(
            """
            INSERT INTO active_slots (provider, job_id, attempt, handle_id, acquired_at, pid, heartbeat_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("local", "job-cli-stale", 1, "run-stale", utc_now().isoformat(), dead_pid, utc_now().isoformat()),
        )

    stub = TelemetryStubProvider(name="stubgpu", orphans=["orphan-123"])
    from gpupie import cli as cli_mod

    orig_build = cli_mod.build_runtime

    def _patched_build_runtime(db_path=None, pools_yaml=None, **kwargs):
        return orig_build(db_path=db_path, pools_yaml=pools_yaml, providers=[stub], **kwargs)

    monkeypatch.setattr(cli_mod, "build_runtime", _patched_build_runtime)

    rc = cli_main(["--db", str(db_path), "reap"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["reaped_slots"]) == 1
    assert payload["reaped_slots"][0]["job_id"] == "job-cli-stale"
    assert payload["reaped"]["stubgpu"] == ["orphan-123"]
    assert payload["errors"] == {}


def test_queue_scheduler_start_and_stop(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "sched-bg.db")
    ledger.upsert_pool(
        Pool(name="stub-pool", provider="stubgpu", unit="hour", granted=10.0, safety_cap_ratio=1.0)
    )
    provider = TelemetryStubProvider()
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "outputs", poll_interval_sec=0.01)

    spec = JobSpec(
        job_id="job-bg-1",
        entry=["python", "bg.py"],
        resources=ResourceReq(gpu="t4", min_vram_gb=16),
    )
    ledger.create_job(spec, state=JobState.QUEUED)

    scheduler = QueueScheduler(runner, poll_interval_sec=0.05)
    scheduler.start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            job = ledger.get_job("job-bg-1")
            if job is not None and job["state"] == JobState.OK:
                break
            time.sleep(0.02)
        final_job = ledger.get_job("job-bg-1")
        assert final_job is not None
        assert final_job["state"] == JobState.OK
    finally:
        scheduler.stop()
