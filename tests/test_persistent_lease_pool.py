from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from gpupie.lease_pool import LeasePool
from gpupie.ledger import Ledger
from gpupie.models import Handle, JobSpec, Lease, Pool, ResourceReq, utc_now
from gpupie.providers.colab import ColabProvider
from gpupie.router import Router
from gpupie.runner import JobRunner


def _make_colab_pool() -> Pool:
    return Pool(
        name="colab-cu",
        provider="colab",
        unit="cu",
        granted=100.0,
        safety_cap_ratio=0.95,
        cash_equiv_rate=0.1,
    )


def _handle_execute_code(
    state: dict[str, Any], args: dict[str, Any]
) -> tuple[bool, str, dict[str, Any]]:
    code = str(args.get("code") or "")
    session = args.get("session")
    state["execute_calls"].append({"session": session, "runtime": args.get("runtime")})
    if session:
        state["reused_sessions"].append(str(session))
    if "open(" in code and "'wb'" in code and "code.tar.gz" in code:
        sess = str(session or f"projects/p/locations/us/sessions/sess-persist-{state['created_count']}")
        return False, "{}", {"session": sess, "stdout": ""}
    if "subprocess.Popen" in code:
        return False, "{}", {"stdout": "4242\n"}
    if "'done': done, 'rc': rc, 'alive': alive" in code:
        return False, "{}", {"stdout": json.dumps({"done": True, "rc": 0, "alive": False})}
    if "json.dumps({'log': text})" in code:
        return False, "{}", {"stdout": json.dumps({"log": "ok"})}
    if "os.walk(root)" in code:
        return False, "{}", {"stdout": "{}"}
    return False, "{}", {"stdout": ""}


def _make_fake_colab_transport(
    state: dict[str, Any],
) -> Any:
    def fake_transport(
        name: str, args: dict[str, Any], timeout: int | None
    ) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            state["created_count"] += 1
            idx = state["created_count"]
            rt_name = f"projects/p/locations/us/runtimes/rt-persist-{idx}"
            state["created_runtimes"].append(rt_name)
            state["active_runtimes"][rt_name] = {
                "name": rt_name,
                "state": "RUNNING",
                "createTime": state["runtime_create_time"],
                "runtimeSpec": {
                    "variant": "VARIANT_GPU",
                    "accelerator": "L4",
                    "shape": "SHAPE_STANDARD",
                },
            }
            return False, "{}", {"name": rt_name}
        if name == "list_runtimes":
            return False, "{}", {"runtimes": list(state["active_runtimes"].values())}
        if name == "delete_runtime":
            rt_name = str(args["name"])
            state["active_runtimes"].pop(rt_name, None)
            state["deleted_runtimes"].append(rt_name)
            return False, "{}", {}
        if name == "execute_code":
            return _handle_execute_code(state, args)
        return False, "{}", {}

    return fake_transport


def _build_colab_runner(
    db_path: Path, outputs_root: Path, transport: Any
) -> tuple[JobRunner, ColabProvider, Ledger]:
    ledger = Ledger(db_path)
    if ledger.get_pool("colab-cu") is None:
        ledger.upsert_pool(_make_colab_pool())
    provider = ColabProvider(transport=transport)
    router = Router(providers=[provider], ledger=ledger)
    runner = JobRunner(
        router=router,
        ledger=ledger,
        outputs_root=outputs_root,
        poll_interval_sec=0.0,
        transient_backoff_sec=0.0,
    )
    return runner, provider, ledger


def test_cross_process_runner_reuses_persisted_warm_lease(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    state: dict[str, Any] = {
        "created_count": 0,
        "created_runtimes": [],
        "active_runtimes": {},
        "deleted_runtimes": [],
        "execute_calls": [],
        "reused_sessions": [],
        "runtime_create_time": (utc_now() - timedelta(hours=3)).isoformat(),
    }
    transport = _make_fake_colab_transport(state)

    runner1, _, _ = _build_colab_runner(db_path, tmp_path / "out1", transport)
    res1 = runner1.run(
        JobSpec(job_id="job-1", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))
    )
    assert res1.status == "ok"
    assert state["created_count"] == 1
    leases_after_run1 = runner1.warm_leases()
    assert len(leases_after_run1) == 1
    expected_runtime = leases_after_run1[0].extra["runtime_name"]
    expected_session = leases_after_run1[0].extra["session_name"]
    assert expected_runtime == "projects/p/locations/us/runtimes/rt-persist-1"
    assert expected_session == "projects/p/locations/us/sessions/sess-persist-1"

    runner2, _, _ = _build_colab_runner(db_path, tmp_path / "out2", transport)
    assert len(runner2.warm_leases()) == 1
    res2 = runner2.run(
        JobSpec(job_id="job-2", entry=["python3", "eval.py"], resources=ResourceReq(gpu="l4"))
    )
    assert res2.status == "ok"
    assert state["created_count"] == 1
    assert expected_session in state["reused_sessions"]
    leases_after_run2 = runner2.warm_leases()
    assert len(leases_after_run2) == 1
    assert leases_after_run2[0].extra["runtime_name"] == expected_runtime
    assert leases_after_run2[0].extra["session_name"] == expected_session


def test_borrow_deletes_row_so_second_pool_cannot_double_borrow(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    pool1 = LeasePool(db=ledger.db)
    pool2 = LeasePool(db=ledger.db)
    now = utc_now()
    lease = Lease(
        lease_id="rt-shared",
        provider="colab",
        sku="colab-l4",
        env_hash="env-a",
        expires_at=now + timedelta(minutes=30),
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-shared"},
    )

    class _DummyProvider:
        def register_lease(self, _lease: Lease) -> None:
            pass

        def release_lease(self, _ident: str) -> None:
            pass

    provider = _DummyProvider()
    pool1.return_lease(provider, lease, now)  # type: ignore[arg-type]

    borrowed1 = pool1.borrow("colab", "colab-l4", "env-a", now)
    borrowed2 = pool2.borrow("colab", "colab-l4", "env-a", now)
    assert borrowed1 is not None
    assert borrowed1.lease_id == "rt-shared"
    assert borrowed2 is None


def test_discard_deletes_persisted_lease_by_lease_id_and_runtime_name(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    pool1 = LeasePool(db=ledger.db)
    now = utc_now()
    released: list[str] = []

    class _RecordingProvider:
        def register_lease(self, _lease: Lease) -> None:
            pass

        def release_lease(self, ident: str) -> None:
            released.append(ident)

    provider = _RecordingProvider()
    lease1 = Lease(
        lease_id="lease-1",
        provider="colab",
        sku="colab-l4",
        env_hash="env-1",
        expires_at=now + timedelta(minutes=30),
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-1"},
    )
    lease2 = Lease(
        lease_id="lease-2",
        provider="colab",
        sku="colab-l4",
        env_hash="env-2",
        expires_at=now + timedelta(minutes=30),
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-2"},
    )
    pool1.return_lease(provider, lease1, now)  # type: ignore[arg-type]
    pool1.return_lease(provider, lease2, now)  # type: ignore[arg-type]

    pool1.discard(provider, lease1)  # type: ignore[arg-type]
    handle_for_rt2 = Handle(
        provider="colab",
        sku="colab-l4",
        pool="colab-cu",
        job_id="j2",
        attempt=1,
        remote_id="projects/p/locations/us/runtimes/rt-2",
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-2"},
    )
    pool1.discard(provider, None, handle_for_rt2)  # type: ignore[arg-type]

    pool2 = LeasePool(db=ledger.db)
    assert pool2.warm_leases(now) == []
    with ledger.db.transaction() as conn:
        count = conn.execute("SELECT COUNT(*) AS cnt FROM warm_leases").fetchone()["cnt"]
    assert count == 0
    assert "lease-1" in released
    assert "projects/p/locations/us/runtimes/rt-2" in released


def test_expired_persisted_leases_are_pruned(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.db")
    pool1 = LeasePool(db=ledger.db)
    now = utc_now()

    class _DummyProvider:
        def register_lease(self, _lease: Lease) -> None:
            pass

    provider = _DummyProvider()
    short_lease = Lease(
        lease_id="short-lease",
        provider="colab",
        sku="colab-l4",
        env_hash="env-1",
        expires_at=now + timedelta(seconds=10),
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-short"},
    )
    long_lease = Lease(
        lease_id="long-lease",
        provider="colab",
        sku="colab-l4",
        env_hash="env-1",
        expires_at=now + timedelta(minutes=30),
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-long"},
    )
    pool1.return_lease(provider, short_lease, now)  # type: ignore[arg-type]
    pool1.return_lease(provider, long_lease, now)  # type: ignore[arg-type]

    later = now + timedelta(seconds=60)
    pool2 = LeasePool(db=ledger.db)
    remaining = pool2.warm_leases(later)
    assert [lease.lease_id for lease in remaining] == ["long-lease"]
    with ledger.db.transaction() as conn:
        ids = [row["lease_id"] for row in conn.execute("SELECT lease_id FROM warm_leases").fetchall()]
    assert ids == ["long-lease"]


def test_fresh_runner_reap_orphans_protects_unexpired_persisted_lease(tmp_path: Path) -> None:
    db_path = tmp_path / "ledger.db"
    stale_create_time = (utc_now() - timedelta(hours=3)).isoformat()
    state: dict[str, Any] = {
        "created_count": 0,
        "created_runtimes": [],
        "active_runtimes": {},
        "deleted_runtimes": [],
        "execute_calls": [],
        "reused_sessions": [],
        "runtime_create_time": stale_create_time,
    }
    transport = _make_fake_colab_transport(state)

    runner1, _, _ = _build_colab_runner(db_path, tmp_path / "out1", transport)
    res1 = runner1.run(
        JobSpec(job_id="job-protect", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"))
    )
    assert res1.status == "ok"
    protected_rt = "projects/p/locations/us/runtimes/rt-persist-1"

    orphan_rt = "projects/p/locations/us/runtimes/rt-orphan-99"
    state["active_runtimes"][orphan_rt] = {
        "name": orphan_rt,
        "state": "RUNNING",
        "createTime": stale_create_time,
        "runtimeSpec": {
            "variant": "VARIANT_GPU",
            "accelerator": "L4",
            "shape": "SHAPE_STANDARD",
        },
    }

    runner2, provider2, _ = _build_colab_runner(db_path, tmp_path / "out2", transport)
    assert len(runner2.warm_leases()) == 1
    reaped = provider2.reap_orphans()
    assert reaped == [orphan_rt]
    assert protected_rt in state["active_runtimes"]
    assert protected_rt not in state["deleted_runtimes"]
