from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from gpupie.models import FailureClass, Handle, JobSpec, JobState, Lease, utc_now
from test_runner_and_domain_contracts import ContractProvider, make_runner


@pytest.mark.parametrize("replacement_job", [True, False], ids=["J2-owns-slot", "slot-empty"])
def test_reaped_launch_cancels_before_poll(tmp_path: Path, monkeypatch, replacement_job: bool) -> None:
    provider = ContractProvider()
    runner, ledger = make_runner(tmp_path, provider)
    ledger.slot_overrides[provider.name] = 1
    launch = provider.launch

    def slow_launch(spec: JobSpec, lease: Lease | None = None) -> Handle:
        handle = launch(spec, lease)
        reaped = runner.reap_stale_slots(now=utc_now() + timedelta(hours=1))
        assert [(row["job_id"], row["reason"]) for row in reaped] == [("J1", "pending_timeout")]
        if replacement_job:
            assert ledger.acquire_slot(provider.name, "J2", 1, "remote-J2", 1)
        return handle

    monkeypatch.setattr(provider, "launch", slow_launch)
    result = runner.run(JobSpec(job_id="J1", entry=["true"]))

    assert result.status == "failed"
    assert [handle.job_id for handle in provider.cancelled] == ["J1"]
    assert provider.released == ["warm-runtime"]
    assert provider.poll_count == 0
    attempt, = ledger.get_attempts("J1")
    assert attempt.failure == FailureClass.INFRA_TRANSIENT
    assert attempt.log_tail == "slot lost before launch confirmation"
    assert ledger.get_quota_state({provider.name: 1}).slots[provider.name].active == int(replacement_job)


def test_slot_held_through_output_fetch_and_lease_return(tmp_path: Path, monkeypatch) -> None:
    provider = ContractProvider()
    runner, ledger = make_runner(tmp_path, provider)
    observed = []

    def check_owner() -> None:
        with ledger.db.transaction() as conn:
            owners = conn.execute("SELECT job_id, handle_id FROM active_slots").fetchall()
        observed.append([tuple(row) for row in owners])

    def fetch(handle: Handle, dest: str) -> list[str]:
        check_owner()
        return []

    monkeypatch.setattr(provider, "fetch_outputs", fetch)
    monkeypatch.setattr(provider, "register_lease", lambda lease: check_owner())
    result = runner.run(JobSpec(job_id="J1", entry=["true"]))

    assert result.status == "ok"
    assert observed == [[("J1", "initial")], [("J1", "initial")]]
    assert ledger.get_quota_state({provider.name: 1}).slots[provider.name].active == 0


@pytest.mark.parametrize("terminal_state", [JobState.FAILED, JobState.CANCELLED])
def test_late_success_preserves_terminal_result(tmp_path: Path, monkeypatch, terminal_state: JobState) -> None:
    provider = ContractProvider()
    runner, ledger = make_runner(tmp_path, provider)
    notify = Mock()
    handles_after_reap = []
    monkeypatch.setattr(runner, "_notify_completion", notify)

    def fetch(handle: Handle, dest: str) -> list[str]:
        if terminal_state == JobState.FAILED:
            row, = runner.reap_stale_slots(now=utc_now() + timedelta(hours=1))
            assert row["job_id"] == handle.job_id
            handles_after_reap.append(runner._active_handles.get(handle.job_id))
        else:
            assert runner.cancel(handle.job_id)
        return ["result.txt"]

    monkeypatch.setattr(provider, "fetch_outputs", fetch)
    result = runner.run(JobSpec(job_id="J1", entry=["true"]))
    job = ledger.get_job("J1")

    assert job["state"] == terminal_state
    assert result == job["result"]
    assert result.status == terminal_state.value
    if terminal_state == JobState.FAILED:
        assert result.extra["reap_reason"] == "heartbeat_timeout"
        assert handles_after_reap == [None]
        assert [handle.job_id for handle in provider.cancelled] == ["J1"]
        assert provider.released == ["warm-runtime"]
    assert runner.warm_leases() == []
    notify.assert_not_called()


def test_update_job_expected_states(tmp_path: Path) -> None:
    _, ledger = make_runner(tmp_path, ContractProvider())
    spec = JobSpec(job_id="J1", entry=["true"])
    assert not ledger.update_job(spec.job_id, JobState.OK)
    ledger.create_job(spec, JobState.PENDING)
    assert not ledger.update_job(spec.job_id, JobState.OK, expected_states=())
    assert ledger.update_job(spec.job_id, JobState.RUNNING, expected_states=(JobState.QUEUED, JobState.PENDING))
    assert not ledger.update_job(spec.job_id, JobState.OK, expected_states=(JobState.PENDING,))
    assert ledger.update_job(spec.job_id, JobState.CANCELLED)
    assert ledger.get_job(spec.job_id)["state"] == JobState.CANCELLED
