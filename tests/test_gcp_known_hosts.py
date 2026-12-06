from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pytest

from gpupie.models import CodeRef, JobSpec, ResourceReq
from gpupie.providers import gcp_vm
from gpupie.providers.gcp_vm import CommandResult, GcpVmProvider


class RecordingRunner:
    def __init__(self, handler: Callable[[list[str]], CommandResult]) -> None:
        self.handler = handler
        self.calls: list[tuple[list[str], str | None, float | None]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        cmd = list(args)
        self.calls.append((cmd, input_text, timeout_sec))
        return self.handler(cmd)


@pytest.fixture
def known_hosts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".ssh" / "google_compute_known_hosts"
    path.parent.mkdir()
    return path


def test_run_ssh_disables_host_key_checking(known_hosts: Path) -> None:
    runner = RecordingRunner(lambda cmd: CommandResult(0, stdout="ready"))
    provider = GcpVmProvider(runner=runner)

    assert provider._run_ssh("echo ready").returncode == 0

    cmd = runner.calls[0][0]
    assert {
        "--strict-host-key-checking=no",
        "--ssh-flag=-o StrictHostKeyChecking=no",
        "--ssh-flag=-o UserKnownHostsFile=/dev/null",
    } <= set(cmd)


def test_wait_for_ssh_ready_resolves_hosts_and_retries(known_hosts: Path) -> None:
    preserved = "# saved hosts\n\ncompute.999 ssh-ed25519 unrelated\n"
    known_hosts.write_text(
        preserved
        + "compute.123 ssh-ed25519 stale\n"
        + "10.0.0.2 ssh-ed25519 stale\n"
        + "[203.0.113.2]:22 ssh-ed25519 stale\n"
    )
    ssh_attempts = 0

    def handler(cmd: list[str]) -> CommandResult:
        nonlocal ssh_attempts
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            assert cmd[4:] == [
                "test-vm", "--project", "test-project", "--zone", "us-west1-a", "--format=json"
            ]
            return CommandResult(0, stdout=json.dumps({
                "id": "123",
                "networkInterfaces": [{
                    "networkIP": "10.0.0.2",
                    "accessConfigs": [{"natIP": "203.0.113.2"}],
                }],
            }))
        assert cmd[:3] == ["gcloud", "compute", "ssh"]
        ssh_attempts += 1
        if ssh_attempts == 1:
            return CommandResult(255, stderr=f"Existing host keys found in {known_hosts}")
        assert known_hosts.read_text() == preserved
        return CommandResult(0, stdout="ready")

    runner = RecordingRunner(handler)
    provider = GcpVmProvider(
        runner=runner, project="test-project", instance="test-vm", zone="us-west1-a",
        ssh_ready_timeout_sec=0,
    )
    provider._wait_for_ssh_ready(stop_on_timeout=False)

    assert ssh_attempts == 2
    assert len(runner.calls) == 3
    assert runner.calls[0] == runner.calls[2]
    assert runner.calls[1][2] == 30.0
    assert known_hosts.read_text() == preserved


def test_launch_running_vm_prunes_offending_line_and_retries(known_hosts: Path) -> None:
    preserved = "unrelated ssh-ed25519 keep\n"
    known_hosts.write_text(preserved + "|1|salt|hashed ssh-ed25519 stale\n")
    ssh_attempts = 0

    def handler(cmd: list[str]) -> CommandResult:
        nonlocal ssh_attempts
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(0, stdout="RUNNING")
        assert cmd[:3] == ["gcloud", "compute", "ssh"]
        ssh_attempts += 1
        if ssh_attempts == 1:
            return CommandResult(255, stderr=(
                "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!\n"
                f"Offending ED25519 key in {known_hosts}:2\n"
                "Host key verification failed."
            ))
        assert known_hosts.read_text() == preserved
        return CommandResult(0, stdout='{"pid": 123}')

    runner = RecordingRunner(handler)
    provider = GcpVmProvider(runner=runner, enable_roaming=False)
    spec = JobSpec(
        job_id="known-hosts-running", resources=ResourceReq(gpu="l4"),
        code=CodeRef(uri="."), entry=["true"], extra={"skip_code_bundle": True},
    )
    handle = provider.launch(spec)

    assert handle.extra["pid"] == 123
    assert ssh_attempts == 2
    assert len(runner.calls) == 4
    assert runner.calls[1] == runner.calls[3]
    assert runner.calls[1][1] is not None
    assert runner.calls[1][2] == 120.0
    assert "--format=json" in runner.calls[2][0]


def test_roaming_creation_recovers_during_ssh_readiness(known_hosts: Path) -> None:
    known_hosts.write_text("compute.123 ssh-ed25519 stale\nunrelated ssh-ed25519 keep\n")
    ready_attempts = 0
    target_zone = "us-east1-b"

    def handler(cmd: list[str]) -> CommandResult:
        nonlocal ready_attempts
        if cmd[:4] == ["gcloud", "compute", "instances", "list"]:
            return CommandResult(0, stdout="[]")
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            assert f"--zone={target_zone}" in cmd
            return CommandResult(0)
        assert cmd[cmd.index("--zone") + 1] == target_zone
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            assert "--format=json" in cmd
            return CommandResult(0, stdout='{"id": "123"}')
        assert cmd[:3] == ["gcloud", "compute", "ssh"]
        if cmd[-1] == "echo ready":
            ready_attempts += 1
            if ready_attempts == 1:
                return CommandResult(255, stderr=f"Existing host keys found in {known_hosts}")
            assert known_hosts.read_text() == "unrelated ssh-ed25519 keep\n"
            return CommandResult(0, stdout="ready")
        return CommandResult(0, stdout='{"pid": 456}')

    runner = RecordingRunner(handler)
    provider = GcpVmProvider(
        runner=runner, enable_roaming=True, zone="us-west1-a",
        candidate_zones=[target_zone], ssh_ready_timeout_sec=0,
    )
    spec = JobSpec(
        job_id="known-hosts-roaming", resources=ResourceReq(gpu="l4"),
        code=CodeRef(uri="."), entry=["true"], extra={"skip_code_bundle": True},
    )
    handle = provider.launch(spec)

    assert handle.extra["zone"] == provider.zone == target_zone
    assert handle.extra["pid"] == 456
    assert ready_attempts == 2
    assert [cmd[3] for cmd, _, _ in runner.calls if cmd[2] == "instances"] == [
        "list", "create", "describe"
    ]


def test_unrelated_ssh_failure_does_not_describe_or_prune(known_hosts: Path) -> None:
    original = "test-vm ssh-ed25519 keep\n"
    known_hosts.write_text(original)
    failure = CommandResult(255, stderr="Connection refused")
    runner = RecordingRunner(lambda cmd: failure)
    provider = GcpVmProvider(runner=runner, instance="test-vm")

    assert provider._run_ssh("true") is failure
    assert len(runner.calls) == 1
    assert known_hosts.read_text() == original


@pytest.mark.parametrize("stale_entry", [True, False])
@pytest.mark.parametrize("output_stream", ["stdout", "stderr"])
def test_host_key_retry_is_bounded_and_requires_pruning(
    known_hosts: Path, stale_entry: bool, output_stream: str,
) -> None:
    known_hosts.write_text(
        ("test-vm" if stale_entry else "unrelated") + " ssh-ed25519 key\n"
    )
    detail = f"Existing host keys found in {known_hosts}"
    failure = CommandResult(
        255, stdout=detail if output_stream == "stdout" else "",
        stderr=detail if output_stream == "stderr" else "",
    )

    def handler(cmd: list[str]) -> CommandResult:
        if cmd[:4] == ["gcloud", "compute", "instances", "describe"]:
            return CommandResult(1, stderr="describe unavailable")
        return failure

    runner = RecordingRunner(handler)
    provider = GcpVmProvider(runner=runner, instance="test-vm")

    assert provider._run_ssh("true", zone="us-east1-b") is failure
    assert len(runner.calls) == (3 if stale_entry else 2)
    assert all(cmd[cmd.index("--zone") + 1] == "us-east1-b" for cmd, _, _ in runner.calls)
    assert known_hosts.read_text() == ("" if stale_entry else "unrelated ssh-ed25519 key\n")


@pytest.mark.parametrize("detail", [
    "Existing host keys found in ~/.ssh/google_compute_known_hosts",
    "WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!",
    "Host key verification failed.",
    "Offending RSA key in ~/.ssh/known_hosts:2",
    "Host key for compute.123 has changed",
])
def test_host_key_error_markers(detail: str) -> None:
    assert gcp_vm._is_ssh_host_key_error(detail)


@pytest.mark.parametrize("detail", ["Connection refused", "Permission denied", "key in a file"])
def test_other_ssh_errors_are_not_host_key_errors(detail: str) -> None:
    assert not gcp_vm._is_ssh_host_key_error(detail)


def test_extract_known_hosts_hints(known_hosts: Path) -> None:
    other = known_hosts.parent / "path with spaces" / "known_hosts"
    detail = (
        "Existing host keys found in ~/.ssh/google_compute_known_hosts\n"
        f"Offending ED25519 key in '{other}':12\n"
        f'Add correct host key in "{other}" to get rid of this message.\n'
        f"Offending RSA key in {known_hosts}:0\n"
        f"Existing host keys found in {known_hosts}.backup\n"
        "Offending RSA key in /tmp/not_known_hosts:99\n"
        "Host key for compute.123 has changed at [203.0.113.2]:22; 10.0.0.2\n"
    )

    paths, hosts, line_numbers = gcp_vm._extract_known_hosts_hints(detail)

    assert paths == [known_hosts, other]
    assert hosts == {"compute.123", "203.0.113.2", "10.0.0.2"}
    assert line_numbers == {12}


def test_prune_known_hosts_matches_host_fields_and_preserves_permissions(tmp_path: Path) -> None:
    path = tmp_path / "known_hosts"
    preserved = "# compute.123\n\nunrelated ssh-ed25519 compute.123\ncompute.1234 ssh-ed25519 keep\n"
    path.write_text(
        preserved + "[203.0.113.2]:2222 ssh-ed25519 stale\n"
        + "other,compute.123 ssh-ed25519 stale\n"
    )
    path.chmod(0o644)

    assert gcp_vm._prune_known_hosts_file(
        path, host_tokens={"203.0.113.2", "compute.123"}
    ) == 2
    assert path.read_text() == preserved
    assert path.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == [path]


def test_prune_explicit_lines_includes_comments_and_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "known_hosts"
    path.write_text("# comment\n\n|1|salt|hash ssh-ed25519 stale\nunrelated ssh-ed25519 keep")

    assert gcp_vm._prune_known_hosts_file(
        path, host_tokens=set(), line_numbers={1, 2, 3}
    ) == 3
    assert path.read_text() == "unrelated ssh-ed25519 keep\n"


def test_prune_no_match_does_not_rewrite_file(tmp_path: Path) -> None:
    path = tmp_path / "known_hosts"
    path.write_text("unrelated ssh-ed25519 keep")
    path.chmod(0o640)
    before = path.stat()

    assert gcp_vm._prune_known_hosts_file(path, host_tokens={"test-vm"}) == 0
    assert path.read_text() == "unrelated ssh-ed25519 keep"
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_mode) == (
        before.st_ino, before.st_mtime_ns, before.st_mode
    )
    assert gcp_vm._prune_known_hosts_file(tmp_path / "missing", host_tokens=set()) == 0
    assert gcp_vm._prune_known_hosts_file(tmp_path, host_tokens=set()) == 0


def test_prune_replace_failure_preserves_original_and_removes_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "known_hosts"
    original = "test-vm ssh-ed25519 key\n"
    path.write_text(original)

    def fail_replace(source: Path, destination: Path) -> None:
        assert source.parent == destination.parent == tmp_path
        assert source.stat().st_mode & 0o777 == 0o600
        raise OSError("replace failed")

    monkeypatch.setattr(gcp_vm.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        gcp_vm._prune_known_hosts_file(path, host_tokens={"test-vm"})
    assert path.read_text() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("stdout", [
    "RUNNING", "null", "[]", "1", '"RUNNING"',
    '{"networkInterfaces": null}',
    '{"networkInterfaces": [null, 1, {"accessConfigs": null}]}',
])
def test_resolve_hosts_ignores_non_object_or_malformed_metadata(stdout: str) -> None:
    provider = GcpVmProvider(
        runner=RecordingRunner(lambda cmd: CommandResult(0, stdout=stdout)), instance="test-vm",
    )
    assert provider._resolve_instance_host_targets() == {"test-vm"}


def test_resolve_hosts_reads_all_network_interfaces() -> None:
    metadata = {
        "id": 123,
        "networkInterfaces": [
            {"networkIP": "10.0.0.2", "accessConfigs": [{"natIP": "203.0.113.2"}, None]},
            {"networkIP": "10.0.1.2", "accessConfigs": [{"natIP": "203.0.113.3"}, {}]},
        ],
    }
    provider = GcpVmProvider(
        runner=RecordingRunner(lambda cmd: CommandResult(0, stdout=json.dumps(metadata))),
        instance="test-vm",
    )
    assert provider._resolve_instance_host_targets() == {
        "test-vm", "compute.123", "10.0.0.2", "10.0.1.2", "203.0.113.2", "203.0.113.3"
    }


def test_clear_stale_hosts_limits_line_numbers_to_cited_paths(known_hosts: Path) -> None:
    known_hosts.write_text("unrelated ssh-ed25519 keep\ntest-vm ssh-ed25519 stale\n")
    cited = known_hosts.parent / "known_hosts"
    cited.write_text("|1|salt|hash ssh-ed25519 stale\nunrelated ssh-ed25519 keep\n")
    provider = GcpVmProvider(
        runner=RecordingRunner(lambda cmd: CommandResult(0, stdout="RUNNING")),
        instance="test-vm", known_hosts_path=str(known_hosts),
    )

    assert provider.known_hosts_path == known_hosts
    assert provider._clear_stale_known_hosts(f"Offending RSA key in {cited}:1") == 2
    assert known_hosts.read_text() == cited.read_text() == "unrelated ssh-ed25519 keep\n"


def test_clear_stale_hosts_deduplicates_cited_paths(known_hosts: Path) -> None:
    known_hosts.write_text("|1|salt|hash ssh-ed25519 stale\nunrelated ssh-ed25519 keep\n")
    provider = GcpVmProvider(
        runner=RecordingRunner(lambda cmd: CommandResult(0, stdout="{}")),
        known_hosts_path=known_hosts,
    )
    detail = (
        f"Existing host keys found in {known_hosts}\n"
        f"Offending RSA key in {known_hosts.parent}/../.ssh/google_compute_known_hosts:1\n"
    )

    assert provider._clear_stale_known_hosts(detail) == 1
    assert known_hosts.read_text() == "unrelated ssh-ed25519 keep\n"


def test_clear_stale_hosts_uses_default_when_only_cited_path_is_missing(known_hosts: Path) -> None:
    known_hosts.write_text("|1|salt|hash ssh-ed25519 stale\nunrelated ssh-ed25519 keep\n")
    provider = GcpVmProvider(runner=RecordingRunner(lambda cmd: CommandResult(0, stdout="{}")))
    missing = known_hosts.parent / "missing" / "known_hosts"

    assert provider._clear_stale_known_hosts(f"Offending RSA key in {missing}:1") == 1
    assert known_hosts.read_text() == "unrelated ssh-ed25519 keep\n"
    assert not missing.exists()


def test_default_known_hosts_path_is_resolved_at_cleanup_time(
    known_hosts: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = GcpVmProvider(
        runner=RecordingRunner(lambda cmd: CommandResult(0, stdout="{}")), instance="test-vm",
    )
    later_home = known_hosts.parent.parent / "later-home"
    later_path = later_home / ".ssh" / "google_compute_known_hosts"
    later_path.parent.mkdir(parents=True)
    later_path.write_text("test-vm ssh-ed25519 stale\n")
    monkeypatch.setenv("HOME", str(later_home))

    assert provider.known_hosts_path is None
    assert provider._clear_stale_known_hosts("Host key verification failed.") == 1
    assert later_path.read_text() == ""
