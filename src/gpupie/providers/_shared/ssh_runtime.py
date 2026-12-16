from __future__ import annotations

import base64
import fnmatch
import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gpupie.models import Handle, JobSpec, StoreURI
from gpupie.providers._shared.command import CommandResult
from gpupie.providers._shared.staging import StagingSpec, safe_extract_tar_gz, safe_rel_output_path
from gpupie.telemetry import build_colab_telemetry_wrapper

_REMOTE_BOOTSTRAP_PY = """
import base64, io, json, os, pathlib, subprocess, sys, tarfile

payload = json.load(sys.stdin)
run_dir = pathlib.Path(payload["run_dir"]).resolve()
code_dir = run_dir / "code"
for directory in (run_dir, code_dir, run_dir / "in", run_dir / payload.get("out_dir_name", "outputs"), run_dir / "ckpt"):
    directory.mkdir(parents=True, exist_ok=True)
bundle = payload.get("code_bundle_b64")
if bundle:
    directories = []
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(bundle)), mode="r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.replace("\\\\", "/")
            rel = pathlib.PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or member.issym() or member.islnk():
                continue
            target = (code_dir / rel).resolve()
            if not target.is_relative_to(code_dir):
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                directories.append((target, member.mode & 0o777))
            elif member.isfile():
                source = archive.extractfile(member)
                if source is not None:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read())
                    target.chmod(member.mode & 0o777)
    for target, mode in sorted(directories, key=lambda entry: len(entry[0].parts), reverse=True):
        target.chmod(mode)
if payload.get("rclone_conf_b64"):
    config = pathlib.Path(payload.get("rclone_path", str(run_dir / ".rclone.conf")))
    with os.fdopen(os.open(config, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as stream:
        os.chmod(config, 0o600)
        stream.write(base64.b64decode(payload["rclone_conf_b64"]))
script = pathlib.Path(payload.get("launch_script_path", str(run_dir / "launch.sh")))
script.write_text(payload["script_body"], encoding="utf-8")
script.chmod(0o700)
(run_dir / ".gpupie_telemetry.json").write_text("{}", encoding="utf-8")
proc = subprocess.Popen(
    ["bash", str(script)],
    cwd=str(code_dir if bundle else run_dir),
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
)
pathlib.Path(payload.get("pid_path", str(run_dir / ".pid"))).write_text(str(proc.pid), encoding="utf-8")
print(json.dumps({"pid": proc.pid}))
""".strip()

_REMOTE_POLL_PY = """
import json, os, pathlib, sys

run_dir = pathlib.Path(sys.argv[1])
tail = int(sys.argv[2])
rc = None
try:
    value = json.loads((run_dir / "rc.json").read_text())["exit_code"]
    if isinstance(value, int) and not isinstance(value, bool):
        rc = value
except (OSError, ValueError, KeyError, TypeError):
    pass
if rc is None:
    try:
        rc = int((run_dir / ".exit_code").read_text().strip())
    except (OSError, ValueError):
        pass
alive = False
pid = None
try:
    pid = int((run_dir / ".pid").read_text().strip())
    if pid > 1:
        try:
            os.kill(pid, 0)
            alive = True
        except PermissionError:
            alive = True
except (OSError, ValueError):
    pass
telemetry = {}
try:
    telemetry = json.loads((run_dir / ".gpupie_telemetry.json").read_text())
except (OSError, ValueError):
    pass
log_tail = ""
try:
    lines = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    log_tail = "\\n".join(lines[-tail:] if tail > 0 else lines)
except OSError:
    pass
print(json.dumps({"exit_code": rc, "alive": alive, "pid": pid, "telemetry": telemetry, "log_tail": log_tail}))
""".strip()
_REMOTE_HOST_POLL_PY = _REMOTE_POLL_PY.replace('"pid": pid, ', '')

_REMOTE_REAP_PY = """
import json, os, pathlib, signal, sys, time

root = pathlib.Path(sys.argv[1])
active = {pathlib.Path(path).resolve() for path in json.loads(sys.argv[2])}
host = sys.argv[3]
reaped = []
for pid_path in sorted(root.glob("*/*/.pid")):
    run_dir = pid_path.parent
    if run_dir.resolve() in active or (run_dir / "rc.json").exists() or (run_dir / ".exit_code").exists():
        continue
    try:
        pid = int(pid_path.read_text().strip())
        if pid <= 1:
            continue
        os.kill(pid, 0)
        os.killpg(pid, signal.SIGTERM)
    except (OSError, ValueError):
        continue
    time.sleep(1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    reaped.append(f"{host}:{run_dir.parent.name}:{run_dir.name}")
print(json.dumps(reaped))
""".strip()

_REMOTE_FETCH_OUTPUTS_PY = """
import base64, fnmatch, json, os, pathlib, sys

out_root = pathlib.Path(sys.argv[1]).resolve()
globs = json.loads(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else []
code_root = pathlib.Path(sys.argv[3]).resolve() if len(sys.argv) > 3 and sys.argv[3] else None
files = {}
for idx, root_dir in enumerate((out_root, code_root)):
    if root_dir is None or not root_dir.is_dir():
        continue
    if idx == 1 and not globs:
        continue
    for dp, dns, fns in os.walk(root_dir):
        dns[:] = sorted(d for d in dns if not (pathlib.Path(dp) / d).is_symlink())
        for fn in sorted(fns):
            fp = pathlib.Path(dp) / fn
            if fp.is_symlink() or not fp.is_file():
                continue
            rel = fp.relative_to(root_dir).as_posix()
            if globs and not any(fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(fn, pat) for pat in globs):
                continue
            if rel not in files:
                files[rel] = base64.b64encode(fp.read_bytes()).decode("ascii")
print(json.dumps(files))
""".strip()


@dataclass
class TrackedSshRun:
    run_dir: str
    pid: int | None = None
    active: bool = True
    log_tail: str = ""
    handle: Handle | None = None
    pull_globs: tuple[str, ...] = ()
    pending_auto_stop: bool = False
    zone: str = ""


@dataclass(frozen=True)
class LaunchPayload:
    data: dict[str, Any]
    code_staged: bool
    rclone_staged: bool


def safe_job_name(job_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(job_id).strip()).strip("-.") or "job"


def build_launch(
    spec: JobSpec, *, run_dir: str, attempt: int, deadline: int,
    rclone_config_path: str | Path | None, out_dir_name: str,
    validate_names: bool = False, path_prefix: str = "", gcp: bool = False,
) -> LaunchPayload:
    code_dir = f"{run_dir}/code"
    rclone_path = f"{run_dir}/.rclone.conf"
    staging = StagingSpec.from_job_spec(
        spec, in_dir=f"{run_dir}/in", out_dir=f"{run_dir}/{out_dir_name}",
        ckpt_dir=f"{run_dir}/ckpt", code_dir=code_dir, attempt=attempt,
        deadline=deadline, provider_rclone_config_path=rclone_config_path,
        rclone_remote_path=rclone_path, validate_names=validate_names,
    )
    bundle = staging.code_bundle_b64
    rclone = staging.rclone_conf_b64
    exports = [f"export {key}={shlex.quote(value)}" for key, value in sorted(staging.env_vars.items())]
    if path_prefix:
        exports.append(f'export PATH={shlex.quote(path_prefix)}:"${{PATH:-}}"')
    if bundle:
        exports.append(f'export PYTHONPATH={shlex.quote(code_dir)}:"${{PYTHONPATH:-}}"')
    wrapped = build_colab_telemetry_wrapper(
        shlex.join(list(spec.entry)), telemetry_path=f"{run_dir}/.gpupie_telemetry.json",
        log_path=f"{run_dir}/run.log", rc_path=f"{run_dir}/.exit_code",
        cleanup_path=rclone_path if rclone else None,
    )
    script_lines = ["#!/usr/bin/env bash"] if gcp else []
    script_lines.extend(["set -u", *exports, f"cd {shlex.quote(code_dir if bundle else run_dir)}", wrapped])
    if not gcp:
        rc_tmp = shlex.quote(f"{run_dir}/rc.json.tmp")
        script_lines.extend([
            f"printf '{{\"exit_code\": %s}}\\n' \"$rc\" > {rc_tmp}",
            f"mv {rc_tmp} {shlex.quote(f'{run_dir}/rc.json')}",
        ])
    data: dict[str, Any] = {
        "run_dir": run_dir, "code_bundle_b64": bundle, "rclone_conf_b64": rclone,
        "script_body": "\n".join([*script_lines, ""]),
    }
    if gcp:
        data.update(out_dir_name=out_dir_name, rclone_path=rclone_path,
                    launch_script_path=f"{run_dir}/launch.sh", pid_path=f"{run_dir}/.pid")
    return LaunchPayload(data, bool(bundle), bool(rclone))


def bootstrap_command() -> str:
    return f"python3 -c {shlex.quote(_REMOTE_BOOTSTRAP_PY)}"


def poll_command(run_dir: str, tail: int = 200, *, script: str = _REMOTE_POLL_PY) -> str:
    return f"python3 -c {shlex.quote(script)} {shlex.quote(run_dir)} {int(tail)}"


def parse_json_object(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    if not text:
        return {}
    for candidate in (text, *reversed(text.splitlines())):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def parse_launch_pid(stdout: str, *, min_pid: int) -> int | None:
    pid = parse_json_object(stdout).get("pid")
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid >= min_pid else None


def poll_result(payload: dict[str, Any]) -> tuple[int | None, bool, str]:
    raw = payload.get("exit_code")
    rc = raw if isinstance(raw, int) and not isinstance(raw, bool) else None
    return rc, bool(payload.get("alive")), str(payload.get("log_tail") or "")


def log_command(run_dir: str, tail: int) -> str:
    path = shlex.quote(f"{run_dir}/run.log")
    read = f"tail -n {int(tail)} {path}" if tail > 0 else f"cat {path}"
    return f"if [ -f {path} ]; then {read}; fi"


def tail_text(text: str, tail: int) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-tail:] if tail > 0 else lines)


def fetch_tar_outputs(res: CommandResult, dest: StoreURI, pull_globs: list[str]) -> list[str]:
    if not res.stdout.strip():
        return []
    raw = base64.b64decode(res.stdout)
    dest_dir = Path(dest).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    return safe_extract_tar_gz(raw, dest_dir, pull_globs=pull_globs)


def fetch_file_outputs(files_map: dict[str, Any], dest: StoreURI, pull_globs: list[str]) -> list[str]:
    dest_dir = Path(dest).expanduser()
    dest_dir.mkdir(parents=True, exist_ok=True)
    root = dest_dir.resolve()
    written: list[str] = []
    for raw_rel in sorted(files_map):
        b64_val = files_map[raw_rel]
        if not isinstance(b64_val, str):
            continue
        rel = safe_rel_output_path(str(raw_rel))
        if not rel or (pull_globs and not any(
            fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(Path(rel).name, pat) for pat in pull_globs
        )):
            continue
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            continue
        try:
            content = base64.b64decode(b64_val.encode("ascii"), validate=True)
        except (ValueError, UnicodeError):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        written.append(rel)
    return written


def host_cancel_command(run_dir: str, pid: int | None) -> str:
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1:
        load_pid = f"p={pid}"
    else:
        load_pid = f"p=$(cat {shlex.quote(f'{run_dir}/.pid')} 2>/dev/null)"
    log_path = shlex.quote(f"{run_dir}/run.log")
    command = (
        f"{load_pid}; case $p in ''|*[!0-9]*) ;; *) "
        'if [ "$p" -gt 1 ]; then kill -TERM -- -"$p" 2>/dev/null || true; '
        'sleep 1; kill -KILL -- -"$p" 2>/dev/null || true; fi ;; esac; '
        f"if [ -f {log_path} ]; then tail -n 200 {log_path}; fi"
    )
    return f"bash -c {shlex.quote(command)}"


def gcp_cancel_command(run_dir: str, pid: int | None) -> str:
    log_path = shlex.quote(f"{run_dir}/run.log")
    pid_path = shlex.quote(f"{run_dir}/.pid")
    if isinstance(pid, int) and pid > 0:
        kill = (
            f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null || true; "
            f"sleep 1; kill -KILL -{pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null || true"
        )
    else:
        kill = (
            f"if [ -f {pid_path} ]; then p=$(cat {pid_path}); "
            "kill -TERM -$p 2>/dev/null || kill -TERM $p 2>/dev/null || true; "
            "sleep 1; kill -KILL -$p 2>/dev/null || kill -KILL $p 2>/dev/null || true; fi"
        )
    return "; ".join([kill, f"if [ -f {log_path} ]; then tail -n 200 {log_path}; fi"])


def reap_command(root: str, active: list[str], host: str) -> str:
    return shlex.join(["python3", "-c", _REMOTE_REAP_PY, root, json.dumps(active), host])
