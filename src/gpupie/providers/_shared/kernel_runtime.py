from __future__ import annotations

import base64
import json
import re
import shlex
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from gpupie.bundle import pack_workspace_bundle
from gpupie.models import AttemptState, AttemptStatus, Handle, JobSpec, StoreURI, utc_now
from gpupie.providers._shared.staging import build_magpie_env, resolve_rclone_conf_bytes, safe_rel_output_path
from gpupie.telemetry import build_colab_telemetry_wrapper, parse_colab_telemetry

KernelExec = Callable[[str, float], str]


@dataclass(frozen=True)
class KernelPaths:
    remote_root: str
    code_dir: str
    in_dir: str
    out_dir: str
    ckpt_dir: str
    pid_path: str
    log_path: str
    rc_path: str
    telemetry_path: str
    rclone_path: str | None = None


def safe_job_id(job_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", job_id)


def stage_kernel_workspace(
    exec_code: KernelExec, spec: JobSpec, paths: KernelPaths, *,
    upload_raw_chunk_bytes: int, max_file_bytes: int | None = None,
    exclude_dirs: frozenset[str] | None = None,
    exclude_suffixes: frozenset[str] | None = None,
) -> None:
    remote_tar = f"{paths.remote_root}/code.tar.gz"
    init_code = (
        "import os, shutil\n"
        f"os.makedirs({paths.remote_root!r}, exist_ok=True)\n"
        f"shutil.rmtree({paths.code_dir!r}, ignore_errors=True)\n"
        f"for d in ({paths.code_dir!r}, {paths.in_dir!r}, {paths.out_dir!r}, {paths.ckpt_dir!r}):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        f"open({remote_tar!r}, 'wb').close()\n"
    )
    exec_code(init_code, 30.0)
    code_uri = (spec.code.uri or "").strip()
    if spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle") or not code_uri:
        return
    local_code = Path(code_uri).expanduser()
    if not local_code.is_dir():
        return
    extra = spec.code.extra
    options: dict[str, object] = {}
    if max_file_bytes is not None:
        options["max_file_bytes"] = max_file_bytes
    if exclude_dirs is not None:
        options["exclude_dirs"] = exclude_dirs
    if exclude_suffixes is not None:
        options["exclude_suffixes"] = exclude_suffixes
    if isinstance(extra.get("extra_packages"), Mapping):
        options["extra_packages"] = extra["extra_packages"]
    for key in ("include_paths", "exclude_dirs", "exclude_globs"):
        value = extra.get(key)
        if isinstance(value, (list, tuple)):
            options["extra_exclude_dirs" if key == "exclude_dirs" else key] = list(value)
    bundle = pack_workspace_bundle(local_code, strict_max_size=False, **options)
    if not bundle:
        return
    chunk_step = max(3, (upload_raw_chunk_bytes // 3) * 3)
    for offset in range(0, len(bundle), chunk_step):
        chunk_b64 = base64.b64encode(bundle[offset : offset + chunk_step]).decode("ascii")
        exec_code(
            "import base64\n"
            f"with open({remote_tar!r}, 'ab') as fh:\n"
            f"    fh.write(base64.b64decode({chunk_b64!r}))\n",
            60.0,
        )
    extract_code = (
        "import os, pathlib, tarfile\n"
        f"code_root = pathlib.Path({paths.code_dir!r}).resolve()\n"
        f"with tarfile.open({remote_tar!r}, 'r:gz') as tf:\n"
        "    for member in tf.getmembers():\n"
        "        cleaned = str(member.name).replace('\\\\', '/').lstrip('/')\n"
        "        parts = pathlib.Path(cleaned).parts\n"
        "        if not cleaned or any(p in ('', '.', '..') for p in parts):\n"
        "            continue\n"
        "        target = (code_root / pathlib.Path(*parts)).resolve()\n"
        "        try:\n"
        "            target.relative_to(code_root)\n"
        "        except ValueError:\n"
        "            continue\n"
        "        if member.isdir():\n"
        "            target.mkdir(parents=True, exist_ok=True)\n"
        "        elif member.isfile():\n"
        "            target.parent.mkdir(parents=True, exist_ok=True)\n"
        "            src = tf.extractfile(member)\n"
        "            if src is not None:\n"
        "                target.write_bytes(src.read())\n"
        f"if os.path.exists({remote_tar!r}):\n"
        f"    os.remove({remote_tar!r})\n"
    )
    exec_code(extract_code, 60.0)


def stage_rclone_conf(
    exec_code: KernelExec, spec: JobSpec, remote_root: str, *,
    rclone_config_path: str | Path | None = None,
) -> str | None:
    raw = resolve_rclone_conf_bytes(spec, rclone_config_path)
    if not raw:
        return None
    remote_path = f"{remote_root}/.rclone.conf"
    encoded = base64.b64encode(raw).decode("ascii")
    exec_code(
        "import base64, os\n"
        f"p = {remote_path!r}\n"
        "fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
        "with os.fdopen(fd, 'wb') as fh:\n"
        f"    fh.write(base64.b64decode({encoded!r}))\n"
        "os.chmod(p, 0o600)\n",
        30.0,
    )
    return remote_path


def launch_kernel_process(
    exec_code: KernelExec, spec: JobSpec, paths: KernelPaths, *,
    attempt: int, rclone_remote_path: str | None = None,
) -> int | None:
    deadline_ts = int(time.time() + max(1, int(spec.max_minutes)) * 60)
    env_vars = build_magpie_env(
        spec, in_dir=paths.in_dir, out_dir=paths.out_dir, ckpt_dir=paths.ckpt_dir,
        attempt=attempt, deadline=deadline_ts, rclone_config=rclone_remote_path,
    )
    shell_cmd = " ".join(shlex.quote(part) for part in spec.entry)
    if rclone_remote_path:
        py_wrap = (
            "import os, subprocess, sys\n"
            "rc = 1\n"
            "try:\n"
            f"    rc = subprocess.call({list(spec.entry)!r})\n"
            "finally:\n"
            "    try:\n"
            f"        os.remove({rclone_remote_path!r})\n"
            "    except FileNotFoundError:\n"
            "        pass\n"
            "sys.exit(rc)\n"
        )
        shell_cmd = f"python3 -c {shlex.quote(py_wrap)}"
    wrapped_cmd = build_colab_telemetry_wrapper(
        shell_cmd, telemetry_path=paths.telemetry_path, log_path=paths.log_path,
        rc_path=paths.rc_path, cleanup_path=rclone_remote_path,
    )
    launch_code = (
        "import os, subprocess\n"
        "env = os.environ.copy()\n"
        f"env.update({env_vars!r})\n"
        "prev_pp = env.get('PYTHONPATH', '')\n"
        f"env['PYTHONPATH'] = f'{paths.code_dir}:{{prev_pp}}' if prev_pp else {paths.code_dir!r}\n"
        f"for p in ({paths.rc_path!r}, {paths.pid_path!r}, {paths.telemetry_path!r}):\n"
        "    if os.path.exists(p):\n"
        "        os.remove(p)\n"
        f"proc = subprocess.Popen(['bash', '-lc', {wrapped_cmd!r}], cwd={paths.code_dir!r}, env=env, start_new_session=True)\n"
        f"with open({paths.pid_path!r}, 'w', encoding='utf-8') as fh:\n"
        "    fh.write(str(proc.pid))\n"
        "print(proc.pid)\n"
    )
    stdout = exec_code(launch_code, 60.0).strip()
    token = stdout.splitlines()[-1].strip() if stdout else ""
    return int(token) if token.isdigit() else None


def poll_kernel_process(
    exec_code: KernelExec, h: Handle, *, empty_message: str = "empty poll response",
    on_exec_error: Callable[[Exception, float], AttemptStatus] | None = None,
) -> AttemptStatus:
    elapsed = max(0.0, (utc_now() - h.started_at).total_seconds())
    poll_code = (
        "import json, os\n"
        f"rc_path = {str(h.extra.get('rc_path') or '')!r}\n"
        f"pid_path = {str(h.extra.get('pid_path') or '')!r}\n"
        f"telemetry_path = {str(h.extra.get('telemetry_path') or '')!r}\n"
        f"pid = {h.extra.get('pid')!r}\n"
        "done = os.path.exists(rc_path)\n"
        "rc = None\n"
        "if done:\n"
        "    raw_rc = open(rc_path, 'r', encoding='utf-8').read().strip()\n"
        "    rc = int(raw_rc) if raw_rc.lstrip('-').isdigit() else 1\n"
        "if pid is None and pid_path and os.path.exists(pid_path):\n"
        "    raw_pid = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
        "    pid = int(raw_pid) if raw_pid.isdigit() else None\n"
        "alive = False\n"
        "if not done and pid is not None:\n"
        "    try:\n"
        "        os.waitpid(int(pid), os.WNOHANG)\n"
        "    except ChildProcessError:\n"
        "        pass\n"
        "    try:\n"
        "        os.kill(int(pid), 0)\n"
        "        alive = True\n"
        "    except ProcessLookupError:\n"
        "        alive = False\n"
        "    except PermissionError:\n"
        "        alive = True\n"
        "    if alive:\n"
        "        stat_path = f'/proc/{int(pid)}/stat'\n"
        "        if os.path.exists(stat_path):\n"
        "            try:\n"
        "                stat_txt = open(stat_path, 'r', encoding='utf-8').read()\n"
        "                rparen = stat_txt.rfind(')')\n"
        "                if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == 'Z':\n"
        "                    alive = False\n"
        "            except Exception:\n"
        "                pass\n"
        "telemetry = None\n"
        "if telemetry_path and os.path.exists(telemetry_path):\n"
        "    try:\n"
        "        telemetry = json.loads(open(telemetry_path, 'r', encoding='utf-8').read())\n"
        "    except Exception:\n"
        "        telemetry = None\n"
        "print(json.dumps({'done': done, 'rc': rc, 'alive': alive, 'telemetry': telemetry}))\n"
    )
    try:
        text = exec_code(poll_code, 30.0).strip()
    except Exception as exc:
        if on_exec_error is not None:
            return on_exec_error(exc, elapsed)
        return AttemptStatus(state=AttemptState.FAILED, provider_signal="transient", elapsed_sec=elapsed, message=str(exc))
    if not text:
        return AttemptStatus(state=AttemptState.FAILED, provider_signal="transient", elapsed_sec=elapsed, message=empty_message)
    try:
        payload = json.loads(text.splitlines()[-1])
    except (json.JSONDecodeError, ValueError):
        return AttemptStatus(state=AttemptState.FAILED, provider_signal="transient", elapsed_sec=elapsed, message=f"malformed poll response: {text[:200]}")
    telemetry = parse_colab_telemetry(payload.get("telemetry"))
    if payload.get("done"):
        rc = int(payload.get("rc", 1))
        return AttemptStatus(state=AttemptState.SUCCEEDED if rc == 0 else AttemptState.FAILED, exit_code=rc, elapsed_sec=elapsed, telemetry=telemetry)
    if payload.get("alive"):
        return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed, telemetry=telemetry)
    return AttemptStatus(state=AttemptState.FAILED, exit_code=-1, provider_signal="runtime_recycled", elapsed_sec=elapsed, message="remote process exited without writing rc file", telemetry=telemetry)


def read_kernel_logs(exec_code: KernelExec, h: Handle, *, tail: int = 200) -> str:
    log_path = str(h.extra.get("log_path") or "")
    if not log_path:
        return ""
    read_code = (
        "import json, os\n"
        f"log_path = {log_path!r}\n"
        f"tail = {int(tail)!r}\n"
        "text = ''\n"
        "if os.path.exists(log_path):\n"
        "    lines = open(log_path, 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
        "    text = '\\n'.join(lines[-tail:]) if tail > 0 else '\\n'.join(lines)\n"
        "print(json.dumps({'log': text}))\n"
    )
    try:
        stdout = exec_code(read_code, 30.0).strip()
    except Exception:
        return ""
    if not stdout:
        return ""
    try:
        return str(json.loads(stdout.splitlines()[-1]).get("log") or "")
    except json.JSONDecodeError:
        return stdout


def fetch_kernel_outputs(
    exec_code: KernelExec, h: Handle, dest: StoreURI, *,
    max_pull_file_bytes: int = 4 * 1024 * 1024,
    filter_out_by_globs: bool = False, include_code_globs: bool = False,
) -> list[str]:
    out_dir = str(h.extra.get("out_dir") or "")
    code_dir = str(h.extra.get("code_dir") or "") if include_code_globs else ""
    pull_globs = [str(g) for g in (h.extra.get("pull_globs") or []) if str(g).strip()]
    if not out_dir and not (code_dir and pull_globs):
        return []
    pull_code = (
        "import base64, fnmatch, glob, json, os\n"
        f"root = {out_dir!r}\n"
        f"code_dir = {code_dir!r}\n"
        f"pull_globs = {pull_globs!r}\n"
        f"filter_out = {filter_out_by_globs!r}\n"
        f"limit = {max_pull_file_bytes!r}\n"
        "files = {}\n"
        "if root and os.path.isdir(root):\n"
        "    root_real = os.path.realpath(root)\n"
        "    for dirpath, _, filenames in os.walk(root):\n"
        "        for fname in sorted(filenames):\n"
        "            full = os.path.join(dirpath, fname)\n"
        "            if not os.path.isfile(full) or os.path.islink(full):\n"
        "                continue\n"
        "            real = os.path.realpath(full)\n"
        "            if not real.startswith(root_real + os.sep) or os.path.getsize(real) > limit:\n"
        "                continue\n"
        "            rel = os.path.relpath(real, root_real).replace(os.sep, '/')\n"
        "            if filter_out and pull_globs and not any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(fname, p) for p in pull_globs):\n"
        "                continue\n"
        "            with open(real, 'rb') as fh:\n"
        "                files[rel] = base64.b64encode(fh.read()).decode('ascii')\n"
        "if code_dir and pull_globs and os.path.isdir(code_dir):\n"
        "    code_real = os.path.realpath(code_dir)\n"
        "    for pat in pull_globs:\n"
        "        clean = str(pat).strip().lstrip('/')\n"
        "        if not clean:\n"
        "            continue\n"
        "        for full in sorted(glob.glob(os.path.join(code_dir, clean), recursive=True)):\n"
        "            if not os.path.isfile(full) or os.path.islink(full):\n"
        "                continue\n"
        "            real = os.path.realpath(full)\n"
        "            if not real.startswith(code_real + os.sep) or os.path.getsize(real) > limit:\n"
        "                continue\n"
        "            rel = os.path.relpath(real, code_real).replace(os.sep, '/')\n"
        "            if rel not in files:\n"
        "                with open(real, 'rb') as fh:\n"
        "                    files[rel] = base64.b64encode(fh.read()).decode('ascii')\n"
        "print(json.dumps(files))\n"
    )
    text = exec_code(pull_code, 60.0).strip()
    if not text:
        return []
    payload = json.loads(text.splitlines()[-1])
    if not isinstance(payload, dict):
        return []
    dest_dir = Path(dest).expanduser()
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved = dest_dir.resolve()
    written: list[str] = []
    for raw in sorted(payload):
        rel = safe_rel_output_path(raw)
        if rel is None:
            continue
        target = (dest_dir / rel).resolve()
        if not target.is_relative_to(resolved):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(payload[raw]))
        written.append(rel)
    return written


def cancel_kernel_process(exec_code: KernelExec, h: Handle, *, ignore_errors: bool = True) -> None:
    kill_code = (
        "import os, signal\n"
        f"pid = {h.extra.get('pid')!r}\n"
        f"pid_path = {str(h.extra.get('pid_path') or '')!r}\n"
        f"rclone_path = {str(h.extra.get('rclone_path') or '')!r}\n"
        "if pid is None and pid_path and os.path.exists(pid_path):\n"
        "    raw = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
        "    pid = int(raw) if raw.isdigit() else None\n"
        "if pid is not None:\n"
        "    try:\n"
        "        os.killpg(int(pid), signal.SIGTERM)\n"
        "    except ProcessLookupError:\n"
        "        pass\n"
        "    except PermissionError:\n"
        "        try:\n"
        "            os.kill(int(pid), signal.SIGTERM)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "if rclone_path:\n"
        "    try:\n"
        "        os.remove(rclone_path)\n"
        "    except FileNotFoundError:\n"
        "        pass\n"
    )
    if ignore_errors:
        try:
            exec_code(kill_code, 30.0)
        except Exception:
            pass
    else:
        exec_code(kill_code, 30.0)
