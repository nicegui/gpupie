from __future__ import annotations

import os
import plistlib
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

SERVICE_LABEL = "com.gpupie.ui"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7865
DEFAULT_PLIST_PATH = Path.home() / "Library" / "LaunchAgents" / f"{SERVICE_LABEL}.plist"
DEFAULT_LOG_PATH = Path.home() / ".local" / "share" / "gpupie" / "ui.log"

CmdRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

_PID_PATTERN = re.compile(r'"PID"\s*=\s*(\d+)\s*;')


def _default_cmd_runner(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, check=False)


def resolve_gpm_bin(bin_path: str | Path | None = None) -> str:
    if bin_path is not None:
        return str(Path(bin_path).expanduser())
    discovered = shutil.which("gpm")
    if discovered:
        return discovered
    return str(Path(sys.executable).parent / "gpm")


def render_launchd_plist(
    bin_path: str | Path | None = None,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    log_path: str | Path | None = None,
    label: str = SERVICE_LABEL,
    env: dict[str, str] | None = None,
) -> str:
    resolved_bin = resolve_gpm_bin(bin_path)
    resolved_log = str(Path(log_path).expanduser()) if log_path is not None else str(DEFAULT_LOG_PATH)
    payload: dict[str, Any] = {
        "Label": label,
        "ProgramArguments": [resolved_bin, "ui", "--host", str(host), "--port", str(port)],
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": resolved_log,
        "StandardErrorPath": resolved_log,
    }
    if env:
        payload["EnvironmentVariables"] = dict(env)
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def _extract_pid(stdout: str) -> int | None:
    match = _PID_PATTERN.search(stdout or "")
    if match:
        return int(match.group(1))
    return None


def _check_tcp_reachable(host: str, port: int, timeout_sec: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


def install_service(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    *,
    plist_path: str | Path | None = None,
    bin_path: str | Path | None = None,
    log_path: str | Path | None = None,
    label: str = SERVICE_LABEL,
    cmd_runner: CmdRunner | None = None,
    uid: int | None = None,
) -> dict[str, Any]:
    runner = cmd_runner or _default_cmd_runner
    target_plist = Path(plist_path).expanduser() if plist_path is not None else DEFAULT_PLIST_PATH
    target_log = Path(log_path).expanduser() if log_path is not None else DEFAULT_LOG_PATH
    target_plist.parent.mkdir(parents=True, exist_ok=True)
    target_log.parent.mkdir(parents=True, exist_ok=True)

    plist_xml = render_launchd_plist(
        bin_path=bin_path,
        host=host,
        port=port,
        log_path=target_log,
        label=label,
    )
    target_plist.write_text(plist_xml, encoding="utf-8")

    domain = f"gui/{os.getuid() if uid is None else uid}"
    runner(["launchctl", "bootout", domain, str(target_plist)])
    res = runner(["launchctl", "bootstrap", domain, str(target_plist)])
    if res.returncode != 0:
        res = runner(["launchctl", "load", "-w", str(target_plist)])

    return {
        "installed": res.returncode == 0,
        "label": label,
        "plist_path": str(target_plist),
        "url": f"http://{host}:{port}",
        "log_path": str(target_log),
        "returncode": res.returncode,
        "stderr": (res.stderr or "").strip(),
    }


def uninstall_service(
    *,
    plist_path: str | Path | None = None,
    label: str = SERVICE_LABEL,
    cmd_runner: CmdRunner | None = None,
    uid: int | None = None,
) -> dict[str, Any]:
    runner = cmd_runner or _default_cmd_runner
    target_plist = Path(plist_path).expanduser() if plist_path is not None else DEFAULT_PLIST_PATH
    domain = f"gui/{os.getuid() if uid is None else uid}"

    res = runner(["launchctl", "bootout", domain, str(target_plist)])
    if res.returncode != 0 and target_plist.exists():
        res = runner(["launchctl", "unload", "-w", str(target_plist)])

    removed_plist = False
    if target_plist.exists():
        target_plist.unlink()
        removed_plist = True

    return {
        "uninstalled": True,
        "label": label,
        "plist_path": str(target_plist),
        "removed_plist": removed_plist,
        "returncode": res.returncode,
    }


def service_status(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    plist_path: str | Path | None = None,
    log_path: str | Path | None = None,
    label: str = SERVICE_LABEL,
    cmd_runner: CmdRunner | None = None,
    check_port: bool = True,
    port_timeout_sec: float = 0.5,
) -> dict[str, Any]:
    runner = cmd_runner or _default_cmd_runner
    target_plist = Path(plist_path).expanduser() if plist_path is not None else DEFAULT_PLIST_PATH
    target_log = Path(log_path).expanduser() if log_path is not None else DEFAULT_LOG_PATH
    plist_exists = target_plist.exists()

    res = runner(["launchctl", "list", label])
    loaded = res.returncode == 0
    pid = _extract_pid(res.stdout) if loaded else None
    reachable = _check_tcp_reachable(host, port, timeout_sec=port_timeout_sec) if check_port else None

    return {
        "label": label,
        "plist_path": str(target_plist),
        "plist_exists": plist_exists,
        "loaded": loaded,
        "pid": pid,
        "reachable": reachable,
        "running": loaded or bool(reachable),
        "url": f"http://{host}:{port}",
        "log_path": str(target_log),
    }
