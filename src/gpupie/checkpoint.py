from __future__ import annotations

import shlex
from dataclasses import dataclass

from gpupie.models import JobSpec

DEFAULT_SYNC_INTERVAL_SEC = 120


@dataclass(frozen=True)
class CheckpointConfig:
    remote_uri: str
    sync_interval_sec: int = DEFAULT_SYNC_INTERVAL_SEC
    local_dir: str = ""


def is_rclone_remote(remote_uri: str) -> bool:
    if remote_uri.startswith(("/", "./", "../", "~")):
        return False
    return ":" in remote_uri


def parse_checkpoint_config(spec: JobSpec) -> CheckpointConfig | None:
    raw_remote = spec.extra.get("checkpoint_remote")
    if not isinstance(raw_remote, str):
        return None
    stripped_remote = raw_remote.strip()
    if not stripped_remote:
        return None

    remote_uri = stripped_remote.replace("{job_id}", spec.job_id)

    raw_interval = spec.extra.get("checkpoint_sync_interval_sec")
    sync_interval_sec = DEFAULT_SYNC_INTERVAL_SEC
    if raw_interval is not None and not isinstance(raw_interval, bool):
        try:
            sync_interval_sec = max(1, int(raw_interval))
        except (TypeError, ValueError):
            sync_interval_sec = DEFAULT_SYNC_INTERVAL_SEC

    raw_dir = spec.extra.get("checkpoint_dir")
    local_dir = raw_dir.strip() if isinstance(raw_dir, str) else ""

    return CheckpointConfig(
        remote_uri=remote_uri,
        sync_interval_sec=sync_interval_sec,
        local_dir=local_dir,
    )


def _build_sync_functions(use_rclone: bool) -> list[str]:
    if use_rclone:
        return [
            "_gpupie_sync_pull() {",
            "  if command -v rclone >/dev/null 2>&1; then",
            '    if [ -n "${RCLONE_CONFIG:-}" ]; then',
            '      rclone --config "$RCLONE_CONFIG" copy "$MAGPIE_CKPT_REMOTE" "$MAGPIE_CKPT_DIR" >/dev/null 2>&1 || true',
            "    else",
            '      rclone copy "$MAGPIE_CKPT_REMOTE" "$MAGPIE_CKPT_DIR" >/dev/null 2>&1 || true',
            "    fi",
            "  fi",
            "}",
            "_gpupie_sync_push() {",
            "  if command -v rclone >/dev/null 2>&1; then",
            '    if [ -n "${RCLONE_CONFIG:-}" ]; then',
            '      rclone --config "$RCLONE_CONFIG" copy "$MAGPIE_CKPT_DIR" "$MAGPIE_CKPT_REMOTE" >/dev/null 2>&1 || true',
            "    else",
            '      rclone copy "$MAGPIE_CKPT_DIR" "$MAGPIE_CKPT_REMOTE" >/dev/null 2>&1 || true',
            "    fi",
            "  fi",
            "}",
        ]
    return [
        "_gpupie_sync_pull() {",
        '  if [ -d "$MAGPIE_CKPT_REMOTE" ]; then',
        '    cp -a "$MAGPIE_CKPT_REMOTE"/. "$MAGPIE_CKPT_DIR"/ 2>/dev/null || true',
        "  fi",
        "}",
        "_gpupie_sync_push() {",
        '  mkdir -p "$MAGPIE_CKPT_REMOTE" 2>/dev/null || true',
        '  cp -a "$MAGPIE_CKPT_DIR"/. "$MAGPIE_CKPT_REMOTE"/ 2>/dev/null || true',
        "}",
    ]


def build_checkpoint_wrapper_cmd(entry: list[str], cfg: CheckpointConfig) -> list[str]:
    if not entry:
        raise ValueError("entry command must not be empty")

    quoted_entry = " ".join(shlex.quote(arg) for arg in entry)
    quoted_remote = shlex.quote(cfg.remote_uri)
    local_dir_expr = shlex.quote(cfg.local_dir) if cfg.local_dir else '"${MAGPIE_OUT:-/tmp}/gpupie_ckpt"'
    interval = max(1, int(cfg.sync_interval_sec))

    lines: list[str] = [
        f"export MAGPIE_CKPT_DIR={local_dir_expr}",
        f"export MAGPIE_CKPT_REMOTE={quoted_remote}",
        'mkdir -p "$MAGPIE_CKPT_DIR"',
        *_build_sync_functions(is_rclone_remote(cfg.remote_uri)),
        "_GPUPIE_CHILD_PID=''",
        "_GPUPIE_SYNC_PID=''",
        "_gpupie_stop_sync() {",
        '  if [ -n "$_GPUPIE_SYNC_PID" ]; then',
        '    kill "$_GPUPIE_SYNC_PID" 2>/dev/null || true',
        '    wait "$_GPUPIE_SYNC_PID" 2>/dev/null || true',
        "    _GPUPIE_SYNC_PID=''",
        "  fi",
        "}",
        "_gpupie_on_signal() {",
        '  local sig="$1"',
        '  local default_rc=143',
        '  if [ "$sig" = "INT" ]; then default_rc=130; fi',
        '  local child_rc="$default_rc"',
        '  if [ -n "$_GPUPIE_CHILD_PID" ]; then',
        '    kill -"$sig" "$_GPUPIE_CHILD_PID" 2>/dev/null || true',
        '    wait "$_GPUPIE_CHILD_PID" 2>/dev/null',
        "    child_rc=$?",
        "  fi",
        "  _gpupie_stop_sync",
        "  _gpupie_sync_push",
        '  exit "$child_rc"',
        "}",
        "trap '_gpupie_on_signal TERM' TERM",
        "trap '_gpupie_on_signal INT' INT",
        "_gpupie_sync_pull",
        "(",
        "  _sleep_pid=''",
        "  trap '[ -n \"$_sleep_pid\" ] && kill \"$_sleep_pid\" 2>/dev/null || true; exit 0' TERM INT",
        "  while true; do",
        f"    sleep {interval} &",
        "    _sleep_pid=$!",
        '    wait "$_sleep_pid" 2>/dev/null || break',
        "    _gpupie_sync_push",
        "  done",
        ") &",
        "_GPUPIE_SYNC_PID=$!",
        "set +e",
        f"{quoted_entry} &",
        "_GPUPIE_CHILD_PID=$!",
        'wait "$_GPUPIE_CHILD_PID"',
        "_GPUPIE_RC=$?",
        "_gpupie_stop_sync",
        "_gpupie_sync_push",
        'exit "$_GPUPIE_RC"',
    ]
    return ["bash", "-lc", "\n".join(lines)]
