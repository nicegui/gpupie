from __future__ import annotations

import hashlib
import shlex
from dataclasses import dataclass, field

from gpupie.checkpoint import is_rclone_remote
from gpupie.models import JobSpec

DEFAULT_MAX_PARALLEL_STAGE = 4


@dataclass(frozen=True)
class DataStageItem:
    remote: str
    dest: str
    force: bool = False


@dataclass(frozen=True)
class BootstrapConfig:
    packages: list[str] = field(default_factory=list)
    data_stage: list[DataStageItem] = field(default_factory=list)
    max_parallel_stage: int = DEFAULT_MAX_PARALLEL_STAGE
    cache_dir: str = ""


def _parse_data_stage_items(raw_items: object) -> list[DataStageItem]:
    if not isinstance(raw_items, (list, tuple)):
        return []
    items: list[DataStageItem] = []
    for raw in raw_items:
        if isinstance(raw, DataStageItem):
            if raw.remote.strip() and raw.dest.strip():
                items.append(
                    DataStageItem(
                        remote=raw.remote.strip(),
                        dest=raw.dest.strip(),
                        force=bool(raw.force),
                    )
                )
            continue
        if isinstance(raw, dict):
            remote = str(raw.get("remote") or "").strip()
            dest = str(raw.get("dest") or "").strip()
            if remote and dest:
                items.append(
                    DataStageItem(
                        remote=remote,
                        dest=dest,
                        force=bool(raw.get("force", False)),
                    )
                )
            continue
        if isinstance(raw, str) and "->" in raw:
            left, right = raw.split("->", 1)
            remote = left.strip()
            dest = right.strip()
            if remote and dest:
                items.append(DataStageItem(remote=remote, dest=dest, force=False))
    return items


def parse_bootstrap_config(spec: JobSpec, *, provider_name: str) -> BootstrapConfig | None:
    skip_packages = provider_name == "modal" or (
        provider_name == "local" and not bool(spec.extra.get("install_packages_local"))
    )
    packages = (
        []
        if skip_packages
        else [pkg.strip() for pkg in spec.env.packages if isinstance(pkg, str) and pkg.strip()]
    )
    data_stage = _parse_data_stage_items(spec.extra.get("data_stage", []))

    if not packages and not data_stage:
        return None

    raw_parallel = spec.extra.get("max_parallel_stage")
    max_parallel_stage = DEFAULT_MAX_PARALLEL_STAGE
    if raw_parallel is not None and not isinstance(raw_parallel, bool):
        try:
            max_parallel_stage = max(1, int(raw_parallel))
        except (TypeError, ValueError):
            max_parallel_stage = DEFAULT_MAX_PARALLEL_STAGE

    raw_cache_dir = spec.extra.get("bootstrap_cache_dir") or spec.extra.get("cache_dir")
    cache_dir = raw_cache_dir.strip() if isinstance(raw_cache_dir, str) else ""

    return BootstrapConfig(
        packages=packages,
        data_stage=data_stage,
        max_parallel_stage=max_parallel_stage,
        cache_dir=cache_dir,
    )


def _packages_cache_hash(packages: list[str]) -> str:
    payload = "\n".join(sorted(packages)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _build_packages_lines(cfg: BootstrapConfig) -> list[str]:
    if not cfg.packages:
        return []
    pkg_hash = _packages_cache_hash(cfg.packages)
    quoted_pkgs = " ".join(shlex.quote(pkg) for pkg in cfg.packages)
    cache_dir_expr = (
        shlex.quote(cfg.cache_dir)
        if cfg.cache_dir
        else '"${GPUPIE_CACHE_DIR:-/tmp/gpupie_bootstrap}"'
    )
    return [
        f"_GPUPIE_CACHE_DIR={cache_dir_expr}",
        'if ! mkdir -p "$_GPUPIE_CACHE_DIR" 2>/dev/null || [ ! -w "$_GPUPIE_CACHE_DIR" ]; then',
        '  _GPUPIE_CACHE_DIR="/tmp/gpupie_bootstrap"',
        '  mkdir -p "$_GPUPIE_CACHE_DIR" || exit $?',
        "fi",
        f'_GPUPIE_PIP_MARKER="$_GPUPIE_CACHE_DIR/pip_{pkg_hash}.ok"',
        'if [ ! -f "$_GPUPIE_PIP_MARKER" ]; then',
        "  if command -v uv >/dev/null 2>&1; then",
        f'    uv pip install -q {quoted_pkgs} || uv pip install -q --system --break-system-packages {quoted_pkgs} || python3 -m pip install -q --disable-pip-version-check --user --break-system-packages {quoted_pkgs} || exit $?',
        "  else",
        '    _PIP_BSP=""',
        '    python3 -m pip install --help 2>/dev/null | grep -q -- "--break-system-packages" && _PIP_BSP="--break-system-packages"',
        f'    python3 -m pip install -q --disable-pip-version-check $_PIP_BSP {quoted_pkgs} || python3 -m pip install -q --disable-pip-version-check --user $_PIP_BSP {quoted_pkgs} || exit $?',
        "  fi",
        '  touch "$_GPUPIE_PIP_MARKER" || exit $?',
        "fi",
    ]


def _build_data_stage_lines(cfg: BootstrapConfig) -> list[str]:
    if not cfg.data_stage:
        return []
    lines: list[str] = [
        "_gpupie_stage_item() {",
        '  local remote="$1"',
        '  local dest="$2"',
        '  local force="$3"',
        '  local use_rclone="$4"',
        '  if [ "$force" != "1" ]; then',
        '    if [ -f "$dest" ] && [ -s "$dest" ]; then',
        "      return 0",
        "    fi",
        '    if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then',
        "      return 0",
        "    fi",
        "  fi",
        '  if [ "$use_rclone" = "1" ]; then',
        '    mkdir -p "$dest" || return $?',
        '    if [ -n "${RCLONE_CONFIG:-}" ]; then',
        '      rclone --config "$RCLONE_CONFIG" copy "$remote" "$dest"',
        "    else",
        '      rclone copy "$remote" "$dest"',
        "    fi",
        "    return $?",
        "  fi",
        '  if [ -d "$remote" ]; then',
        '    mkdir -p "$dest" || return $?',
        '    cp -af "$remote"/. "$dest"/',
        "    return $?",
        "  fi",
        '  if [ -f "$remote" ]; then',
        '    if [ -d "$dest" ]; then',
        '      cp -af "$remote" "$dest"/',
        "    else",
        '      mkdir -p "$(dirname "$dest")" && cp -af "$remote" "$dest"',
        "    fi",
        "    return $?",
        "  fi",
        '  echo "gpupie data_stage source not found: $remote" >&2',
        "  return 1",
        "}",
    ]

    batch_size = max(1, int(cfg.max_parallel_stage))
    for start in range(0, len(cfg.data_stage), batch_size):
        batch = cfg.data_stage[start : start + batch_size]
        lines.append("_gpupie_stage_pids=()")
        for item in batch:
            force_flag = "1" if item.force else "0"
            rclone_flag = "1" if is_rclone_remote(item.remote) else "0"
            lines.append(
                f"_gpupie_stage_item {shlex.quote(item.remote)} {shlex.quote(item.dest)} "
                f"{force_flag} {rclone_flag} &"
            )
            lines.append("_gpupie_stage_pids+=($!)")
        lines.extend(
            [
                "_gpupie_stage_rc=0",
                'for _pid in "${_gpupie_stage_pids[@]}"; do',
                '  wait "$_pid" || _gpupie_stage_rc=$?',
                "done",
                'if [ "$_gpupie_stage_rc" -ne 0 ]; then',
                '  exit "$_gpupie_stage_rc"',
                "fi",
            ]
        )

    return lines


def build_bootstrap_wrapper_cmd(entry: list[str], cfg: BootstrapConfig) -> list[str]:
    if not entry:
        raise ValueError("entry command must not be empty")

    quoted_entry = " ".join(shlex.quote(arg) for arg in entry)
    lines: list[str] = [
        *_build_packages_lines(cfg),
        *_build_data_stage_lines(cfg),
        f"exec {quoted_entry}",
    ]
    return ["bash", "-lc", "\n".join(lines)]
