from __future__ import annotations

import base64
import fnmatch
import io
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from gpupie.bundle import pack_workspace_bundle
from gpupie.models import JobSpec


def read_rclone_conf(rclone_config_path: str | Path | None, *, allow_env_default: bool = False) -> bytes | None:
    raw = rclone_config_path
    if raw is None and allow_env_default:
        raw = os.environ.get("RCLONE_CONFIG") or os.path.expanduser("~/.config/rclone/rclone.conf")
    if not raw:
        return None
    try:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate.read_bytes() or None
    except OSError:
        pass
    return None


def resolve_rclone_conf_bytes(
    spec: JobSpec, provider_rclone_config_path: str | Path | None = None,
    *, allow_env_default: bool = False,
) -> bytes | None:
    raw = spec.extra.get("rclone_conf")
    if isinstance(raw, bytes) and raw:
        return raw
    if isinstance(raw, str) and raw:
        return raw.encode("utf-8")
    path = next((spec.extra[key] for key in ("rclone_config_path", "rclone_config", "rclone_conf_path") if spec.extra.get(key)), provider_rclone_config_path)
    return read_rclone_conf(path, allow_env_default=allow_env_default)


def build_magpie_env(
    spec: JobSpec, *, in_dir: str | Path, out_dir: str | Path, ckpt_dir: str | Path,
    attempt: int = 1, deadline: int | float | str | None = None,
    rclone_config: str | Path | None = None, strip_magpie: bool = False,
    validate_names: bool = False,
) -> dict[str, str]:
    raw = spec.extra.get("env")
    env: dict[str, str] = {}
    if isinstance(raw, Mapping):
        for key, value in raw.items():
            name = str(key)
            if validate_names and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
                raise ValueError("Invalid environment variable name")
            if not (strip_magpie and name.startswith("MAGPIE_")):
                env[name] = str(value)
    env.update({
        "MAGPIE_IN": str(spec.extra.get("magpie_in") or in_dir),
        "MAGPIE_OUT": str(spec.extra.get("magpie_out") or out_dir),
        "MAGPIE_CKPT": str(spec.extra.get("magpie_ckpt") or ckpt_dir),
        "MAGPIE_JOB_ID": spec.job_id,
        "MAGPIE_ATTEMPT": str(attempt),
        "MAGPIE_DEADLINE": str(deadline) if deadline is not None else "",
    })
    if rclone_config is not None:
        env["RCLONE_CONFIG"] = str(rclone_config)
    return env


@dataclass(frozen=True)
class StagingSpec:
    code_bundle: bytes | None
    code_bundle_b64: str
    rclone_bytes: bytes | None
    rclone_conf_b64: str
    in_dir: str
    out_dir: str
    ckpt_dir: str
    code_dir: str
    env_vars: dict[str, str]

    @classmethod
    def from_job_spec(
        cls, spec: JobSpec, *, in_dir: str | Path, out_dir: str | Path,
        ckpt_dir: str | Path, code_dir: str | Path,
        attempt: int = 1, deadline: int | float | str | None = None,
        provider_rclone_config_path: str | Path | None = None,
        rclone_remote_path: str | Path | None = None,
        allow_env_default: bool = False, max_file_bytes: int | None = None,
        strict_max_size: bool = False, strip_magpie: bool = False,
        validate_names: bool = False,
    ) -> StagingSpec:
        bundle: bytes | None = None
        code_uri = (spec.code.uri or "").strip()
        if code_uri and not (spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle")):
            code_path = Path(code_uri).expanduser()
            if code_path.is_dir():
                extra = spec.code.extra
                options: dict[str, object] = {}
                if max_file_bytes is not None:
                    options["max_file_bytes"] = max_file_bytes
                for key in ("extra_packages", "include_paths", "exclude_dirs", "exclude_globs"):
                    value = extra.get(key)
                    if key == "extra_packages" and isinstance(value, Mapping):
                        options[key] = value
                    elif key != "extra_packages" and isinstance(value, (list, tuple)):
                        options["extra_exclude_dirs" if key == "exclude_dirs" else key] = list(value)
                bundle = pack_workspace_bundle(code_path, strict_max_size=strict_max_size, **options)
        rclone_bytes = resolve_rclone_conf_bytes(spec, provider_rclone_config_path, allow_env_default=allow_env_default)
        env_vars = build_magpie_env(
            spec, in_dir=in_dir, out_dir=out_dir, ckpt_dir=ckpt_dir,
            attempt=attempt, deadline=deadline,
            rclone_config=rclone_remote_path if rclone_bytes else None,
            strip_magpie=strip_magpie, validate_names=validate_names,
        )
        return cls(
            bundle, base64.b64encode(bundle).decode("ascii") if bundle is not None else "",
            rclone_bytes, base64.b64encode(rclone_bytes).decode("ascii") if rclone_bytes else "",
            env_vars["MAGPIE_IN"], env_vars["MAGPIE_OUT"], env_vars["MAGPIE_CKPT"],
            str(spec.extra.get("magpie_code_dir") or code_dir), env_vars,
        )


def safe_rel_output_path(raw: str) -> str | None:
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


def safe_extract_tar_gz(raw_bytes: bytes, dest_dir: Path, *, pull_globs: Sequence[str] | None = None) -> list[str]:
    dest = dest_dir.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile() or member.issym() or member.islnk():
                continue
            name = safe_rel_output_path(member.name.removeprefix("./"))
            if name is None:
                continue
            rel = PurePosixPath(name)
            if pull_globs and not any(fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel.name, pattern) for pattern in pull_globs):
                continue
            target = (dest / name).resolve()
            if not target.is_relative_to(dest):
                continue
            source = archive.extractfile(member)
            if source is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read())
                written.add(name)
    return sorted(written)
