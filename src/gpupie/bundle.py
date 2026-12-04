from __future__ import annotations

import io
import os
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

DEFAULT_EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
    }
)

EXTRA_PACKAGE_EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)

DEFAULT_EXCLUDE_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".parquet",
        ".pt",
        ".pth",
        ".ckpt",
        ".safetensors",
        ".onnx",
        ".bin",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".xz",
        ".zst",
        ".mp4",
        ".mov",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".npz",
        ".npy",
        ".so",
        ".dylib",
        ".pyc",
        ".pyo",
    }
)

EXTRA_PACKAGE_PRESERVED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".yaml",
        ".yml",
        ".json",
        ".csv",
        ".sql",
    }
)


class WorkspaceBundleError(ValueError):
    pass


def _is_junk_filename(name: str) -> bool:
    return name == ".DS_Store" or name.startswith("._")


def _normalize_arcname(raw: str) -> str:
    cleaned = str(raw).strip().strip("/")
    if not cleaned:
        raise WorkspaceBundleError("Bundle arcname must be non-empty")
    parts = Path(cleaned).parts
    if any(part in ("", ".", "..") for part in parts):
        raise WorkspaceBundleError(f"Unsafe bundle arcname: {raw}")
    return Path(*parts).as_posix()


def _add_file_if_allowed(
    tf: tarfile.TarFile,
    file_path: Path,
    arcname: str,
    *,
    max_file_bytes: int,
    strict_max_size: bool,
    added: set[str],
) -> None:
    if arcname in added or file_path.is_symlink() or not file_path.is_file():
        return
    size = file_path.stat().st_size
    if size > max_file_bytes:
        if strict_max_size:
            raise WorkspaceBundleError(
                f"Code bundle file '{arcname}' ({size} bytes) exceeds max {max_file_bytes} bytes"
            )
        return
    tf.add(file_path, arcname=arcname, recursive=False)
    added.add(arcname)


def pack_workspace_bundle(
    root: str | Path,
    *,
    max_file_bytes: int = 512 * 1024,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIR_NAMES,
    exclude_suffixes: frozenset[str] = DEFAULT_EXCLUDE_FILE_SUFFIXES,
    extra_packages: Mapping[str, str | Path] | None = None,
    include_paths: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
    strict_max_size: bool = False,
) -> bytes:
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise WorkspaceBundleError(f"Code root does not exist: {root_path}")

    effective_exclude_dirs = set(exclude_dirs)
    if extra_exclude_dirs:
        effective_exclude_dirs.update(str(d).strip() for d in extra_exclude_dirs if str(d).strip())

    buf = io.BytesIO()
    added: set[str] = set()

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        if root_path.is_file():
            _add_file_if_allowed(
                tf,
                root_path,
                root_path.name,
                max_file_bytes=max_file_bytes,
                strict_max_size=strict_max_size,
                added=added,
            )
        else:
            for dirpath, dirnames, filenames in os.walk(root_path):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in effective_exclude_dirs and not d.endswith(".egg-info")
                )
                current_dir = Path(dirpath)
                for filename in sorted(filenames):
                    if _is_junk_filename(filename):
                        continue
                    file_path = current_dir / filename
                    if file_path.is_symlink():
                        continue
                    if file_path.suffix.lower() in exclude_suffixes:
                        continue
                    rel = file_path.relative_to(root_path).as_posix()
                    _add_file_if_allowed(
                        tf,
                        file_path,
                        rel,
                        max_file_bytes=max_file_bytes,
                        strict_max_size=strict_max_size,
                        added=added,
                    )

            for raw_inc in include_paths or ():
                inc_str = str(raw_inc).strip()
                if not inc_str:
                    continue
                candidate = (root_path / inc_str).resolve()
                try:
                    rel_inc = candidate.relative_to(root_path).as_posix()
                except ValueError:
                    continue
                if not candidate.exists() or candidate.is_symlink():
                    continue
                if candidate.is_file():
                    if _is_junk_filename(candidate.name):
                        continue
                    _add_file_if_allowed(
                        tf,
                        candidate,
                        rel_inc,
                        max_file_bytes=max_file_bytes,
                        strict_max_size=strict_max_size,
                        added=added,
                    )
                elif candidate.is_dir():
                    for dirpath, dirnames, filenames in os.walk(candidate):
                        dirnames[:] = sorted(
                            d
                            for d in dirnames
                            if d not in EXTRA_PACKAGE_EXCLUDE_DIR_NAMES and not d.endswith(".egg-info")
                        )
                        current_dir = Path(dirpath)
                        for filename in sorted(filenames):
                            if _is_junk_filename(filename):
                                continue
                            file_path = current_dir / filename
                            if file_path.is_symlink():
                                continue
                            if file_path.suffix.lower() in exclude_suffixes:
                                continue
                            rel = file_path.relative_to(root_path).as_posix()
                            _add_file_if_allowed(
                                tf,
                                file_path,
                                rel,
                                max_file_bytes=max_file_bytes,
                                strict_max_size=strict_max_size,
                                added=added,
                            )

        for raw_arc, raw_pkg_dir in (extra_packages or {}).items():
            arc_prefix = _normalize_arcname(raw_arc)
            pkg_path = Path(raw_pkg_dir).expanduser().resolve()
            if not pkg_path.exists() or not pkg_path.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(pkg_path):
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d not in EXTRA_PACKAGE_EXCLUDE_DIR_NAMES and not d.endswith(".egg-info")
                )
                current_dir = Path(dirpath)
                for filename in sorted(filenames):
                    if _is_junk_filename(filename):
                        continue
                    file_path = current_dir / filename
                    if file_path.is_symlink():
                        continue
                    suffix = file_path.suffix.lower()
                    if suffix in {".pyc", ".pyo"}:
                        continue
                    if suffix in exclude_suffixes and suffix not in EXTRA_PACKAGE_PRESERVED_SUFFIXES:
                        continue
                    rel = file_path.relative_to(pkg_path).as_posix()
                    _add_file_if_allowed(
                        tf,
                        file_path,
                        f"{arc_prefix}/{rel}",
                        max_file_bytes=max_file_bytes,
                        strict_max_size=False,
                        added=added,
                    )

    return buf.getvalue()
