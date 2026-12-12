from __future__ import annotations

import fnmatch
import hashlib
import io
import os
import tarfile
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

BUNDLE_CACHE_MAX_ENTRIES = 32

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


def _is_sensitive_env_filename(name: str) -> bool:
    lower = name.lower()
    if lower == ".env.example":
        return False
    return lower == ".env" or lower.startswith(".env.")


def _is_excluded_filename(name: str) -> bool:
    return _is_junk_filename(name) or _is_sensitive_env_filename(name)


def _normalize_arcname(raw: str) -> str:
    cleaned = str(raw).strip().strip("/")
    if not cleaned:
        raise WorkspaceBundleError("Bundle arcname must be non-empty")
    parts = Path(cleaned).parts
    if any(part in ("", ".", "..") for part in parts):
        raise WorkspaceBundleError(f"Unsafe bundle arcname: {raw}")
    return Path(*parts).as_posix()


@dataclass(frozen=True)
class BundleCacheStats:
    hits: int
    misses: int
    entries: int
    max_entries: int


_BUNDLE_CACHE_LOCK = threading.Lock()
_BUNDLE_CACHE: OrderedDict[str, bytes] = OrderedDict()
_BUNDLE_CACHE_HITS = 0
_BUNDLE_CACHE_MISSES = 0


def clear_bundle_cache() -> None:
    global _BUNDLE_CACHE_HITS, _BUNDLE_CACHE_MISSES
    with _BUNDLE_CACHE_LOCK:
        _BUNDLE_CACHE.clear()
        _BUNDLE_CACHE_HITS = 0
        _BUNDLE_CACHE_MISSES = 0


def get_bundle_cache_stats() -> BundleCacheStats:
    with _BUNDLE_CACHE_LOCK:
        return BundleCacheStats(
            hits=_BUNDLE_CACHE_HITS,
            misses=_BUNDLE_CACHE_MISSES,
            entries=len(_BUNDLE_CACHE),
            max_entries=BUNDLE_CACHE_MAX_ENTRIES,
        )


def _matches_exclude_globs(rel_posix: str, filename: str, globs: tuple[str, ...]) -> bool:
    for pattern in globs:
        if fnmatch.fnmatch(rel_posix, pattern) or fnmatch.fnmatch(filename, pattern):
            return True
    return False


def _collect_candidate_file(
    file_path: Path,
    arcname: str,
    *,
    max_file_bytes: int,
    strict_max_size: bool,
    added: set[str],
    collected: list[tuple[str, Path, int, int, int]],
) -> None:
    if arcname in added or file_path.is_symlink() or not file_path.is_file():
        return
    st = file_path.stat()
    if st.st_size > max_file_bytes:
        if strict_max_size:
            raise WorkspaceBundleError(
                f"Code bundle file '{arcname}' ({st.st_size} bytes) exceeds max {max_file_bytes} bytes"
            )
        return
    collected.append((arcname, file_path, st.st_size, st.st_mtime_ns, st.st_mode))
    added.add(arcname)


def _compute_bundle_cache_key(
    *,
    root_path: Path,
    max_file_bytes: int,
    strict_max_size: bool,
    effective_exclude_dirs: set[str],
    exclude_suffixes: frozenset[str],
    normalized_globs: tuple[str, ...],
    normalized_includes: tuple[str, ...],
    collected: list[tuple[str, Path, int, int, int]],
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"root={root_path}\n".encode("utf-8"))
    hasher.update(f"max={max_file_bytes};strict={int(strict_max_size)}\n".encode("utf-8"))
    hasher.update(f"edirs={sorted(effective_exclude_dirs)}\n".encode("utf-8"))
    hasher.update(f"esuf={sorted(exclude_suffixes)}\n".encode("utf-8"))
    hasher.update(f"eglobs={list(normalized_globs)}\n".encode("utf-8"))
    hasher.update(f"inc={list(normalized_includes)}\n".encode("utf-8"))
    for arcname, file_path, size, mtime_ns, mode in collected:
        content_digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
        hasher.update(f"{arcname}\0{size}\0{mtime_ns}\0{mode}\0{content_digest}\n".encode("utf-8"))
    return hasher.hexdigest()


def pack_workspace_bundle(
    root: str | Path,
    *,
    max_file_bytes: int = 512 * 1024,
    exclude_dirs: frozenset[str] = DEFAULT_EXCLUDE_DIR_NAMES,
    exclude_suffixes: frozenset[str] = DEFAULT_EXCLUDE_FILE_SUFFIXES,
    extra_packages: Mapping[str, str | Path] | None = None,
    include_paths: Sequence[str] | None = None,
    extra_exclude_dirs: Sequence[str] | None = None,
    exclude_globs: Sequence[str] | None = None,
    strict_max_size: bool = False,
    use_cache: bool = True,
) -> bytes:
    global _BUNDLE_CACHE_HITS, _BUNDLE_CACHE_MISSES

    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise WorkspaceBundleError(f"Code root does not exist: {root_path}")

    effective_exclude_dirs = set(exclude_dirs)
    if extra_exclude_dirs:
        effective_exclude_dirs.update(str(d).strip() for d in extra_exclude_dirs if str(d).strip())
    normalized_globs = tuple(sorted(str(g).strip() for g in (exclude_globs or ()) if str(g).strip()))
    normalized_includes = tuple(str(p).strip() for p in (include_paths or ()) if str(p).strip())

    added: set[str] = set()
    collected: list[tuple[str, Path, int, int, int]] = []

    if root_path.is_file():
        _collect_candidate_file(
            root_path,
            root_path.name,
            max_file_bytes=max_file_bytes,
            strict_max_size=strict_max_size,
            added=added,
            collected=collected,
        )
    else:
        for dirpath, dirnames, filenames in os.walk(root_path):
            dirnames[:] = sorted(
                d for d in dirnames if d not in effective_exclude_dirs and not d.endswith(".egg-info")
            )
            current_dir = Path(dirpath)
            for filename in sorted(filenames):
                if _is_excluded_filename(filename):
                    continue
                file_path = current_dir / filename
                if file_path.is_symlink():
                    continue
                if file_path.suffix.lower() in exclude_suffixes:
                    continue
                rel = file_path.relative_to(root_path).as_posix()
                if normalized_globs and _matches_exclude_globs(rel, filename, normalized_globs):
                    continue
                _collect_candidate_file(
                    file_path,
                    rel,
                    max_file_bytes=max_file_bytes,
                    strict_max_size=strict_max_size,
                    added=added,
                    collected=collected,
                )

        for inc_str in normalized_includes:
            candidate = (root_path / inc_str).resolve()
            try:
                rel_inc = candidate.relative_to(root_path).as_posix()
            except ValueError:
                continue
            if not candidate.exists() or candidate.is_symlink():
                continue
            if candidate.is_file():
                if _is_excluded_filename(candidate.name):
                    continue
                _collect_candidate_file(
                    candidate,
                    rel_inc,
                    max_file_bytes=max_file_bytes,
                    strict_max_size=strict_max_size,
                    added=added,
                    collected=collected,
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
                        if _is_excluded_filename(filename):
                            continue
                        file_path = current_dir / filename
                        if file_path.is_symlink():
                            continue
                        if file_path.suffix.lower() in exclude_suffixes:
                            continue
                        rel = file_path.relative_to(root_path).as_posix()
                        if normalized_globs and _matches_exclude_globs(rel, filename, normalized_globs):
                            continue
                        _collect_candidate_file(
                            file_path,
                            rel,
                            max_file_bytes=max_file_bytes,
                            strict_max_size=strict_max_size,
                            added=added,
                            collected=collected,
                        )

    for raw_arc, raw_pkg_dir in sorted((extra_packages or {}).items(), key=lambda kv: str(kv[0])):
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
                if _is_excluded_filename(filename):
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
                arcname = f"{arc_prefix}/{rel}"
                if (
                    normalized_globs
                    and suffix not in EXTRA_PACKAGE_PRESERVED_SUFFIXES
                    and _matches_exclude_globs(arcname, filename, normalized_globs)
                ):
                    continue
                _collect_candidate_file(
                    file_path,
                    arcname,
                    max_file_bytes=max_file_bytes,
                    strict_max_size=False,
                    added=added,
                    collected=collected,
                )

    cache_key: str | None = None
    if use_cache:
        cache_key = _compute_bundle_cache_key(
            root_path=root_path,
            max_file_bytes=max_file_bytes,
            strict_max_size=strict_max_size,
            effective_exclude_dirs=effective_exclude_dirs,
            exclude_suffixes=exclude_suffixes,
            normalized_globs=normalized_globs,
            normalized_includes=normalized_includes,
            collected=collected,
        )
        with _BUNDLE_CACHE_LOCK:
            cached = _BUNDLE_CACHE.get(cache_key)
            if cached is not None:
                _BUNDLE_CACHE.move_to_end(cache_key)
                _BUNDLE_CACHE_HITS += 1
                return cached
            _BUNDLE_CACHE_MISSES += 1

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arcname, file_path, _, _, _ in collected:
            tf.add(file_path, arcname=arcname, recursive=False)
    data = buf.getvalue()

    if use_cache and cache_key is not None:
        with _BUNDLE_CACHE_LOCK:
            _BUNDLE_CACHE[cache_key] = data
            _BUNDLE_CACHE.move_to_end(cache_key)
            while len(_BUNDLE_CACHE) > BUNDLE_CACHE_MAX_ENTRIES:
                _BUNDLE_CACHE.popitem(last=False)

    return data
