from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


@runtime_checkable
class CommandRunner(Protocol):
    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    def __init__(
        self,
        *,
        merge_os_env: bool = True,
        timeout_label: str = "command",
        on_not_found: Callable[[FileNotFoundError], CommandResult] | None = None,
        on_timeout: Callable[[subprocess.TimeoutExpired], CommandResult] | None = None,
    ) -> None:
        self.merge_os_env = merge_os_env
        self.timeout_label = timeout_label
        self.on_not_found = on_not_found
        self.on_timeout = on_timeout

    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        merged_env = {**os.environ, **(env or {})} if self.merge_os_env else (dict(env) if env is not None else None)
        try:
            proc = subprocess.run(
                list(args), env=merged_env, input=input_text,
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True, text=True, timeout=timeout_sec,
            )
            return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")
        except FileNotFoundError as exc:
            if self.on_not_found is not None:
                return self.on_not_found(exc)
            return CommandResult(127, stderr=f"CLI not found: {exc}")
        except subprocess.TimeoutExpired as exc:
            if self.on_timeout is not None:
                return self.on_timeout(exc)
            stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CommandResult(124, stdout, stderr or f"{self.timeout_label} command timed out")
