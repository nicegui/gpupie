from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from gpupie.models import (
    AttemptState,
    AttemptStatus,
    Handle,
    JobSpec,
    Lease,
    ProviderCaps,
    QuotaState,
    Quote,
    Reject,
    RejectReason,
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)

DEFAULT_RUNS_ROOT = Path.home() / ".local" / "share" / "gpupie" / "runs"


class LocalProvider:
    name = "local"

    def __init__(
        self,
        runs_root: str | Path | None = None,
        pool_name: str = "local-default",
        vram_gb: int = 0,
        gpu: str = "none",
        max_slots: int = 2,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser() if runs_root else DEFAULT_RUNS_ROOT
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.pool_name = pool_name
        self.vram_gb = vram_gb
        self.gpu = gpu
        self.max_slots = max_slots
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._started_monotonic: dict[str, float] = {}
        self._log_handles: dict[str, object] = {}

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku="local-cpu",
                    pool=self.pool_name,
                    gpu=self.gpu,
                    vram_gb=self.vram_gb,
                    gpus=1,
                    max_runtime_minutes=1440,
                    units_per_hour=0.0,
                    setup_sec=0,
                    speed_factor=1.0,
                )
            ],
            supports_checkpoint=True,
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        if spec.resources.min_vram_gb > self.vram_gb:
            return Reject(
                provider=self.name,
                sku="local-cpu",
                pool=self.pool_name,
                reason=RejectReason.VRAM,
                detail=f"local vram {self.vram_gb}GB < {spec.resources.min_vram_gb}GB",
            )
        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        return Quote(
            provider=self.name,
            sku="local-cpu",
            pool=self.pool_name,
            est_cost_units=0.0,
            shadow_cost_usd=0.0,
            est_cash_usd=0.0,
            est_start_sec=0,
            est_run_sec=max(1, est_minutes * 60),
            score=0.0001 * max(1, est_minutes * 60),
            vram_gb=self.vram_gb,
            reasons=["local execution"],
        )

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        attempt_dir = self.runs_root / spec.job_id / f"attempt-{attempt}"
        in_dir = attempt_dir / "in"
        out_dir = attempt_dir / "out"
        ckpt_dir = attempt_dir / "ckpt"
        for directory in (in_dir, out_dir, ckpt_dir):
            directory.mkdir(parents=True, exist_ok=True)

        for data_ref in spec.inputs:
            src = Path(data_ref.uri).expanduser()
            if src.exists():
                dst = in_dir / data_ref.name
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)

        log_path = attempt_dir / "output.log"
        pid_path = attempt_dir / "pid"
        deadline_ts = int(time.time() + spec.max_minutes * 60)

        env = os.environ.copy()
        env.update(
            {
                "MAGPIE_IN": str(in_dir),
                "MAGPIE_OUT": str(out_dir),
                "MAGPIE_CKPT": str(ckpt_dir),
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
        )

        cwd = Path(spec.code.uri).expanduser()
        if not cwd.exists() or not cwd.is_dir():
            cwd = Path.cwd()

        log_file = log_path.open("wb")
        proc = subprocess.Popen(
            spec.entry,
            cwd=str(cwd),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        remote_id = f"local-{proc.pid}"
        pid_path.write_text(str(proc.pid), encoding="utf-8")

        self._procs[remote_id] = proc
        self._started_monotonic[remote_id] = time.monotonic()
        self._log_handles[remote_id] = log_file

        return Handle(
            provider=self.name,
            sku="local-cpu",
            pool=self.pool_name,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=remote_id,
            started_at=utc_now(),
            workdir=str(attempt_dir),
            extra={"pid": proc.pid, "log_path": str(log_path), "out_dir": str(out_dir)},
        )

    def poll(self, h: Handle) -> AttemptStatus:
        proc = self._procs.get(h.remote_id)
        started = self._started_monotonic.get(h.remote_id, time.monotonic())
        elapsed = max(0.0, time.monotonic() - started)

        if proc is None:
            pid = h.extra.get("pid")
            if isinstance(pid, int) and self._pid_alive(pid):
                return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed)
            return AttemptStatus(state=AttemptState.FAILED, exit_code=-1, elapsed_sec=elapsed, message="process handle lost")

        rc = proc.poll()
        if rc is None:
            return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed)

        self._close_log_handle(h.remote_id)
        if rc == 0:
            return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=elapsed)
        return AttemptStatus(state=AttemptState.FAILED, exit_code=rc, elapsed_sec=elapsed)

    def logs(self, h: Handle, tail: int = 200) -> str:
        log_path_str = h.extra.get("log_path")
        if not log_path_str:
            return ""
        log_path = Path(log_path_str)
        if not log_path.exists():
            return ""
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:]) if tail > 0 else "\n".join(lines)

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        out_dir_str = h.extra.get("out_dir")
        if not out_dir_str:
            return []
        src_dir = Path(out_dir_str)
        if not src_dir.exists():
            return []

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied: list[str] = []
        for item in sorted(src_dir.rglob("*")):
            if item.is_file():
                rel = item.relative_to(src_dir)
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if item.resolve() != target.resolve():
                    shutil.copy2(item, target)
                copied.append(str(rel))
        return copied

    def cancel(self, h: Handle) -> None:
        pid = h.extra.get("pid")
        proc = self._procs.get(h.remote_id)
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self._close_log_handle(h.remote_id)
        elif isinstance(pid, int) and self._pid_alive(pid):
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass

    def reap_orphans(self) -> list[str]:
        reaped: list[str] = []
        for pid_file in self.runs_root.glob("*/*/pid"):
            try:
                pid = int(pid_file.read_text(encoding="utf-8").strip())
            except ValueError:
                continue
            remote_id = f"local-{pid}"
            if remote_id in self._procs:
                continue
            if self._pid_alive(pid):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                    reaped.append(remote_id)
                except ProcessLookupError:
                    pass
        return reaped

    def reconcile_usage(self) -> list[UsageEvent]:
        return []

    def _close_log_handle(self, remote_id: str) -> None:
        handle = self._log_handles.pop(remote_id, None)
        if handle is not None and hasattr(handle, "close"):
            handle.close()

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
