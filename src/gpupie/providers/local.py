from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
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
from gpupie.router import gpu_matches
from gpupie.telemetry import TelemetrySampler

DEFAULT_RUNS_ROOT = Path.home() / ".local" / "share" / "gpupie" / "runs"


@dataclass(frozen=True)
class LocalHardwareInfo:
    cpu_cores: float
    mem_gb: float
    mps_available: bool
    mps_vram_gb: int


def _detect_total_mem_gb() -> float:
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if proc.returncode == 0:
                raw = proc.stdout.strip()
                if raw.isdigit():
                    return round(int(raw) / (1024**3), 2)
        except (OSError, subprocess.SubprocessError):
            pass

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                return round((page_size * phys_pages) / (1024**3), 2)
        except (OSError, ValueError):
            pass

    return 0.0


def detect_local_hardware() -> LocalHardwareInfo:
    cpu_cores = float(os.cpu_count() or 1)
    mem_gb = _detect_total_mem_gb()
    mps_available = platform.system() == "Darwin" and platform.machine().lower() in ("arm64", "aarch64")
    mps_vram_gb = max(1, int(mem_gb * 0.75)) if mps_available and mem_gb > 0 else 0
    return LocalHardwareInfo(
        cpu_cores=cpu_cores,
        mem_gb=mem_gb,
        mps_available=mps_available,
        mps_vram_gb=mps_vram_gb,
    )


def _stage_input(src: Path, dst: Path, *, copy_inputs: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
    elif dst.is_dir():
        shutil.rmtree(dst)

    if copy_inputs:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        return

    src_resolved = src.resolve()
    if src.is_dir():
        try:
            os.symlink(src_resolved, dst, target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        return

    try:
        os.link(src_resolved, dst)
    except OSError:
        try:
            os.symlink(src_resolved, dst)
        except OSError:
            shutil.copy2(src, dst)


class LocalProvider:
    name = "local"

    def __init__(
        self,
        runs_root: str | Path | None = None,
        pool_name: str = "local-default",
        vram_gb: int | None = None,
        gpu: str | None = None,
        max_slots: int = 2,
        auto_detect: bool | None = None,
        cpu_cores: float | None = None,
        mem_gb: float | None = None,
        mps_vram_gb: int | None = None,
    ) -> None:
        self.runs_root = Path(runs_root).expanduser() if runs_root else DEFAULT_RUNS_ROOT
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self.pool_name = pool_name
        self.max_slots = max_slots

        explicit_hw_override = gpu is not None or vram_gb is not None
        should_auto_detect = (not explicit_hw_override) if auto_detect is None else auto_detect
        self.auto_detect = should_auto_detect

        if should_auto_detect:
            hw = detect_local_hardware()
            self.gpu = gpu if gpu is not None else "none"
            self.vram_gb = vram_gb if vram_gb is not None else 0
            self.cpu_cores = cpu_cores if cpu_cores is not None else hw.cpu_cores
            self.mem_gb = mem_gb if mem_gb is not None else hw.mem_gb
            self.mps_available = hw.mps_available
            if mps_vram_gb is not None:
                self.mps_vram_gb = mps_vram_gb
            elif self.mps_available and self.mem_gb > 0:
                self.mps_vram_gb = max(1, int(self.mem_gb * 0.75))
            else:
                self.mps_vram_gb = 0
        else:
            self.gpu = gpu if gpu is not None else "none"
            self.vram_gb = vram_gb if vram_gb is not None else 0
            self.cpu_cores = cpu_cores if cpu_cores is not None else 0.0
            self.mem_gb = mem_gb if mem_gb is not None else 0.0
            self.mps_available = False
            self.mps_vram_gb = 0

        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._started_monotonic: dict[str, float] = {}
        self._log_handles: dict[str, object] = {}
        self._samplers: dict[str, TelemetrySampler] = {}
        self._telemetry: dict[str, dict[str, float]] = {}

    def _build_skus(self) -> list[SkuSpec]:
        skus = [
            SkuSpec(
                sku="local-cpu",
                pool=self.pool_name,
                gpu=self.gpu,
                vram_gb=self.vram_gb,
                gpus=1,
                cpu_cores=self.cpu_cores,
                mem_gb=self.mem_gb,
                max_runtime_minutes=1440,
                units_per_hour=0.0,
                setup_sec=0,
                speed_factor=1.0,
            )
        ]
        if self.mps_available and self.mps_vram_gb > 0:
            skus.append(
                SkuSpec(
                    sku="local-mps",
                    pool=self.pool_name,
                    gpu="mps",
                    vram_gb=self.mps_vram_gb,
                    gpus=1,
                    cpu_cores=self.cpu_cores,
                    mem_gb=self.mem_gb,
                    max_runtime_minutes=1440,
                    units_per_hour=0.0,
                    setup_sec=0,
                    speed_factor=1.0,
                )
            )
        return skus

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=self._build_skus(),
            supports_checkpoint=True,
        )

    def _evaluate_local_sku(self, sku: SkuSpec, spec: JobSpec) -> Quote | Reject:
        if not gpu_matches(spec.resources.gpu, sku.gpu):
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested gpu={spec.resources.gpu}, sku has {sku.gpu}",
            )
        if sku.gpus < spec.resources.gpus:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.UNSUPPORTED,
                detail=f"requested {spec.resources.gpus} GPUs, sku has {sku.gpus}",
            )
        if spec.resources.min_vram_gb > sku.vram_gb:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.VRAM,
                detail=f"local vram {sku.vram_gb}GB < {spec.resources.min_vram_gb}GB",
            )
        if sku.cpu_cores > 0 and spec.resources.cpu > sku.cpu_cores:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_CPU,
                detail=f"sku cpu_cores {sku.cpu_cores} < requested cpu {spec.resources.cpu}",
            )
        if sku.mem_gb > 0 and spec.resources.mem_gb > sku.mem_gb:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.INSUFFICIENT_MEM,
                detail=f"sku mem_gb {sku.mem_gb}GB < requested mem_gb {spec.resources.mem_gb}GB",
            )

        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        return Quote(
            provider=self.name,
            sku=sku.sku,
            pool=sku.pool,
            est_cost_units=0.0,
            shadow_cost_usd=0.0,
            est_cash_usd=0.0,
            est_start_sec=0,
            est_run_sec=max(1, est_minutes * 60),
            score=0.0001 * max(1, est_minutes * 60),
            vram_gb=sku.vram_gb,
            reasons=["local execution"],
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        skus = self._build_skus()
        prefer_mps = spec.resources.gpu == "mps" or spec.resources.min_vram_gb > 0
        ordered = sorted(skus, key=lambda s: (0 if (prefer_mps and s.sku == "local-mps") or (not prefer_mps and s.sku == "local-cpu") else 1))

        first_reject: Reject | None = None
        for sku in ordered:
            outcome = self._evaluate_local_sku(sku, spec)
            if isinstance(outcome, Quote):
                return outcome
            if first_reject is None:
                first_reject = outcome

        assert first_reject is not None
        return first_reject

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        attempt_dir = self.runs_root / spec.job_id / f"attempt-{attempt}"
        in_dir = attempt_dir / "in"
        out_dir = attempt_dir / "out"
        ckpt_dir = attempt_dir / "ckpt"
        for directory in (in_dir, out_dir, ckpt_dir):
            directory.mkdir(parents=True, exist_ok=True)

        copy_inputs = spec.extra.get("copy_inputs") is True
        for data_ref in spec.inputs:
            src = Path(data_ref.uri).expanduser()
            if src.exists():
                dst = in_dir / data_ref.name
                _stage_input(src, dst, copy_inputs=copy_inputs)

        log_path = attempt_dir / "output.log"
        pid_path = attempt_dir / "pid"
        deadline_ts = int(time.time() + spec.max_minutes * 60)

        env = os.environ.copy()
        extra_env = spec.extra.get("env")
        if isinstance(extra_env, Mapping):
            for key, value in extra_env.items():
                if isinstance(key, str) and isinstance(value, str) and not key.startswith("MAGPIE_"):
                    env[key] = value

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
        try:
            self._samplers[remote_id] = TelemetrySampler().start()
        except Exception:
            pass

        default_sku = (
            "local-mps"
            if (self.mps_available and self.mps_vram_gb > 0 and (spec.resources.gpu == "mps" or spec.resources.min_vram_gb > 0))
            else "local-cpu"
        )
        selected_sku = str(spec.extra.get("_sku", default_sku))

        return Handle(
            provider=self.name,
            sku=selected_sku,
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
            telemetry = self._stop_sampler(h.remote_id)
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=-1,
                elapsed_sec=elapsed,
                message="process handle lost",
                telemetry=telemetry,
            )

        rc = proc.poll()
        if rc is None:
            return AttemptStatus(state=AttemptState.RUNNING, elapsed_sec=elapsed)

        self._close_log_handle(h.remote_id)
        telemetry = self._stop_sampler(h.remote_id)
        if rc == 0:
            return AttemptStatus(state=AttemptState.SUCCEEDED, exit_code=0, elapsed_sec=elapsed, telemetry=telemetry)
        return AttemptStatus(state=AttemptState.FAILED, exit_code=rc, elapsed_sec=elapsed, telemetry=telemetry)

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
        self._stop_sampler(h.remote_id)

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

    def _stop_sampler(self, remote_id: str) -> dict[str, float]:
        sampler = self._samplers.pop(remote_id, None)
        if sampler is not None:
            try:
                data = sampler.stop()
            except Exception:
                data = {}
            self._telemetry[remote_id] = data
            return dict(data)
        return dict(self._telemetry.get(remote_id, {}))

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
