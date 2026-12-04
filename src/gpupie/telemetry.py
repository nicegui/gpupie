from __future__ import annotations

import json
import math
import os
import shlex
import shutil
import subprocess
import threading
from collections.abc import Mapping
from typing import Any

TELEMETRY_KEYS: tuple[str, ...] = ("gpu_util_avg", "vram_peak_gb", "cpu_util_avg")
NVIDIA_SMI_CMD: tuple[str, ...] = (
    "nvidia-smi",
    "--query-gpu=utilization.gpu,memory.used",
    "--format=csv,noheader,nounits",
)


def parse_nvidia_smi_csv(output: str) -> tuple[float, float] | None:
    if not output or not output.strip():
        return None
    utils: list[float] = []
    mems_mib: list[float] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line or "," not in line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            util = float(parts[0])
            mem_mib = float(parts[1])
        except ValueError:
            continue
        if not (math.isfinite(util) and math.isfinite(mem_mib)):
            continue
        if util < 0.0 or mem_mib < 0.0:
            continue
        utils.append(min(100.0, util))
        mems_mib.append(mem_mib)
    if not utils:
        return None
    avg_util = round(sum(utils) / len(utils), 2)
    peak_vram_gb = round(max(mems_mib) / 1024.0, 3)
    return avg_util, peak_vram_gb


def sample_nvidia_smi(timeout_sec: float = 2.0) -> tuple[float, float] | None:
    try:
        if not shutil.which("nvidia-smi"):
            return None
        proc = subprocess.run(
            NVIDIA_SMI_CMD,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return parse_nvidia_smi_csv(proc.stdout)
    except Exception:
        return None


def sample_cpu_util_pct() -> float | None:
    try:
        load_1m = os.getloadavg()[0]
        cpus = max(1, os.cpu_count() or 1)
        pct = (load_1m / cpus) * 100.0
        if not math.isfinite(pct):
            return None
        return round(min(100.0, max(0.0, pct)), 2)
    except (OSError, AttributeError, ValueError):
        return None


def sanitize_telemetry(raw: Any) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    cleaned: dict[str, float] = {}
    for key in TELEMETRY_KEYS:
        val = raw.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        fval = float(val)
        if not math.isfinite(fval) or fval < 0.0:
            continue
        cleaned[key] = round(fval, 4)
    return cleaned


def parse_colab_telemetry(raw: Any) -> dict[str, float]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            raw = json.loads(text)
        except json.JSONDecodeError:
            return {}
    return sanitize_telemetry(raw)


class TelemetrySampler:
    def __init__(
        self,
        *,
        interval_sec: float = 5.0,
        initial_delay_sec: float = 0.2,
    ) -> None:
        self.interval_sec = max(0.05, float(interval_sec))
        self.initial_delay_sec = max(0.0, float(initial_delay_sec))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._gpu_utils: list[float] = []
        self._vram_peaks_gb: list[float] = []
        self._cpu_utils: list[float] = []

    def start(self) -> TelemetrySampler:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run,
                daemon=True,
                name="gpupie-telemetry-sampler",
            )
            self._thread.start()
        return self

    def _sample_once(self) -> None:
        gpu_sample = sample_nvidia_smi()
        cpu_sample = sample_cpu_util_pct()
        with self._lock:
            if gpu_sample is not None:
                self._gpu_utils.append(gpu_sample[0])
                self._vram_peaks_gb.append(gpu_sample[1])
            if cpu_sample is not None:
                self._cpu_utils.append(cpu_sample)

    def _run(self) -> None:
        try:
            if self.initial_delay_sec > 0.0 and self._stop_event.wait(self.initial_delay_sec):
                return
            while not self._stop_event.is_set():
                self._sample_once()
                if self._stop_event.wait(self.interval_sec):
                    break
        except Exception:
            return

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            result: dict[str, float] = {}
            if self._gpu_utils:
                result["gpu_util_avg"] = round(sum(self._gpu_utils) / len(self._gpu_utils), 2)
            if self._vram_peaks_gb:
                result["vram_peak_gb"] = round(max(self._vram_peaks_gb), 3)
            if self._cpu_utils:
                result["cpu_util_avg"] = round(sum(self._cpu_utils) / len(self._cpu_utils), 2)
            return result

    def stop(self) -> dict[str, float]:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            needs_cpu = not self._cpu_utils
        if needs_cpu:
            cpu_sample = sample_cpu_util_pct()
            if cpu_sample is not None:
                with self._lock:
                    if not self._cpu_utils:
                        self._cpu_utils.append(cpu_sample)
        return self.snapshot()


COLAB_TELEMETRY_SNIPPET = (
    "import json,math,os,shutil,signal,subprocess,sys,threading\n"
    "out_path=sys.argv[1]\n"
    "interval=max(0.1,float(sys.argv[2])) if len(sys.argv)>2 else 5.0\n"
    "stop=threading.Event()\n"
    "def _h(*_): stop.set()\n"
    "signal.signal(signal.SIGTERM,_h)\n"
    "signal.signal(signal.SIGINT,_h)\n"
    "gu,vp,cu=[],[],[]\n"
    "has_smi=bool(shutil.which('nvidia-smi'))\n"
    "def _sample():\n"
    "    if has_smi:\n"
    "        try:\n"
    "            p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2.0,check=False)\n"
    "            if p.returncode==0:\n"
    "                us,ms=[],[]\n"
    "                for ln in p.stdout.splitlines():\n"
    "                    ps=[x.strip() for x in ln.split(',')]\n"
    "                    if len(ps)>=2:\n"
    "                        try:\n"
    "                            u,m=float(ps[0]),float(ps[1])\n"
    "                            if math.isfinite(u) and math.isfinite(m) and u>=0 and m>=0:\n"
    "                                us.append(min(100.0,u)); ms.append(m)\n"
    "                        except ValueError: pass\n"
    "                if us:\n"
    "                    gu.append(sum(us)/len(us)); vp.append(max(ms)/1024.0)\n"
    "        except Exception: pass\n"
    "    try:\n"
    "        c=(os.getloadavg()[0]/max(1,os.cpu_count() or 1))*100.0\n"
    "        if math.isfinite(c): cu.append(min(100.0,max(0.0,c)))\n"
    "    except Exception: pass\n"
    "def _flush():\n"
    "    d={}\n"
    "    if gu: d['gpu_util_avg']=round(sum(gu)/len(gu),2)\n"
    "    if vp: d['vram_peak_gb']=round(max(vp),3)\n"
    "    if cu: d['cpu_util_avg']=round(sum(cu)/len(cu),2)\n"
    "    if not d: return\n"
    "    tmp=out_path+'.tmp'\n"
    "    try:\n"
    "        with open(tmp,'w',encoding='utf-8') as f: json.dump(d,f)\n"
    "        os.replace(tmp,out_path)\n"
    "    except Exception: pass\n"
    "try:\n"
    "    if not stop.wait(0.2):\n"
    "        while not stop.is_set():\n"
    "            _sample(); _flush()\n"
    "            if stop.wait(interval): break\n"
    "    if not cu: _sample()\n"
    "finally:\n"
    "    _flush()\n"
)


def build_colab_telemetry_wrapper(
    inner_cmd: str,
    telemetry_path: str,
    log_path: str,
    rc_path: str,
    *,
    cleanup_path: str | None = None,
    interval_sec: float = 5.0,
) -> str:
    sampler_cmd = (
        f"python3 -c {shlex.quote(COLAB_TELEMETRY_SNIPPET)} "
        f"{shlex.quote(telemetry_path)} {interval_sec:.2f} >/dev/null 2>&1 & _gpupie_tpid=$!"
    )
    stop_sampler = "kill $_gpupie_tpid 2>/dev/null || true; wait $_gpupie_tpid 2>/dev/null || true"
    if cleanup_path:
        q_clean = shlex.quote(cleanup_path)
        return (
            f"trap 'kill $_gpupie_tpid 2>/dev/null || true; rm -f {q_clean}' EXIT INT TERM; "
            f"{sampler_cmd}; "
            f"{inner_cmd} > {shlex.quote(log_path)} 2>&1; "
            f"rc=$?; {stop_sampler}; rm -f {q_clean}; echo $rc > {shlex.quote(rc_path)}"
        )
    return (
        f"trap 'kill $_gpupie_tpid 2>/dev/null || true' EXIT INT TERM; "
        f"{sampler_cmd}; "
        f"{inner_cmd} > {shlex.quote(log_path)} 2>&1; "
        f"rc=$?; {stop_sampler}; echo $rc > {shlex.quote(rc_path)}"
    )
