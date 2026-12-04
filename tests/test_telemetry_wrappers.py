from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from gpupie.models import AttemptState, CodeRef, Handle, JobSpec
from gpupie.providers.colab import ColabProvider
from gpupie.providers.local import LocalProvider
from gpupie.providers.modal import (
    ModalLaunchRequest,
    ModalPollResult,
    ModalProvider,
    modal_container_entry,
    pack_code_bundle,
)
from gpupie.telemetry import (
    TelemetrySampler,
    build_colab_telemetry_wrapper,
    parse_colab_telemetry,
    parse_nvidia_smi_csv,
    sanitize_telemetry,
)


def _install_fake_nvidia_smi(bin_dir: Path, stdout_lines: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / "nvidia-smi"
    script.write_text(
        f"#!/bin/sh\ncat <<'EOF'\n{stdout_lines}\nEOF\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_parse_nvidia_smi_csv_single_multi_and_malformed() -> None:
    assert parse_nvidia_smi_csv("75, 12288\n") == (75.0, 12.0)
    assert parse_nvidia_smi_csv("80, 4096\n40, 16384\n") == (60.0, 16.0)
    assert parse_nvidia_smi_csv("100, 2048\n[N/A], [N/A]\nbad line\n50, 8192\n") == (75.0, 8.0)
    assert parse_nvidia_smi_csv("") is None
    assert parse_nvidia_smi_csv("   \n\n") is None
    assert parse_nvidia_smi_csv("not-a-number, 1024\n") is None
    assert parse_nvidia_smi_csv("-5, 1024\n") is None
    assert parse_nvidia_smi_csv("nan, 1024\ninf, 2048\n") is None


def test_sanitize_and_parse_colab_telemetry() -> None:
    assert sanitize_telemetry({"gpu_util_avg": 72.5, "vram_peak_gb": 14.2, "cpu_util_avg": 33.1, "extra": 99}) == {
        "gpu_util_avg": 72.5,
        "vram_peak_gb": 14.2,
        "cpu_util_avg": 33.1,
    }
    assert sanitize_telemetry({"gpu_util_avg": True, "vram_peak_gb": -1.0, "cpu_util_avg": float("nan")}) == {}
    assert parse_colab_telemetry('{"gpu_util_avg": 50.0, "vram_peak_gb": 8.5}') == {
        "gpu_util_avg": 50.0,
        "vram_peak_gb": 8.5,
    }
    assert parse_colab_telemetry("{bad json") == {}
    assert parse_colab_telemetry(None) == {}


def test_telemetry_sampler_with_and_without_nvidia_smi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_bin = tmp_path / "fake_bin"
    _install_fake_nvidia_smi(fake_bin, "82, 10240\n62, 20480")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    sampler = TelemetrySampler(interval_sec=0.1, initial_delay_sec=0.05).start()
    time.sleep(0.2)
    data = sampler.stop()
    assert data["gpu_util_avg"] == pytest.approx(72.0)
    assert data["vram_peak_gb"] == pytest.approx(20.0)
    assert 0.0 <= data["cpu_util_avg"] <= 100.0

    monkeypatch.setattr("gpupie.telemetry.shutil.which", lambda _: None)
    cpu_only = TelemetrySampler(interval_sec=0.1, initial_delay_sec=0.05).start()
    time.sleep(0.1)
    cpu_data = cpu_only.stop()
    assert "gpu_util_avg" not in cpu_data
    assert "vram_peak_gb" not in cpu_data
    assert 0.0 <= cpu_data["cpu_util_avg"] <= 100.0


def test_local_provider_populates_telemetry_on_short_job(tmp_path: Path) -> None:
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    provider = LocalProvider(runs_root=tmp_path / "runs")
    spec = JobSpec(
        job_id="job-local-tel",
        code=CodeRef(uri=str(code_dir)),
        entry=[sys.executable, "-c", "import time; time.sleep(0.25); print('done')"],
    )
    handle = provider.launch(spec)

    deadline = time.monotonic() + 10.0
    status = provider.poll(handle)
    while status.state == AttemptState.RUNNING and time.monotonic() < deadline:
        time.sleep(0.05)
        status = provider.poll(handle)

    assert status.state == AttemptState.SUCCEEDED
    assert status.exit_code == 0
    assert "cpu_util_avg" in status.telemetry
    assert 0.0 <= status.telemetry["cpu_util_avg"] <= 100.0


def test_modal_container_entry_standalone_with_and_without_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    code_dir = tmp_path / "modal_code"
    code_dir.mkdir()
    (code_dir / "job.py").write_text("import time\ntime.sleep(0.25)\nprint('modal ok')\n", encoding="utf-8")
    bundle = pack_code_bundle(code_dir)

    standalone_entry = types.FunctionType(
        modal_container_entry.__code__,
        {"__builtins__": __builtins__},
        name="gpupie_modal_entry",
        argdefs=modal_container_entry.__defaults__,
    )

    fake_bin = tmp_path / "modal_bin"
    _install_fake_nvidia_smi(fake_bin, "90, 24576")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    payload_gpu = standalone_entry(
        bundle,
        [sys.executable, "job.py"],
        {"MAGPIE_JOB_ID": "job-modal-gpu", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_gpu"),
    )
    assert payload_gpu["exec_status"] == "OK"
    assert payload_gpu["telemetry"]["gpu_util_avg"] == pytest.approx(90.0)
    assert payload_gpu["telemetry"]["vram_peak_gb"] == pytest.approx(24.0)
    assert 0.0 <= payload_gpu["telemetry"]["cpu_util_avg"] <= 100.0

    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    payload_no_gpu = standalone_entry(
        bundle,
        [sys.executable, "job.py"],
        {"MAGPIE_JOB_ID": "job-modal-cpu", "MAGPIE_ATTEMPT": "1"},
        {},
        30.0,
        None,
        str(tmp_path / "work_cpu"),
    )
    assert payload_no_gpu["exec_status"] == "OK"
    assert "gpu_util_avg" not in payload_no_gpu["telemetry"]
    assert "vram_peak_gb" not in payload_no_gpu["telemetry"]
    assert 0.0 <= payload_no_gpu["telemetry"]["cpu_util_avg"] <= 100.0


def test_modal_provider_poll_surfaces_telemetry(tmp_path: Path) -> None:
    class _TelemetryBackend:
        def submit(self, request: ModalLaunchRequest) -> str:
            return "modal-tel-1"

        def poll(self, remote_id: str) -> ModalPollResult:
            return ModalPollResult(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=12.5,
                telemetry={"gpu_util_avg": 88.5, "vram_peak_gb": 19.75, "cpu_util_avg": 41.2},
            )

        def cancel(self, remote_id: str) -> None:
            return None

        def list_active(self) -> list[str]:
            return []

    code_dir = tmp_path / "mcode"
    code_dir.mkdir()
    (code_dir / "run.py").write_text("print('ok')\n", encoding="utf-8")

    provider = ModalProvider(backend=_TelemetryBackend())
    handle = provider.launch(JobSpec(job_id="job-m-tel", code=CodeRef(uri=str(code_dir)), entry=["python", "run.py"]))
    status = provider.poll(handle)
    assert status.state == AttemptState.SUCCEEDED
    assert status.telemetry == {"gpu_util_avg": 88.5, "vram_peak_gb": 19.75, "cpu_util_avg": 41.2}


def test_colab_provider_poll_telemetry_present_and_absent() -> None:
    responses = iter(
        [
            {
                "stdout": json.dumps(
                    {
                        "done": True,
                        "rc": 0,
                        "alive": False,
                        "telemetry": {"gpu_util_avg": 84.5, "vram_peak_gb": 18.25, "cpu_util_avg": 37.5},
                    }
                )
            },
            {"stdout": json.dumps({"done": True, "rc": 0, "alive": False})},
            {"stdout": json.dumps({"done": True, "rc": 1, "alive": False, "telemetry": None})},
        ]
    )

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "execute_code":
            return False, "{}", next(responses)
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport)
    handle = Handle(
        provider="colab",
        sku="colab-a100",
        pool="colab-cu",
        job_id="job-colab-tel",
        attempt=1,
        remote_id="projects/p/locations/us/runtimes/rt-1",
        extra={
            "session_name": "sess-1",
            "rc_path": "/tmp/gpupie_job/attempt_1.rc",
            "pid_path": "/tmp/gpupie_job/attempt_1.pid",
            "telemetry_path": "/tmp/gpupie_job/.gpupie_telemetry.json",
        },
    )

    s_present = provider.poll(handle)
    assert s_present.state == AttemptState.SUCCEEDED
    assert s_present.telemetry == {"gpu_util_avg": 84.5, "vram_peak_gb": 18.25, "cpu_util_avg": 37.5}

    s_absent = provider.poll(handle)
    assert s_absent.state == AttemptState.SUCCEEDED
    assert s_absent.telemetry == {}

    s_null = provider.poll(handle)
    assert s_null.state == AttemptState.FAILED
    assert s_null.exit_code == 1
    assert s_null.telemetry == {}


def test_colab_telemetry_wrapper_writes_json_file(tmp_path: Path) -> None:
    fake_bin = tmp_path / "colab_bin"
    _install_fake_nvidia_smi(fake_bin, "66, 8192")
    telemetry_path = tmp_path / ".gpupie_telemetry.json"
    log_path = tmp_path / "attempt_1.log"
    rc_path = tmp_path / "attempt_1.rc"

    inner = f"{sys.executable} -c \"import time; time.sleep(0.3); print('colab-run')\""
    wrapped = build_colab_telemetry_wrapper(
        inner,
        telemetry_path=str(telemetry_path),
        log_path=str(log_path),
        rc_path=str(rc_path),
        interval_sec=0.1,
    )
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    proc = subprocess.run(["bash", "-lc", wrapped], env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0
    assert rc_path.read_text(encoding="utf-8").strip() == "0"
    assert "colab-run" in log_path.read_text(encoding="utf-8")
    parsed = parse_colab_telemetry(telemetry_path.read_text(encoding="utf-8"))
    assert parsed["gpu_util_avg"] == pytest.approx(66.0)
    assert parsed["vram_peak_gb"] == pytest.approx(8.0)
    assert 0.0 <= parsed["cpu_util_avg"] <= 100.0
