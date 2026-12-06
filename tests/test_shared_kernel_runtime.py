from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path

from gpupie.models import AttemptState, CodeRef, Handle, JobSpec, ResourceReq, utc_now
from gpupie.providers._shared.kernel_runtime import (
    KernelPaths, fetch_kernel_outputs, poll_kernel_process, stage_kernel_workspace, stage_rclone_conf,
)
from gpupie.providers.colab import ColabProvider


def local_exec(code: str, timeout: float) -> str:
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(code, "<kernel>", "exec"), {})
    return output.getvalue()


def make_handle(root: Path, *, pid: int | None = None, pull_globs: list[str] | None = None) -> Handle:
    return Handle(
        provider="colab", sku="colab-l4", pool="colab-cu", job_id="test", attempt=1,
        remote_id="runtime", started_at=utc_now(), workdir=str(root),
        extra={
            "pid": pid, "pid_path": str(root / ".pid"), "rc_path": str(root / ".rc"),
            "telemetry_path": str(root / ".telemetry"), "out_dir": str(root / "out"),
            "code_dir": str(root / "code"), "pull_globs": pull_globs or [],
        },
    )


def test_colab_env_and_poll_script(tmp_path: Path) -> None:
    codes: list[str] = []

    def transport(method: str, args: dict[str, object], timeout: int | None) -> tuple[bool, str, dict[str, object]]:
        if method == "create_runtime":
            return False, "{}", {"name": "runtime"}
        if method == "execute_code":
            code = str(args["code"])
            codes.append(code)
            if "code.tar.gz" in code and "'wb'" in code:
                return False, "{}", {"session": "session", "stdout": ""}
            if "print(proc.pid)" in code:
                return False, "{}", {"stdout": "123\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                return False, "{}", {"stdout": json.dumps({"done": False, "rc": None, "alive": False})}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    provider = ColabProvider(transport=transport)
    spec = JobSpec(
        job_id="env-test", entry=["python3", "train.py"], resources=ResourceReq(gpu="l4"),
        extra={"skip_code_bundle": True, "env": {"CUSTOM_VAR": "present", "MAGPIE_OUT": "wrong", "MAGPIE_IN": "wrong"}, "magpie_out": "/custom/out"},
    )
    handle = provider.launch(spec)
    launch_code = next(code for code in codes if "print(proc.pid)" in code)
    assert "'CUSTOM_VAR': 'present'" in launch_code
    assert "'MAGPIE_OUT': '/custom/out'" in launch_code
    assert "'MAGPIE_IN': '/tmp/gpupie_env-test/in'" in launch_code
    assert provider.poll(handle).provider_signal == "runtime_recycled"
    poll_code = codes[-1]
    assert "os.waitpid(int(pid), os.WNOHANG)" in poll_code
    assert "stat_path = f'/proc/{int(pid)}/stat'" in poll_code
    assert "== 'Z'" in poll_code


def test_zombie_without_rc_is_recycled(tmp_path: Path) -> None:
    stat_path = tmp_path / "stat"
    stat_path.write_text(f"{os.getpid()} (kernel worker) Z 1 1 1")

    def simulated_proc_exec(code: str, timeout: float) -> str:
        return local_exec(
            code.replace("stat_path = f'/proc/{int(pid)}/stat'", f"stat_path = {str(stat_path)!r}"),
            timeout,
        )

    status = poll_kernel_process(simulated_proc_exec, make_handle(tmp_path, pid=os.getpid()))
    assert status.state == AttemptState.FAILED
    assert status.provider_signal == "runtime_recycled"


def test_workspace_rclone_and_output_modes(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.py").write_text("print('ok')\n")
    root = tmp_path / "remote"
    paths = KernelPaths(
        str(root), str(root / "code"), str(root / "in"), str(root / "out"),
        str(root / "ckpt"), str(root / ".pid"), str(root / "run.log"),
        str(root / ".rc"), str(root / ".telemetry"),
    )
    spec = JobSpec(
        job_id="test", entry=["python3", "train.py"], code=CodeRef(uri=str(source)),
        extra={"rclone_conf": "[remote]\ntype = local\n"},
    )
    stage_kernel_workspace(local_exec, spec, paths, upload_raw_chunk_bytes=12)
    assert (root / "code" / "train.py").read_text() == "print('ok')\n"
    rclone = stage_rclone_conf(local_exec, spec, str(root))
    assert rclone is not None
    assert Path(rclone).stat().st_mode & 0o777 == 0o600
    assert Path(rclone).read_text() == "[remote]\ntype = local\n"

    out = root / "out"
    (out / "keep.txt").write_text("keep")
    (out / "other.txt").write_text("other")
    (root / "code" / "code.txt").write_text("code")
    handle = make_handle(root, pull_globs=["keep.txt", "code.txt"])
    assert fetch_kernel_outputs(local_exec, handle, str(tmp_path / "filtered"), filter_out_by_globs=True) == ["keep.txt"]
    assert fetch_kernel_outputs(local_exec, handle, str(tmp_path / "all"), include_code_globs=True) == ["code.txt", "keep.txt", "other.txt"]

    def traversal_exec(code: str, timeout: float) -> str:
        raw = base64.b64encode(b"unsafe").decode("ascii")
        return json.dumps({"../escape.txt": raw, "/absolute.txt": raw, "safe.txt": raw})

    dest = tmp_path / "safe"
    assert fetch_kernel_outputs(traversal_exec, handle, str(dest)) == ["safe.txt"]
    assert not (tmp_path / "escape.txt").exists()
