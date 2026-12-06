from __future__ import annotations

import base64
import gzip
import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from gpupie.bundle import WorkspaceBundleError
from gpupie.models import CodeRef, JobSpec
from gpupie.providers.kaggle import CommandResult, KaggleProvider, render_runner_script
from gpupie.providers.modal import CodeBundleError, MODAL_MAX_BUNDLE_FILE_BYTES
from gpupie.runtime import build_runtime


class LocalKaggleRunner:
    def __init__(self, work_root: Path) -> None:
        self.work_root = work_root
        self.calls: list[list[str]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        cwd: str | Path | None = None,
        timeout_sec: float | None = None,
    ) -> CommandResult:
        cmd = list(args)
        self.calls.append(cmd)
        if cmd[1:3] == ["kernels", "push"]:
            kernel_dir = Path(cmd[cmd.index("-p") + 1])
            proc = subprocess.run(
                [sys.executable, str(kernel_dir / "runner.py")],
                env={**os.environ, "GPUP_KAGGLE_WORK_ROOT": str(self.work_root)},
                capture_output=True,
                text=True,
                timeout=20,
            )
            log_path = self.work_root / "magpie_log.txt"
            log = log_path.read_text() if log_path.exists() else ""
            assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}\n{log}"
        elif cmd[1:3] == ["kernels", "output"]:
            destination = Path(cmd[cmd.index("-p") + 1])
            shutil.copytree(self.work_root, destination, dirs_exist_ok=True, symlinks=True)
        else:
            raise AssertionError(cmd)
        return CommandResult(returncode=0, stdout="ok")


def make_provider(tmp_path: Path, **kwargs: object) -> KaggleProvider:
    return KaggleProvider(
        runner=LocalKaggleRunner(tmp_path / "working"),
        work_root=tmp_path / "kernels",
        kaggle_json_path=tmp_path / "missing.json",
        env={"KAGGLE_USERNAME": "staging-test", "KAGGLE_KEY": "test-key"},
        **kwargs,
    )


@pytest.mark.parametrize("root_override", [False, True])
def test_launch_stages_code_env_rclone_and_collects_outputs(
    tmp_path: Path, root_override: bool,
) -> None:
    code = tmp_path / "source"
    (code / "scripts").mkdir(parents=True)
    (code / "excluded").mkdir()
    (code / "excluded" / "private.py").write_text("excluded")
    (code / "ignored.secret").write_text("excluded")
    (code / "weights.bin").write_bytes(b"included binary")
    (code / "omitted.bin").write_bytes(b"excluded binary")
    (code / "root_module.py").write_text("VALUE = 'root'\n")
    (code / "scripts" / "script_module.py").write_text("VALUE = 'scripts'\n")
    package = tmp_path / "external_package"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 'extra'\n")
    (code / "scripts" / "job.py").write_text(
        "import json, os\n"
        "from pathlib import Path\n"
        "import root_module, script_module, added_package\n"
        "root = Path.cwd()\n"
        "out = Path(os.environ['MAGPIE_OUT'])\n"
        "conf = Path(os.environ['RCLONE_CONFIG'])\n"
        "report = {\n"
        "    'imports': [root_module.VALUE, script_module.VALUE, added_package.VALUE],\n"
        "    'env': dict(os.environ),\n"
        "    'rclone': conf.read_text(),\n"
        "    'mode': conf.stat().st_mode & 0o777,\n"
        "}\n"
        "(root / 'results').mkdir()\n"
        "(root / 'results' / 'report.json').write_text(json.dumps(report))\n"
        "(root / 'nested').mkdir()\n"
        "(root / 'nested' / 'metrics.txt').write_text('collected by basename')\n"
        "(root / 'unmatched.txt').write_text('leave in code')\n"
        "(root / 'existing.txt').write_text('do not overwrite')\n"
        "(out / 'existing.txt').write_text('original output')\n"
        "(root / 'linked.txt').symlink_to(conf)\n"
        "(root / 'linked_dir').symlink_to(conf.parent, target_is_directory=True)\n"
        "outside = root.parent / 'outside'\n"
        "outside.mkdir()\n"
        "(root / 'escape').mkdir()\n"
        "(root / 'escape' / 'secret.txt').write_text('must not escape')\n"
        "(out / 'escape').symlink_to(outside, target_is_directory=True)\n"
    )
    config = tmp_path / "rclone.conf"
    config.write_text("[test]\ntype = local\n")
    code_extra = {
        "include_paths": ["weights.bin"],
        "exclude_dirs": ["excluded"],
        "exclude_globs": ["*.secret"],
        "extra_packages": {"added_package": str(package)},
    }
    if root_override:
        code_extra["root"] = str(code)
    spec = JobSpec(
        job_id="kaggle-staging",
        code=CodeRef(uri=str(tmp_path / "unused") if root_override else str(code), extra=code_extra),
        entry=[sys.executable, "scripts/job.py"],
        max_minutes=1,
        extra={
            "_attempt": 3,
            "env": {"STAGING_VALUE": 42, "PYTHONPATH": "/extra/pythonpath", "MAGPIE_OUT": "/wrong"},
            "pull_globs": ["results/*.json", "metrics.txt", "existing.txt", "linked*", "escape/*", " "],
        },
    )
    original_spec = spec.model_dump()
    provider = make_provider(tmp_path, rclone_config_path=config)
    handle = provider.launch(spec)
    assert spec.model_dump() == original_spec
    namespace = runpy.run_path(handle.extra["runner_path"])
    bundle = base64.b64decode(namespace["CODE_BUNDLE_B64"])
    assert bundle.startswith(b"\xfd7zXZ\x00")
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:xz") as archive:
        names = set(archive.getnames())
    assert "weights.bin" in names
    assert "added_package/__init__.py" in names
    assert not names & {"excluded/private.py", "ignored.secret", "omitted.bin"}
    assert " " not in namespace["CONFIG"]["pull_globs"]
    assert not any(key.startswith("MAGPIE_") for key in namespace["CONFIG"]["env"])

    fetched = tmp_path / "fetched"
    assert provider.fetch_outputs(handle, str(fetched)) == [
        "existing.txt", "nested/metrics.txt", "results/report.json",
    ]
    report = json.loads((fetched / "results/report.json").read_text())
    work = tmp_path / "working"
    assert report["imports"] == ["root", "scripts", "extra"]
    assert report["env"]["STAGING_VALUE"] == "42"
    assert report["env"]["PYTHONPATH"].split(os.pathsep) == [
        str(work / "magpie_code"), str(work / "magpie_code/scripts"), "/extra/pythonpath",
    ]
    for name, value in {
        "IN": str(work / "magpie_in"),
        "OUT": str(work / "magpie_out"),
        "CKPT": str(work / "magpie_ckpt"),
        "JOB_ID": spec.job_id,
        "ATTEMPT": "3",
        "DEADLINE": namespace["CONFIG"]["deadline"],
    }.items():
        assert report["env"][f"MAGPIE_{name}"] == value
    assert report["rclone"] == config.read_text()
    assert report["mode"] == 0o600
    assert not Path(report["env"]["RCLONE_CONFIG"]).exists()
    assert (fetched / "existing.txt").read_text() == "original output"
    assert (fetched / "nested/metrics.txt").read_text() == "collected by basename"
    assert not list((work / "outside").iterdir())


@pytest.mark.parametrize("bundle_format", ["gzip", "empty"])
def test_runner_accepts_legacy_gzip_and_empty_bundles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle_format: str,
) -> None:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as archive:
        member = tarfile.TarInfo("legacy.txt")
        member.size = 6
        archive.addfile(member, io.BytesIO(b"legacy"))
    bundle_b64 = base64.b64encode(gzip.compress(raw.getvalue())).decode() if bundle_format == "gzip" else ""
    runner_path = tmp_path / "runner.py"
    runner_path.write_text(render_runner_script(
        code_bundle_b64=bundle_b64,
        entry=[sys.executable, "-c", "import os; print(os.environ['PYTHONPATH'])"],
        job_id="legacy",
        attempt=1,
        deadline_ts=123,
    ))
    work = tmp_path / "working"
    monkeypatch.setenv("GPUP_KAGGLE_WORK_ROOT", str(work))
    monkeypatch.setenv("PYTHONPATH", "/inherited/path")
    namespace = runpy.run_path(str(runner_path))
    assert namespace["main"]() == 0
    assert (work / "magpie_log.txt").read_text().strip().split(os.pathsep) == [
        str(work / "magpie_code"), "/inherited/path",
    ]
    assert (work / "magpie_code/legacy.txt").exists() == (bundle_format == "gzip")


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing"])
def test_runner_cleans_rclone_and_collects_outputs_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    work = tmp_path / "working"
    monkeypatch.setenv("GPUP_KAGGLE_WORK_ROOT", str(work))
    ending = "time.sleep(10)" if failure == "timeout" else "raise SystemExit(7)"
    entry = [sys.executable, "-c", (
        "import os, time; from pathlib import Path; "
        "Path('config-path.txt').write_text(os.environ['RCLONE_CONFIG']); " + ending
    )]
    if failure == "missing":
        entry = [str(tmp_path / "missing-executable")]
    runner_path = tmp_path / "runner.py"
    runner_path.write_text(render_runner_script(
        code_bundle_b64="",
        entry=entry,
        job_id="failure",
        attempt=1,
        deadline_ts=123,
        timeout_sec=1,
        rclone_conf_b64=base64.b64encode(b"[test]\ntype = local\n").decode(),
        pull_globs=["config-path.txt"],
    ))
    namespace = runpy.run_path(str(runner_path))
    monkeypatch.setattr(namespace["tempfile"], "gettempdir", lambda: str(tmp_path))
    assert namespace["main"]() == {"exit": 7, "timeout": 124, "missing": 1}[failure]
    assert not list(tmp_path.glob(".gpupie_kaggle_rclone_*.conf"))
    if failure != "missing":
        conf_path = Path((work / "magpie_out/config-path.txt").read_text())
        assert not conf_path.exists()


@pytest.mark.parametrize("inline_config", [False, True])
def test_launch_can_skip_bundle_and_resolves_only_explicit_rclone_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline_config: bool,
) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "unused.py").write_text("raise RuntimeError('not staged')")
    config = tmp_path / "rclone.conf"
    config.write_text("[ambient]\ntype = local\n")
    monkeypatch.setenv("RCLONE_CONFIG", str(config))
    explicit_config = "[explicit]\ntype = local\n"
    spec = JobSpec(
        code=CodeRef(uri=str(code), extra={"skip_code_bundle": True}),
        entry=[sys.executable, "-c", "from pathlib import Path; assert not Path('unused.py').exists()"],
        extra={"rclone_conf": explicit_config} if inline_config else {},
    )
    provider = make_provider(tmp_path, rclone_config_path=config if inline_config else None)
    handle = provider.launch(spec)
    namespace = runpy.run_path(handle.extra["runner_path"])
    assert namespace["CODE_BUNDLE_B64"] == ""
    assert base64.b64decode(namespace["RCLONE_CONF_B64"]) == (
        explicit_config.encode() if inline_config else b""
    )


def test_launch_wraps_oversized_bundle_errors(tmp_path: Path) -> None:
    code = tmp_path / "code"
    code.mkdir()
    (code / "oversized.txt").write_bytes(b"x" * (MODAL_MAX_BUNDLE_FILE_BYTES + 1))
    provider = make_provider(tmp_path)
    with pytest.raises(CodeBundleError, match="exceeds max") as caught:
        provider.launch(JobSpec(code=CodeRef(uri=str(code)), entry=[sys.executable, "-c", "pass"]))
    assert isinstance(caught.value.__cause__, WorkspaceBundleError)
    assert not provider.runner.calls


def test_build_runtime_propagates_rclone_config(tmp_path: Path) -> None:
    config = tmp_path / "rclone.conf"
    runtime = build_runtime(
        db_path=tmp_path / "ledger.sqlite",
        pools_yaml=tmp_path / "missing.yaml",
        runs_root=tmp_path / "runs",
        outputs_root=tmp_path / "outputs",
        rclone_config_path=config,
    )
    provider = next(p for p in runtime.providers if isinstance(p, KaggleProvider))
    assert provider.rclone_config_path == config
