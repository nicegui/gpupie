from __future__ import annotations

import base64
import io
import json
import os
import stat
import sys
import tarfile
from pathlib import Path
from typing import Any

from gpupie.bundle import (
    BUNDLE_CACHE_MAX_ENTRIES,
    clear_bundle_cache,
    get_bundle_cache_stats,
    pack_workspace_bundle,
)
from gpupie.classifier import classify_failure
from gpupie.ledger import Ledger
from gpupie.models import (
    AttemptState,
    CodeRef,
    FailureClass,
    Handle,
    JobSpec,
    Pool,
    ResourceReq,
)
from gpupie.providers.colab import ColabProvider
from gpupie.providers.modal import (
    ModalLaunchRequest,
    ModalPollResult,
    ModalProvider,
    modal_container_entry,
    pack_code_bundle,
)
from gpupie.router import Router
from gpupie.runner import JobRunner


def _make_sample_repo_and_pkg(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "results" / "runs").mkdir(parents=True)
    (repo / "node_modules" / "pkg").mkdir(parents=True)
    (repo / ".git").mkdir()

    (repo / "scripts" / "train.py").write_text("print('train')\n", encoding="utf-8")
    (repo / "results" / "sota.json").write_text('{"sharpe": 2.1}\n', encoding="utf-8")
    (repo / "results" / "runs" / "big.parquet").write_bytes(b"PAR1" * 100)
    (repo / "results" / "other.json").write_text('{"ignored": true}\n', encoding="utf-8")
    (repo / "model.pkl").write_bytes(b"pickle")
    (repo / "weights.pt").write_bytes(b"pt")
    (repo / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    pkg = tmp_path / "ext_pkg" / "mylib"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / ".git").mkdir()
    (pkg / "__init__.py").write_text("VALUE = 7\n", encoding="utf-8")
    (pkg / "cfg.yaml").write_text("a: 1\n", encoding="utf-8")
    (pkg / "cfg2.yml").write_text("b: 2\n", encoding="utf-8")
    (pkg / "meta.json").write_text('{"k": "v"}\n', encoding="utf-8")
    (pkg / "data.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (pkg / "query.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (pkg / "__pycache__" / "x.cpython-312.pyc").write_bytes(b"\x00\x01")
    (pkg / "stale.pyc").write_bytes(b"\x00")
    (pkg / "stale.pyo").write_bytes(b"\x00")
    (pkg / ".DS_Store").write_bytes(b"junk")
    (pkg / "._AppleDouble").write_bytes(b"junk")
    (pkg / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    return repo, pkg


def test_bundle_extra_packages_and_include_paths_for_colab_and_modal(tmp_path: Path) -> None:
    repo, pkg = _make_sample_repo_and_pkg(tmp_path)

    for raw in (
        pack_workspace_bundle(
            repo,
            extra_packages={"mylib": pkg},
            include_paths=["results/sota.json"],
            extra_exclude_dirs=["results"],
        ),
        pack_code_bundle(
            repo,
            extra_packages={"mylib": pkg},
            include_paths=["results/sota.json"],
            extra_exclude_dirs=["results"],
        ),
    ):
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            names = set(tf.getnames())

        assert "scripts/train.py" in names
        assert "results/sota.json" in names
        assert "results/other.json" not in names
        assert "results/runs/big.parquet" not in names
        assert "model.pkl" not in names
        assert "weights.pt" not in names
        assert "node_modules/pkg/index.js" not in names
        assert ".git/HEAD" not in names

        for expected in (
            "mylib/__init__.py",
            "mylib/cfg.yaml",
            "mylib/cfg2.yml",
            "mylib/meta.json",
            "mylib/data.csv",
            "mylib/query.sql",
        ):
            assert expected in names

        for forbidden in (
            "mylib/__pycache__/x.cpython-312.pyc",
            "mylib/stale.pyc",
            "mylib/stale.pyo",
            "mylib/.DS_Store",
            "mylib/._AppleDouble",
            "mylib/.git/config",
        ):
            assert forbidden not in names


def test_modal_pythonpath_rclone_cleanup_and_pull_globs(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    pkg = tmp_path / "ext" / "custompkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("MAGIC = 123\n", encoding="utf-8")

    (repo / "scripts" / "run.py").write_text(
        "\n".join(
            [
                "import json, os, pathlib, stat",
                "import custompkg",
                "rclone_path = os.environ['RCLONE_CONFIG']",
                "mode = stat.S_IMODE(os.stat(rclone_path).st_mode)",
                "assert mode == 0o600, oct(mode)",
                "assert 'secret_token' in pathlib.Path(rclone_path).read_text(encoding='utf-8')",
                "pp_first = os.environ['PYTHONPATH'].split(':')[0]",
                "assert pathlib.Path(pp_first).resolve() == pathlib.Path.cwd().resolve()",
                "pathlib.Path('results/runs').mkdir(parents=True, exist_ok=True)",
                "pathlib.Path('results/runs/out.json').write_text(json.dumps({'magic': custompkg.MAGIC}), encoding='utf-8')",
                "pathlib.Path('results/exp1').mkdir(parents=True, exist_ok=True)",
                "pathlib.Path('results/exp1/report.md').write_text('# ok\\n', encoding='utf-8')",
            ]
        ),
        encoding="utf-8",
    )
    rclone_file = tmp_path / "rclone.conf"
    rclone_file.write_text("[gdrive]\ntoken = secret_token\n", encoding="utf-8")

    class LocalExecModalBackend:
        def __init__(self) -> None:
            self.requests: list[ModalLaunchRequest] = []
            self.results: dict[str, ModalPollResult] = {}

        def submit(self, request: ModalLaunchRequest) -> str:
            self.requests.append(request)
            payload = modal_container_entry(
                code_bundle=request.code_bundle,
                entry=request.entry,
                env_vars=request.env,
                inputs=request.inputs,
                job_timeout_sec=float(request.timeout_sec),
                rclone_conf=request.rclone_conf,
                work_root=str(tmp_path / "modal_work"),
                pull_globs=request.pull_globs,
            )
            rid = "modal-test-1"
            self.results[rid] = ModalPollResult(
                state=AttemptState.SUCCEEDED if payload["exec_status"] == "OK" else AttemptState.FAILED,
                exit_code=int(payload["returncode"]),
                elapsed_sec=float(payload["elapsed_sec"]),
                log_tail=str(payload["log_tail"]),
                outputs=dict(payload["files"]),
            )
            return rid

        def poll(self, remote_id: str) -> ModalPollResult:
            return self.results[remote_id]

        def cancel(self, remote_id: str) -> None:
            return None

        def list_active(self) -> list[str]:
            return []

    backend = LocalExecModalBackend()
    provider = ModalProvider(backend=backend)
    spec = JobSpec(
        job_id="job-modal-bridge",
        entry=[sys.executable, "scripts/run.py"],
        code=CodeRef(uri=str(repo), extra={"extra_packages": {"custompkg": str(pkg)}}),
        resources=ResourceReq(gpu="l4", min_vram_gb=20),
        extra={
            "rclone_config_path": str(rclone_file),
            "pull_globs": ["results/runs/*.json", "results/*/report.md"],
        },
    )

    handle = provider.launch(spec)
    status = provider.poll(handle)
    assert status.state == AttemptState.SUCCEEDED, provider.logs(handle)
    assert not Path("/tmp/.gpupie_modal_rclone.conf").exists()

    dest = tmp_path / "dest"
    pulled = provider.fetch_outputs(handle, str(dest))
    assert sorted(pulled) == ["results/exp1/report.md", "results/runs/out.json"]
    assert json.loads((dest / "results" / "runs" / "out.json").read_text(encoding="utf-8")) == {"magic": 123}
    assert (dest / "results" / "exp1" / "report.md").read_text(encoding="utf-8") == "# ok\n"


def test_colab_rclone_pythonpath_pull_globs_and_not_found_reattach(tmp_path: Path) -> None:
    repo, pkg = _make_sample_repo_and_pkg(tmp_path)
    rclone_file = tmp_path / "rclone.conf"
    rclone_file.write_text("[gdrive]\ntoken = colab_secret\n", encoding="utf-8")

    executed: list[dict[str, Any]] = []
    poll_count = 0

    def fake_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        nonlocal poll_count
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-l4-1"}
        if name == "execute_code":
            executed.append(dict(args))
            code = str(args.get("code") or "")
            if "code.tar.gz" in code and "'wb'" in code:
                return False, "{}", {"session": "sess-1", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "999\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                poll_count += 1
                if poll_count == 1:
                    assert args.get("session") == "sess-1"
                    return True, "Requested entity was not found (NOT_FOUND)", None
                if poll_count == 2:
                    assert args.get("runtime") == "projects/p/locations/us/runtimes/rt-l4-1"
                    return False, "{}", {
                        "session": "sess-2",
                        "stdout": json.dumps({"done": True, "rc": 0, "alive": False}),
                    }
            if "os.walk(root)" in code:
                assert args.get("session") == "sess-2"
                assert "results/runs/*.json" in code
                payload = {
                    "results/runs/exp.json": base64.b64encode(b'{"ok": true}').decode("ascii"),
                    "../escape.json": base64.b64encode(b"bad").decode("ascii"),
                }
                return False, "{}", {"stdout": json.dumps(payload)}
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    provider = ColabProvider(transport=fake_transport)
    spec = JobSpec(
        job_id="job-colab-bridge",
        entry=["python3", "scripts/train.py"],
        code=CodeRef(
            uri=str(repo),
            extra={
                "extra_packages": {"mylib": str(pkg)},
                "include_paths": ["results/sota.json"],
                "exclude_dirs": ["results"],
            },
        ),
        resources=ResourceReq(gpu="l4", min_vram_gb=20),
        extra={
            "rclone_config_path": str(rclone_file),
            "pull_globs": ["results/runs/*.json", "results/*/report.md"],
        },
    )

    handle = provider.launch(spec)
    rclone_stage_calls = [e for e in executed if "0o600" in str(e.get("code", "")) and ".rclone.conf" in str(e.get("code", ""))]
    assert len(rclone_stage_calls) == 1

    launch_calls = [e for e in executed if "subprocess.Popen" in str(e.get("code", ""))]
    assert len(launch_calls) == 1
    launch_code = str(launch_calls[0]["code"])
    assert "PYTHONPATH" in launch_code
    assert "RCLONE_CONFIG" in launch_code
    assert "finally:" in launch_code
    assert ".rclone.conf" in launch_code

    status = provider.poll(handle)
    assert status.state == AttemptState.SUCCEEDED
    assert handle.extra["session_name"] == "sess-2"

    dest = tmp_path / "colab_dest"
    pulled = provider.fetch_outputs(handle, str(dest))
    assert pulled == ["results/runs/exp.json"]
    assert not (tmp_path / "escape.json").exists()


def test_colab_not_found_on_dead_runtime_preempts_and_fails_over_to_modal(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "train.py").write_text("print('hi')\n", encoding="utf-8")

    def dead_colab_transport(name: str, args: dict[str, Any], timeout: int | None) -> tuple[bool, str, dict[str, Any] | None]:
        if name == "create_runtime":
            return False, "{}", {"name": "projects/p/locations/us/runtimes/rt-dead"}
        if name == "execute_code":
            code = str(args.get("code") or "")
            if "code.tar.gz" in code and "'wb'" in code:
                return False, "{}", {"session": "sess-dead", "stdout": ""}
            if "subprocess.Popen" in code:
                return False, "{}", {"stdout": "123\n"}
            if "'done': done, 'rc': rc, 'alive': alive" in code:
                return True, "Requested entity was not found.", None
            return False, "{}", {"stdout": ""}
        return False, "{}", {}

    class InstantOkModalBackend:
        def submit(self, request: ModalLaunchRequest) -> str:
            return "modal-fallback-1"

        def poll(self, remote_id: str) -> ModalPollResult:
            return ModalPollResult(
                state=AttemptState.SUCCEEDED,
                exit_code=0,
                elapsed_sec=5.0,
                log_tail="modal ok",
                outputs={"results/runs/exp.json": b'{"backend": "modal"}'},
            )

        def cancel(self, remote_id: str) -> None:
            return None

        def list_active(self) -> list[str]:
            return []

    colab = ColabProvider(transport=dead_colab_transport)
    modal = ModalProvider(backend=InstantOkModalBackend())

    dead_handle = Handle(
        provider="colab",
        sku="colab-l4",
        pool="colab-cu",
        job_id="j1",
        attempt=1,
        remote_id="projects/p/locations/us/runtimes/rt-dead",
        extra={"runtime_name": "projects/p/locations/us/runtimes/rt-dead", "session_name": "sess-dead", "rc_path": "/tmp/a.rc", "pid_path": "/tmp/a.pid"},
    )
    poll_status = colab.poll(dead_handle)
    assert poll_status.state == AttemptState.FAILED
    assert classify_failure(poll_status.exit_code, poll_status.message, poll_status.provider_signal) == FailureClass.PREEMPTED

    ledger = Ledger(db_path=tmp_path / "failover.db")
    ledger.upsert_pool(
        Pool(
            name="colab-cu",
            provider="colab",
            unit="cu",
            granted=500.0,
            safety_cap_ratio=1.0,
            cash_equiv_rate=0.01,
            est_demand_per_day=1.0,
        )
    )
    ledger.upsert_pool(
        Pool(
            name="modal-free",
            provider="modal",
            unit="usd",
            granted=30.0,
            safety_cap_ratio=0.9,
            cash_equiv_rate=1.0,
            est_demand_per_day=1.0,
        )
    )
    router = Router(providers=[colab, modal], ledger=ledger)
    runner = JobRunner(router=router, ledger=ledger, outputs_root=tmp_path / "out")

    spec = JobSpec(
        job_id="job-failover",
        entry=["python3", "train.py"],
        code=CodeRef(uri=str(repo)),
        resources=ResourceReq(gpu="l4", min_vram_gb=20),
        outputs_dest=str(tmp_path / "final_out"),
    )
    res = runner.run(spec)
    assert res.status == "ok"
    assert len(res.attempts) == 2
    assert res.attempts[0].provider == "colab"
    assert res.attempts[0].failure == FailureClass.PREEMPTED
    assert res.attempts[1].provider == "modal"
    assert res.attempts[1].sku == "modal-l4"
    assert (tmp_path / "final_out" / "results" / "runs" / "exp.json").exists()


def test_bundle_cache_hit_invalidation_and_clear(tmp_path: Path) -> None:
    clear_bundle_cache()
    repo = tmp_path / "cached_repo"
    repo.mkdir()
    train_py = repo / "train.py"
    cfg_json = repo / "cfg.json"
    train_py.write_text("print('v1')\n", encoding="utf-8")
    cfg_json.write_text('{"lr": 0.01}\n', encoding="utf-8")

    first = pack_workspace_bundle(repo)
    stats1 = get_bundle_cache_stats()
    assert stats1.hits == 0
    assert stats1.misses == 1
    assert stats1.entries == 1

    second = pack_workspace_bundle(repo)
    stats2 = get_bundle_cache_stats()
    assert second is first
    assert stats2.hits == 1
    assert stats2.misses == 1
    assert stats2.entries == 1

    train_py.write_text("print('v2')\n", encoding="utf-8")
    third = pack_workspace_bundle(repo)
    stats3 = get_bundle_cache_stats()
    assert third != first
    assert stats3.hits == 1
    assert stats3.misses == 2
    assert stats3.entries == 2
    with tarfile.open(fileobj=io.BytesIO(third), mode="r:gz") as tf:
        extracted = tf.extractfile("train.py")
        assert extracted is not None
        assert extracted.read().decode("utf-8") == "print('v2')\n"

    filtered = pack_workspace_bundle(repo, exclude_globs=["*.json"])
    with tarfile.open(fileobj=io.BytesIO(filtered), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "train.py" in names
    assert "cfg.json" not in names

    clear_bundle_cache()
    cleared = get_bundle_cache_stats()
    assert cleared.hits == 0
    assert cleared.misses == 0
    assert cleared.entries == 0
    assert cleared.max_entries == BUNDLE_CACHE_MAX_ENTRIES

    for idx in range(BUNDLE_CACHE_MAX_ENTRIES + 3):
        sub = tmp_path / f"lru_{idx}"
        sub.mkdir()
        (sub / "main.py").write_text(f"x = {idx}\n", encoding="utf-8")
        pack_workspace_bundle(sub)

    bounded = get_bundle_cache_stats()
    assert bounded.entries == BUNDLE_CACHE_MAX_ENTRIES
    clear_bundle_cache()


def test_bundle_excludes_dotenv_files_but_keeps_env_example(tmp_path: Path) -> None:
    clear_bundle_cache()
    repo = tmp_path / "repo"
    (repo / "sub").mkdir(parents=True)
    (repo / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (repo / ".env").write_text("FEISHU_WEBHOOK_URL=https://secret\n", encoding="utf-8")
    (repo / ".env.local").write_text("TOKEN=secret\n", encoding="utf-8")
    (repo / ".env.production").write_text("API_KEY=secret\n", encoding="utf-8")
    (repo / "sub" / ".env").write_text("NESTED=secret\n", encoding="utf-8")
    (repo / ".env.example").write_text("FEISHU_WEBHOOK_URL=\n", encoding="utf-8")
    (repo / "sub" / ".env.example").write_text("EXAMPLE=1\n", encoding="utf-8")

    pkg = tmp_path / "ext_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("X = 1\n", encoding="utf-8")
    (pkg / ".env").write_text("PKG_SECRET=1\n", encoding="utf-8")
    (pkg / ".env.example").write_text("PKG_EXAMPLE=1\n", encoding="utf-8")

    for raw in (
        pack_workspace_bundle(
            repo,
            include_paths=[".env", ".env.local", ".env.example", "sub"],
            extra_packages={"ext": pkg},
        ),
        pack_code_bundle(
            repo,
            include_paths=[".env", ".env.local", ".env.example", "sub"],
            extra_packages={"ext": pkg},
        ),
    ):
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            names = set(tf.getnames())

        assert "app.py" in names
        assert ".env.example" in names
        assert "sub/.env.example" in names
        assert "ext/.env.example" in names
        assert ".env" not in names
        assert ".env.local" not in names
        assert ".env.production" not in names
        assert "sub/.env" not in names
        assert "ext/.env" not in names
    clear_bundle_cache()
