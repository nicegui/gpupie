from __future__ import annotations

import json
import os
import re
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from gpupie.providers._shared.quoting import evaluate_provider_quote
from gpupie.providers._shared.kernel_runtime import (
    KernelPaths, cancel_kernel_process, fetch_kernel_outputs, launch_kernel_process,
    poll_kernel_process, read_kernel_logs, safe_job_id, stage_kernel_workspace, stage_rclone_conf,
)
from gpupie.models import (
    AttemptState,
    AttemptStatus,
    FailureClass,
    Handle,
    JobSpec,
    Lease,
    ProviderCaps,
    QuotaState,
    Quote,
    Reject,
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)

MODELSCOPE_DEFAULT_POOL_NAME = "modelscope-free"
MODELSCOPE_NOTEBOOK_URL = "https://modelscope.cn/my/mynotebook"
MODELSCOPE_LIST_API_PATH = "/api/v1/notebooks/all?PageNumber=1&PageSize=10&Channel=dsw"
MODELSCOPE_DEFAULT_SPACE_NAME = "inspect modelscope mynotebook"
MODELSCOPE_REMOTE_RUNS_ROOT = "/mnt/workspace/.gpupie_runs"
UPLOAD_RAW_CHUNK_BYTES = 120_000
MAX_PULL_FILE_BYTES = 4 * 1024 * 1024

_GPU_EQUIV: frozenset[str] = frozenset({"a10", "a10g"})
_EGO_RESULT_PREFIX = "__GPUPIE_MS_JSON__:"


class ModelScopeProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        failure_class: FailureClass = FailureClass.INFRA_TRANSIENT,
        provider_signal: str | None = None,
    ) -> None:
        super().__init__(message)
        self.failure_class = failure_class
        self.provider_signal = provider_signal or failure_class.value.lower()


class AuthError(ModelScopeProviderError):
    def __init__(self, provider_signal: str, message: str | None = None) -> None:
        msg = message if message is not None else provider_signal
        super().__init__(msg, failure_class=FailureClass.AUTH, provider_signal=provider_signal)


class InfraTransientError(ModelScopeProviderError):
    def __init__(self, provider_signal: str, message: str | None = None) -> None:
        msg = message if message is not None else provider_signal
        super().__init__(
            msg,
            failure_class=FailureClass.INFRA_TRANSIENT,
            provider_signal=provider_signal,
        )


@dataclass(frozen=True)
class ModelScopeNotebookInfo:
    accelerator_type: str
    status: str
    instance_id: str
    jupyter_url: str | None = None
    remaining_quota_sec: int = 0
    cpu: int = 0
    memory: int = 0
    gpu_memory: int = 0


@runtime_checkable
class ModelScopeBackend(Protocol):
    def list_notebooks(self) -> list[ModelScopeNotebookInfo]: ...

    def execute_code(
        self,
        notebook: ModelScopeNotebookInfo,
        code: str,
        timeout_sec: float = 60.0,
    ) -> tuple[bool, str, str]: ...


def _parse_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned and cleaned.lstrip("-").isdigit():
            return int(cleaned)
    return default


def _parse_space_id_env() -> int | None:
    raw = os.environ.get("GPUPIE_MODELSCOPE_SPACE_ID", "").strip()
    if raw and raw.isdigit():
        return int(raw)
    return None


def _extract_gateway_prefix(jupyter_url: str | None) -> str:
    if not jupyter_url:
        return ""
    match = re.search(r"(/dsw-\d+)", jupyter_url)
    return match.group(1) if match else ""



def _modelscope_gpu_matches(requested_gpu: str | None, sku_gpu: str) -> bool:
    if requested_gpu is None:
        return True
    req = requested_gpu.strip().lower()
    sku = sku_gpu.strip().lower()
    if req == "none":
        return sku == "none"
    if req == sku:
        return True
    return req in _GPU_EQUIV and sku in _GPU_EQUIV


def _is_login_url(url: str) -> bool:
    lower = url.lower()
    return "/login" in lower or "passport." in lower or "account.aliyun.com" in lower


def _parse_notebook_item(item: Mapping[str, Any]) -> ModelScopeNotebookInfo:
    url_obj = item.get("Url")
    jupyter_url: str | None = None
    if isinstance(url_obj, Mapping):
        raw_url = url_obj.get("JupyterlabUrl") or url_obj.get("jupyterlabUrl")
        if isinstance(raw_url, str) and raw_url.strip():
            jupyter_url = raw_url.strip()
    elif isinstance(url_obj, str) and url_obj.strip():
        jupyter_url = url_obj.strip()

    resource = item.get("Resource") if isinstance(item.get("Resource"), Mapping) else {}
    return ModelScopeNotebookInfo(
        accelerator_type=str(item.get("AcceleratorType") or "").strip(),
        status=str(item.get("Status") or "").strip(),
        instance_id=str(item.get("InstanceId") or "").strip(),
        jupyter_url=jupyter_url,
        remaining_quota_sec=_parse_int(item.get("RemainingQuota"), 0),
        cpu=_parse_int(item.get("Cpu") or item.get("CPU") or resource.get("Cpu"), 0),
        memory=_parse_int(item.get("Memory") or item.get("MemorySize") or resource.get("Memory"), 0),
        gpu_memory=_parse_int(
            item.get("GpuMemory") or item.get("GPUMemory") or resource.get("GpuMemory"),
            0,
        ),
    )


class EgoBrowserModelScopeBackend:
    def __init__(
        self,
        *,
        ego_bin: str = "ego-browser",
        space_name: str = MODELSCOPE_DEFAULT_SPACE_NAME,
        space_id: int | None = None,
    ) -> None:
        self.ego_bin = ego_bin
        self.space_name = space_name
        self.space_id = space_id if space_id is not None else _parse_space_id_env()

    def _space_target_js(self) -> str:
        if self.space_id is not None:
            return json.dumps(self.space_id)
        return json.dumps(self.space_name)

    def _run_ego_script(self, script: str, *, timeout_sec: float) -> dict[str, Any]:
        try:
            proc = subprocess.Popen(
                [self.ego_bin, "nodejs"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            raise InfraTransientError(
                "modelscope_browser_unavailable",
                f"Failed to start {self.ego_bin}: {exc}",
            ) from exc

        try:
            stdout, stderr = proc.communicate(input=script, timeout=max(5.0, float(timeout_sec)))
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.communicate()
            raise InfraTransientError(
                "modelscope_browser_timeout",
                f"{self.ego_bin} timed out after {timeout_sec:.1f}s",
            ) from exc

        combined_output = "\n".join(part for part in (stdout, stderr) if part)
        payload_line = ""
        for line in reversed(combined_output.splitlines()):
            idx = line.find(_EGO_RESULT_PREFIX)
            if idx >= 0:
                payload_line = line[idx + len(_EGO_RESULT_PREFIX) :].strip()
                break

        if not payload_line:
            err_tail = (stderr or stdout or "").strip()[-400:]
            raise InfraTransientError(
                "modelscope_browser_error",
                f"{self.ego_bin} exited with rc={proc.returncode}: {err_tail}",
            )

        try:
            parsed = json.loads(payload_line)
        except json.JSONDecodeError as exc:
            raise InfraTransientError(
                "modelscope_browser_malformed_json",
                f"Malformed JSON from {self.ego_bin}: {payload_line[:200]}",
            ) from exc

        if not isinstance(parsed, dict):
            raise InfraTransientError(
                "modelscope_browser_malformed_payload",
                f"Unexpected payload from {self.ego_bin}",
            )
        return parsed

    def list_notebooks(self) -> list[ModelScopeNotebookInfo]:
        space_js = self._space_target_js()
        notebook_url_js = json.dumps(MODELSCOPE_NOTEBOOK_URL)
        api_path_js = json.dumps(MODELSCOPE_LIST_API_PATH)
        prefix_js = json.dumps(_EGO_RESULT_PREFIX)

        script = f"""
const task = await taskSpace({space_js});
const tabs = await task.tabs();
let tab = tabs.find(t => (t.url || "").includes("modelscope.cn/my/mynotebook"))
  || tabs.find(t => (t.url || "").includes("modelscope.cn") && !(t.url || "").includes("/login"));
let page;
if (tab) {{
  page = tab.label ? task.page(tab.label) : await task.adopt(tab.page);
}} else {{
  const blank = tabs.find(t => !t.url || t.url === "about:blank");
  if (blank) {{
    page = blank.label ? task.page(blank.label) : await task.adopt(blank.page);
  }} else {{
    page = await task.newPage();
  }}
  await page.goto({notebook_url_js}, {{ timeout: 30000 }});
}}
const curUrl = await page.url();
if (curUrl.includes("/login") || curUrl.includes("passport.")) {{
  console.log({prefix_js} + JSON.stringify({{ authError: true, url: curUrl }}));
}} else {{
  const res = await page.evaluate(async (apiPath) => {{
    const resp = await fetch(apiPath, {{ credentials: "include" }});
    const text = await resp.text();
    return {{ status: resp.status, redirected: resp.redirected, url: resp.url, text }};
  }}, {api_path_js});
  console.log({prefix_js} + JSON.stringify(res));
}}
""".strip()

        result = self._run_ego_script(script, timeout_sec=45.0)
        if result.get("authError"):
            raise AuthError(
                "auth_modelscope_login_required",
                f"ModelScope login required (redirected to {result.get('url')})",
            )

        status_code = _parse_int(result.get("status"), 0)
        final_url = str(result.get("url") or "")
        if status_code in (401, 403) or _is_login_url(final_url):
            raise AuthError(
                "auth_modelscope_login_required",
                f"ModelScope authentication failed (http={status_code}, url={final_url})",
            )

        raw_text = str(result.get("text") or "").strip()
        try:
            body = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            if _is_login_url(raw_text) or "<html" in raw_text.lower():
                raise AuthError(
                    "auth_modelscope_login_required",
                    "ModelScope returned HTML login page instead of JSON",
                ) from exc
            raise InfraTransientError(
                "modelscope_invalid_response",
                f"ModelScope API returned non-JSON: {raw_text[:200]}",
            ) from exc

        if not isinstance(body, dict) or _parse_int(body.get("Code"), -1) != 200:
            code_val = body.get("Code") if isinstance(body, dict) else None
            msg_val = body.get("Message") if isinstance(body, dict) else None
            raise AuthError(
                "auth_modelscope_login_required",
                f"ModelScope API returned Code={code_val} Message={msg_val}",
            )

        data = body.get("Data")
        notebooks_obj = data.get("Notebooks") if isinstance(data, Mapping) else None
        raw_list = notebooks_obj.get("NotebookList") if isinstance(notebooks_obj, Mapping) else None
        if not isinstance(raw_list, list):
            return []
        return [_parse_notebook_item(item) for item in raw_list if isinstance(item, Mapping)]

    def execute_code(
        self,
        notebook: ModelScopeNotebookInfo,
        code: str,
        timeout_sec: float = 60.0,
    ) -> tuple[bool, str, str]:
        space_js = self._space_target_js()
        gw_prefix = _extract_gateway_prefix(notebook.jupyter_url)
        gw_prefix_js = json.dumps(gw_prefix)
        instance_id_js = json.dumps(notebook.instance_id)
        jupyter_url_js = json.dumps(notebook.jupyter_url or "")
        code_js = json.dumps(code)
        exec_timeout_ms = max(1000, int(timeout_sec * 1000))
        prefix_js = json.dumps(_EGO_RESULT_PREFIX)

        script = f"""
const task = await taskSpace({space_js});
const tabs = await task.tabs();
const gwPrefix = {gw_prefix_js};
const instanceId = {instance_id_js};
const jupyterUrl = {jupyter_url_js};
let tab = tabs.find(t => {{
  const u = t.url || "";
  if (!u.includes("dsw-gateway")) return false;
  if (gwPrefix && u.includes(gwPrefix)) return true;
  if (instanceId && u.includes(instanceId)) return true;
  return false;
}});
let page;
if (tab) {{
  page = tab.label ? task.page(tab.label) : await task.adopt(tab.page);
}} else {{
  if (!jupyterUrl) {{
    console.log({prefix_js} + JSON.stringify({{ ok: false, stdout: "", error: "missing jupyter_url" }}));
    process.exit(0);
  }}
  page = await task.newPage();
  await page.goto(jupyterUrl, {{ timeout: 45000 }});
  try {{
    await page.waitForFunction(
      () => /^\\/dsw-\\d+/.test(location.pathname) && !location.pathname.includes("/login"),
      undefined,
      {{ timeout: 25000 }}
    );
  }} catch (_) {{}}
}}
const evalRes = await page.evaluate(async ({{ codeText, timeoutMs }}) => {{
  const m = location.pathname.match(/^(\\/dsw-\\d+)/);
  if (!m) {{
    return {{ ok: false, stdout: "", error: "not on dsw-gateway lab page: " + location.href }};
  }}
  const base = m[1];
  const xsrfMatch = document.cookie.match(/(?:^|;\\s*)_xsrf=([^;]+)/);
  const xsrf = xsrfMatch ? decodeURIComponent(xsrfMatch[1]) : "";
  const headers = {{ "Content-Type": "application/json" }};
  if (xsrf) headers["X-XSRFToken"] = xsrf;

  async function ensureKernel(forceNew) {{
    if (!forceNew && window.__gpupie_ms_kernel_id) {{
      const chk = await fetch(`${{base}}/api/kernels/${{window.__gpupie_ms_kernel_id}}`, {{ credentials: "include" }});
      if (chk.ok) return window.__gpupie_ms_kernel_id;
    }}
    if (!forceNew) {{
      const listResp = await fetch(`${{base}}/api/kernels`, {{ credentials: "include" }});
      if (listResp.ok) {{
        const kernels = await listResp.json();
        if (Array.isArray(kernels)) {{
          const py = kernels.find(k => k && k.id && (k.name === "python3" || !k.name));
          if (py) {{
            window.__gpupie_ms_kernel_id = py.id;
            return py.id;
          }}
        }}
      }}
    }}
    const createResp = await fetch(`${{base}}/api/kernels`, {{
      method: "POST",
      credentials: "include",
      headers,
      body: JSON.stringify({{ name: "python3" }})
    }});
    if (!createResp.ok) {{
      const txt = await createResp.text();
      throw new Error(`create kernel failed (${{createResp.status}}): ${{txt.slice(0, 200)}}`);
    }}
    const created = await createResp.json();
    window.__gpupie_ms_kernel_id = created.id;
    return created.id;
  }}

  async function runOnKernel(kernelId) {{
    return await new Promise((resolve) => {{
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${{proto}}//${{location.host}}${{base}}/api/kernels/${{kernelId}}/channels`);
      const msgId = "gpupie-" + Date.now() + "-" + Math.random().toString(16).slice(2);
      const stdoutParts = [];
      const stderrParts = [];
      let errorText = "";
      let gotReply = false;
      let replyOk = true;
      let settled = false;
      let settleTimer = null;

      function finish(ok, err) {{
        if (settled) return;
        settled = true;
        clearTimeout(hardTimer);
        if (settleTimer) clearTimeout(settleTimer);
        try {{ ws.close(); }} catch (_) {{}}
        resolve({{ ok, stdout: stdoutParts.join(""), error: err || stderrParts.join("") }});
      }}

      const hardTimer = setTimeout(() => {{
        finish(false, `jupyter execute_request timed out after ${{timeoutMs}}ms`);
      }}, timeoutMs);

      ws.onopen = () => {{
        ws.send(JSON.stringify({{
          header: {{
            msg_id: msgId,
            username: "gpupie",
            session: "gpupie-session",
            msg_type: "execute_request",
            version: "5.3"
          }},
          parent_header: {{}},
          metadata: {{}},
          content: {{
            code: codeText,
            silent: false,
            store_history: false,
            user_expressions: {{}},
            allow_stdin: false,
            stop_on_error: true
          }},
          buffers: [],
          channel: "shell"
        }}));
      }};

      ws.onerror = () => {{
        finish(false, "jupyter websocket error");
      }};

      ws.onclose = () => {{
        if (!settled) {{
          if (gotReply) {{
            finish(replyOk, errorText);
          }} else {{
            finish(false, "jupyter websocket closed before execute_reply");
          }}
        }}
      }};

      ws.onmessage = (evt) => {{
        let msg;
        try {{ msg = JSON.parse(evt.data); }} catch (_) {{ return; }}
        if (!msg.parent_header || msg.parent_header.msg_id !== msgId) return;
        const mtype = (msg.header && msg.header.msg_type) || msg.msg_type;
        const content = msg.content || {{}};
        if (mtype === "stream") {{
          if (content.name === "stderr") {{
            stderrParts.push(String(content.text || ""));
          }} else {{
            stdoutParts.push(String(content.text || ""));
          }}
        }} else if (mtype === "error") {{
          const tb = Array.isArray(content.traceback) ? content.traceback.join("\\n") : "";
          errorText = tb || `${{content.ename || "Error"}}: ${{content.evalue || ""}}`;
        }} else if (mtype === "execute_reply") {{
          gotReply = true;
          replyOk = content.status === "ok";
          if (!replyOk && !errorText) {{
            errorText = `${{content.ename || "Error"}}: ${{content.evalue || content.status || "failed"}}`;
          }}
          settleTimer = setTimeout(() => finish(replyOk, errorText), 150);
        }} else if (mtype === "status" && content.execution_state === "idle" && gotReply) {{
          finish(replyOk, errorText);
        }}
      }};
    }});
  }}

  try {{
    const kid = await ensureKernel(false);
    const first = await runOnKernel(kid);
    if (!first.ok && first.error.includes("websocket")) {{
      window.__gpupie_ms_kernel_id = null;
      const freshId = await ensureKernel(true);
      return await runOnKernel(freshId);
    }}
    return first;
  }} catch (err) {{
    return {{ ok: false, stdout: "", error: String(err && err.message ? err.message : err) }};
  }}
}}, {{ codeText: {code_js}, timeoutMs: {exec_timeout_ms} }});
console.log({prefix_js} + JSON.stringify(evalRes));
""".strip()

        result = self._run_ego_script(script, timeout_sec=timeout_sec + 30.0)
        return (
            bool(result.get("ok")),
            str(result.get("stdout") or ""),
            str(result.get("error") or ""),
        )


class ModelScopeProvider:
    name = "modelscope"
    provider_type = "modelscope"

    def __init__(
        self,
        *,
        backend: ModelScopeBackend | None = None,
        pool_name: str = MODELSCOPE_DEFAULT_POOL_NAME,
        max_slots: int = 1,
        rclone_config_path: str | Path | None = None,
        upload_raw_chunk_bytes: int = UPLOAD_RAW_CHUNK_BYTES,
        remote_runs_root: str = MODELSCOPE_REMOTE_RUNS_ROOT,
    ) -> None:
        self.backend: ModelScopeBackend = backend or EgoBrowserModelScopeBackend()
        self.pool_name = pool_name
        self.max_slots = max_slots
        self.rclone_config_path = rclone_config_path
        self.upload_raw_chunk_bytes = upload_raw_chunk_bytes
        self.remote_runs_root = remote_runs_root.rstrip("/")

    def capabilities(self) -> ProviderCaps:
        return ProviderCaps(
            provider=self.name,
            trust_class="private",
            max_slots=self.max_slots,
            skus=[
                SkuSpec(
                    sku="modelscope-a10",
                    pool=self.pool_name,
                    gpu="a10",
                    vram_gb=24,
                    gpus=1,
                    cpu_cores=8.0,
                    mem_gb=32.0,
                    max_runtime_minutes=360,
                    units_per_hour=1.0,
                    setup_sec=10,
                    speed_factor=1.0,
                    extra={
                        "accelerator_type": "GPU",
                        "trust_class": "private",
                        "preemptible": True,
                        "unit": "hour",
                    },
                ),
                SkuSpec(
                    sku="modelscope-cpu",
                    pool=self.pool_name,
                    gpu="none",
                    vram_gb=0,
                    gpus=1,
                    cpu_cores=8.0,
                    mem_gb=32.0,
                    max_runtime_minutes=480,
                    units_per_hour=0.0,
                    setup_sec=10,
                    speed_factor=0.6,
                    extra={
                        "accelerator_type": "CPU",
                        "trust_class": "private",
                        "preemptible": True,
                        "unit": "hour",
                    },
                ),
            ],
            supports_checkpoint=True,
        )

    def quote(self, spec: JobSpec, state: QuotaState) -> Quote | Reject:
        return evaluate_provider_quote(self, spec, state)

    matches_gpu = staticmethod(_modelscope_gpu_matches)

    def launch(self, spec: JobSpec, lease: Lease | None = None) -> Handle:
        attempt = int(spec.extra.get("_attempt", 1))
        sku_spec = self._select_sku_for_launch(spec, lease)
        accel = str(sku_spec.extra["accelerator_type"]).upper()

        notebooks = self.backend.list_notebooks()
        notebook = self._find_matching_notebook(notebooks, accel)
        if notebook is None:
            raise InfraTransientError(
                "modelscope_notebook_stopped",
                f"ModelScope {accel} notebook is NotFound; start it at {MODELSCOPE_NOTEBOOK_URL}",
            )
        if notebook.status.lower() != "running" or not notebook.jupyter_url:
            raise InfraTransientError(
                "modelscope_notebook_stopped",
                f"ModelScope {accel} notebook is {notebook.status or 'Stopped'}; start it at {MODELSCOPE_NOTEBOOK_URL}",
            )

        remote_root = f"{self.remote_runs_root}/{safe_job_id(spec.job_id)}/attempt-{attempt}"
        paths = KernelPaths(
            remote_root=remote_root, code_dir=f"{remote_root}/code",
            in_dir=f"{remote_root}/in", out_dir=f"{remote_root}/out",
            ckpt_dir=f"{remote_root}/ckpt", pid_path=f"{remote_root}/.pid",
            log_path=f"{remote_root}/run.log", rc_path=f"{remote_root}/.exit_code",
            telemetry_path=f"{remote_root}/.gpupie_telemetry.json",
        )
        exec_code = lambda code, timeout: self._exec_checked(notebook, code, timeout_sec=timeout)
        stage_kernel_workspace(exec_code, spec, paths, upload_raw_chunk_bytes=self.upload_raw_chunk_bytes)
        rclone_remote_path = stage_rclone_conf(
            exec_code, spec, remote_root, rclone_config_path=self.rclone_config_path,
        )
        launched_pid = launch_kernel_process(
            exec_code, spec, paths, attempt=attempt, rclone_remote_path=rclone_remote_path,
        )

        pull_globs = [str(g) for g in (spec.extra.get("pull_globs") or []) if str(g).strip()]
        return Handle(
            provider=self.name,
            sku=sku_spec.sku,
            pool=sku_spec.pool,
            job_id=spec.job_id,
            attempt=attempt,
            remote_id=notebook.instance_id,
            started_at=utc_now(),
            workdir=remote_root,
            extra={
                "instance_id": notebook.instance_id,
                "jupyter_url": notebook.jupyter_url,
                "accelerator_type": notebook.accelerator_type,
                "pid": launched_pid,
                "pid_path": paths.pid_path,
                "log_path": paths.log_path,
                "rc_path": paths.rc_path,
                "telemetry_path": paths.telemetry_path,
                "code_dir": paths.code_dir,
                "in_dir": paths.in_dir,
                "out_dir": paths.out_dir,
                "ckpt_dir": paths.ckpt_dir,
                "rclone_path": rclone_remote_path,
                "pull_globs": pull_globs,
                "lease_reusable": False,
            },
        )

    def poll(self, h: Handle) -> AttemptStatus:
        notebook = self._notebook_from_handle(h)
        def exec_code(code: str, timeout: float) -> str:
            ok, stdout, error = self.backend.execute_code(notebook, code, timeout_sec=timeout)
            if not ok:
                raise InfraTransientError("modelscope_exec_failed", error or "modelscope poll execute_code failed")
            return stdout

        return poll_kernel_process(
            exec_code, h, empty_message="empty poll response from modelscope notebook",
            on_exec_error=lambda exc, elapsed: AttemptStatus(
                state=AttemptState.FAILED, provider_signal="transient",
                elapsed_sec=elapsed, message=str(exc),
            ),
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        notebook = self._notebook_from_handle(h)
        return read_kernel_logs(
            lambda code, timeout: self._exec_checked(notebook, code, timeout_sec=timeout), h, tail=tail,
        )

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        notebook = self._notebook_from_handle(h)
        return fetch_kernel_outputs(
            lambda code, timeout: self._exec_checked(notebook, code, timeout_sec=timeout),
            h, dest, max_pull_file_bytes=MAX_PULL_FILE_BYTES, filter_out_by_globs=True,
        )

    def cancel(self, h: Handle) -> None:
        notebook = self._notebook_from_handle(h)
        cancel_kernel_process(
            lambda code, timeout: self._exec_checked(notebook, code, timeout_sec=timeout), h,
        )

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        self.backend.list_notebooks()
        return []

    def _select_sku_for_launch(self, spec: JobSpec, lease: Lease | None) -> SkuSpec:
        skus = self.capabilities().skus
        by_name = {s.sku: s for s in skus}

        requested_sku = spec.extra.get("_sku")
        if isinstance(requested_sku, str) and requested_sku in by_name:
            return by_name[requested_sku]

        if lease is not None and lease.provider == self.name and lease.sku in by_name:
            return by_name[lease.sku]

        matching = [
            s
            for s in skus
            if _modelscope_gpu_matches(spec.resources.gpu, s.gpu)
            and s.gpus >= spec.resources.gpus
            and s.vram_gb >= spec.resources.min_vram_gb
            and (s.cpu_cores <= 0 or spec.resources.cpu <= s.cpu_cores)
            and (s.mem_gb <= 0 or spec.resources.mem_gb <= s.mem_gb)
        ]
        if not matching:
            raise InfraTransientError(
                "modelscope_no_matching_sku",
                f"No ModelScope SKU matches gpu={spec.resources.gpu} min_vram_gb={spec.resources.min_vram_gb}",
            )
        matching.sort(key=lambda s: (s.units_per_hour, s.vram_gb))
        return matching[0]

    @staticmethod
    def _find_matching_notebook(
        notebooks: Sequence[ModelScopeNotebookInfo],
        accelerator_type: str,
    ) -> ModelScopeNotebookInfo | None:
        target = accelerator_type.strip().upper()
        candidates = [nb for nb in notebooks if nb.accelerator_type.strip().upper() == target]
        if not candidates:
            return None
        for nb in candidates:
            if nb.status.lower() == "running" and nb.jupyter_url:
                return nb
        return candidates[0]

    @staticmethod
    def _notebook_from_handle(h: Handle) -> ModelScopeNotebookInfo:
        return ModelScopeNotebookInfo(
            accelerator_type=str(h.extra.get("accelerator_type") or ""),
            status="Running",
            instance_id=str(h.extra.get("instance_id") or h.remote_id),
            jupyter_url=str(h.extra.get("jupyter_url") or "") or None,
        )

    def _exec_checked(
        self,
        notebook: ModelScopeNotebookInfo,
        code: str,
        *,
        timeout_sec: float = 60.0,
    ) -> str:
        ok, stdout, error = self.backend.execute_code(notebook, code, timeout_sec=timeout_sec)
        if not ok:
            raise InfraTransientError(
                "modelscope_exec_failed",
                f"ModelScope execute_code failed on {notebook.instance_id}: {error or 'unknown error'}",
            )
        return stdout
