from __future__ import annotations

import base64
import json
import os
import re
import shlex
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from gpupie.bundle import pack_workspace_bundle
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
    RejectReason,
    SkuSpec,
    StoreURI,
    UsageEvent,
    utc_now,
)
from gpupie.router import compute_shadow_rate
from gpupie.telemetry import build_colab_telemetry_wrapper, parse_colab_telemetry

MODELSCOPE_DEFAULT_POOL_NAME = "modelscope-free"
MODELSCOPE_NOTEBOOK_URL = "https://modelscope.cn/my/mynotebook"
MODELSCOPE_LIST_API_PATH = "/api/v1/notebooks/all?PageNumber=1&PageSize=10&Channel=dsw"
MODELSCOPE_DEFAULT_SPACE_NAME = "inspect modelscope mynotebook"
MODELSCOPE_REMOTE_RUNS_ROOT = "/mnt/workspace/.gpupie_runs"
UPLOAD_RAW_CHUNK_BYTES = 120_000
MAX_PULL_FILE_BYTES = 4 * 1024 * 1024

_GPU_EQUIV: frozenset[str] = frozenset({"a10", "a10g"})
_URGENCY_ALPHA: dict[str, float] = {
    "batch": 0.0001,
    "interactive": 0.001,
}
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


def _read_rclone_conf(rclone_config_path: str | Path | None) -> bytes | None:
    if not rclone_config_path:
        return None
    candidate = Path(rclone_config_path).expanduser()
    try:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.read_bytes()
    except OSError:
        return None
    return None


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
        now = utc_now()
        if self.name in state.circuit_broken:
            return Reject(
                provider=self.name,
                sku=None,
                pool=self.pool_name,
                reason=RejectReason.COOLDOWN,
                detail="provider circuit-broken after auth failure",
            )

        slot = state.slots.get(self.name)
        active_slots = slot.active if slot is not None else 0
        slot_limit = slot.limit if slot is not None else self.max_slots
        if slot_limit <= 0 or active_slots >= slot_limit:
            return Reject(
                provider=self.name,
                sku=None,
                pool=self.pool_name,
                reason=RejectReason.NO_SLOT,
                detail=f"slots full ({active_slots}/{slot_limit})",
            )

        quotes: list[Quote] = []
        rejects: list[Reject] = []
        for sku in self.capabilities().skus:
            outcome = self._evaluate_sku(sku, spec, state, now)
            if isinstance(outcome, Quote):
                quotes.append(outcome)
            else:
                rejects.append(outcome)

        if quotes:
            quotes.sort(key=lambda q: (q.score, q.shadow_cost_usd, q.est_start_sec + q.est_run_sec, q.sku))
            return quotes[0]

        priority = {
            RejectReason.DISALLOWED: 0,
            RejectReason.POOL_EMPTY: 1,
            RejectReason.RUNTIME_LIMIT: 2,
            RejectReason.CASH_CAP: 3,
            RejectReason.COOLDOWN: 4,
            RejectReason.INSUFFICIENT_MEM: 5,
            RejectReason.INSUFFICIENT_CPU: 6,
            RejectReason.VRAM: 7,
            RejectReason.UNSUPPORTED: 8,
        }
        rejects.sort(key=lambda r: priority.get(r.reason, 99))
        return rejects[0]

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

        safe_job_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", spec.job_id)
        remote_root = f"{self.remote_runs_root}/{safe_job_id}/attempt-{attempt}"
        code_dir = f"{remote_root}/code"
        in_dir = f"{remote_root}/in"
        out_dir = f"{remote_root}/out"
        ckpt_dir = f"{remote_root}/ckpt"
        pid_path = f"{remote_root}/.pid"
        log_path = f"{remote_root}/run.log"
        rc_path = f"{remote_root}/.exit_code"
        telemetry_path = f"{remote_root}/.gpupie_telemetry.json"

        self._stage_workspace(
            notebook=notebook,
            spec=spec,
            remote_root=remote_root,
            code_dir=code_dir,
            in_dir=in_dir,
            out_dir=out_dir,
            ckpt_dir=ckpt_dir,
        )

        rclone_remote_path = self._stage_rclone(notebook=notebook, spec=spec, remote_root=remote_root)

        deadline_ts = int(time.time() + max(1, int(spec.max_minutes)) * 60)
        env_vars: dict[str, str] = {}
        extra_env = spec.extra.get("env")
        if isinstance(extra_env, Mapping):
            for key, value in extra_env.items():
                env_vars[str(key)] = str(value)
        env_vars.update(
            {
                "MAGPIE_IN": str(spec.extra.get("magpie_in") or in_dir),
                "MAGPIE_OUT": str(spec.extra.get("magpie_out") or out_dir),
                "MAGPIE_CKPT": str(spec.extra.get("magpie_ckpt") or ckpt_dir),
                "MAGPIE_JOB_ID": spec.job_id,
                "MAGPIE_ATTEMPT": str(attempt),
                "MAGPIE_DEADLINE": str(deadline_ts),
            }
        )
        if rclone_remote_path:
            env_vars["RCLONE_CONFIG"] = rclone_remote_path

        shell_cmd = " ".join(shlex.quote(part) for part in spec.entry)
        if rclone_remote_path:
            py_wrap = (
                "import os, subprocess, sys\n"
                "rc = 1\n"
                "try:\n"
                f"    rc = subprocess.call({list(spec.entry)!r})\n"
                "finally:\n"
                "    try:\n"
                f"        os.remove({rclone_remote_path!r})\n"
                "    except FileNotFoundError:\n"
                "        pass\n"
                "sys.exit(rc)\n"
            )
            wrapped_cmd = build_colab_telemetry_wrapper(
                f"python3 -c {shlex.quote(py_wrap)}",
                telemetry_path=telemetry_path,
                log_path=log_path,
                rc_path=rc_path,
                cleanup_path=rclone_remote_path,
            )
        else:
            wrapped_cmd = build_colab_telemetry_wrapper(
                shell_cmd,
                telemetry_path=telemetry_path,
                log_path=log_path,
                rc_path=rc_path,
            )

        launch_code = (
            "import os, subprocess\n"
            "env = os.environ.copy()\n"
            f"env.update({env_vars!r})\n"
            "prev_pp = env.get('PYTHONPATH', '')\n"
            f"env['PYTHONPATH'] = f'{code_dir}:{{prev_pp}}' if prev_pp else {code_dir!r}\n"
            f"for p in ({rc_path!r}, {pid_path!r}, {telemetry_path!r}):\n"
            "    if os.path.exists(p):\n"
            "        os.remove(p)\n"
            f"proc = subprocess.Popen(['bash', '-lc', {wrapped_cmd!r}], cwd={code_dir!r}, env=env, start_new_session=True)\n"
            f"with open({pid_path!r}, 'w', encoding='utf-8') as fh:\n"
            "    fh.write(str(proc.pid))\n"
            "print(proc.pid)\n"
        )
        stdout = self._exec_checked(notebook, launch_code, timeout_sec=60.0)
        launched_pid: int | None = None
        if stdout.strip():
            last_tok = stdout.strip().splitlines()[-1].strip()
            if last_tok.isdigit():
                launched_pid = int(last_tok)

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
                "pid_path": pid_path,
                "log_path": log_path,
                "rc_path": rc_path,
                "telemetry_path": telemetry_path,
                "code_dir": code_dir,
                "in_dir": in_dir,
                "out_dir": out_dir,
                "ckpt_dir": ckpt_dir,
                "rclone_path": rclone_remote_path,
                "pull_globs": pull_globs,
                "lease_reusable": False,
            },
        )

    def poll(self, h: Handle) -> AttemptStatus:
        elapsed = max(0.0, (utc_now() - h.started_at).total_seconds())
        notebook = self._notebook_from_handle(h)
        rc_path = str(h.extra.get("rc_path") or "")
        pid_path = str(h.extra.get("pid_path") or "")
        telemetry_path = str(h.extra.get("telemetry_path") or "")
        pid = h.extra.get("pid")

        poll_code = (
            "import json, os\n"
            f"rc_path = {rc_path!r}\n"
            f"pid_path = {pid_path!r}\n"
            f"telemetry_path = {telemetry_path!r}\n"
            f"pid = {pid!r}\n"
            "done = os.path.exists(rc_path)\n"
            "rc = None\n"
            "if done:\n"
            "    raw_rc = open(rc_path, 'r', encoding='utf-8').read().strip()\n"
            "    rc = int(raw_rc) if raw_rc.lstrip('-').isdigit() else 1\n"
            "if pid is None and pid_path and os.path.exists(pid_path):\n"
            "    raw_pid = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
            "    pid = int(raw_pid) if raw_pid.isdigit() else None\n"
            "alive = False\n"
            "if not done and pid is not None:\n"
            "    try:\n"
            "        os.waitpid(int(pid), os.WNOHANG)\n"
            "    except ChildProcessError:\n"
            "        pass\n"
            "    try:\n"
            "        os.kill(int(pid), 0)\n"
            "        alive = True\n"
            "    except ProcessLookupError:\n"
            "        alive = False\n"
            "    except PermissionError:\n"
            "        alive = True\n"
            "    if alive:\n"
            "        stat_path = f'/proc/{int(pid)}/stat'\n"
            "        if os.path.exists(stat_path):\n"
            "            try:\n"
            "                stat_txt = open(stat_path, 'r', encoding='utf-8').read()\n"
            "                rparen = stat_txt.rfind(')')\n"
            "                if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == 'Z':\n"
            "                    alive = False\n"
            "            except Exception:\n"
            "                pass\n"
            "telemetry = None\n"
            "if telemetry_path and os.path.exists(telemetry_path):\n"
            "    try:\n"
            "        telemetry = json.loads(open(telemetry_path, 'r', encoding='utf-8').read())\n"
            "    except Exception:\n"
            "        telemetry = None\n"
            "print(json.dumps({'done': done, 'rc': rc, 'alive': alive, 'telemetry': telemetry}))\n"
        )
        ok, stdout, err = self.backend.execute_code(notebook, poll_code, timeout_sec=30.0)
        if not ok:
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="transient",
                elapsed_sec=elapsed,
                message=err or "modelscope poll execute_code failed",
            )

        text = stdout.strip()
        if not text:
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="transient",
                elapsed_sec=elapsed,
                message="empty poll response from modelscope notebook",
            )
        try:
            payload = json.loads(text.splitlines()[-1])
        except json.JSONDecodeError:
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=None,
                provider_signal="transient",
                elapsed_sec=elapsed,
                message=f"malformed poll response: {text[:200]}",
            )

        telemetry = parse_colab_telemetry(payload.get("telemetry"))
        if payload.get("done"):
            rc = int(payload.get("rc", 1))
            if rc == 0:
                return AttemptStatus(
                    state=AttemptState.SUCCEEDED,
                    exit_code=0,
                    elapsed_sec=elapsed,
                    telemetry=telemetry,
                )
            return AttemptStatus(
                state=AttemptState.FAILED,
                exit_code=rc,
                elapsed_sec=elapsed,
                telemetry=telemetry,
            )

        if payload.get("alive"):
            return AttemptStatus(
                state=AttemptState.RUNNING,
                elapsed_sec=elapsed,
                telemetry=telemetry,
            )

        return AttemptStatus(
            state=AttemptState.FAILED,
            exit_code=-1,
            provider_signal="runtime_recycled",
            elapsed_sec=elapsed,
            message="remote process exited without writing exit code",
            telemetry=telemetry,
        )

    def logs(self, h: Handle, tail: int = 200) -> str:
        log_path = str(h.extra.get("log_path") or "")
        if not log_path:
            return ""
        notebook = self._notebook_from_handle(h)
        read_code = (
            "import json, os\n"
            f"log_path = {log_path!r}\n"
            f"tail = {int(tail)!r}\n"
            "text = ''\n"
            "if os.path.exists(log_path):\n"
            "    lines = open(log_path, 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
            "    text = '\\n'.join(lines[-tail:]) if tail > 0 else '\\n'.join(lines)\n"
            "print(json.dumps({'log': text}))\n"
        )
        ok, stdout, _ = self.backend.execute_code(notebook, read_code, timeout_sec=30.0)
        if not ok or not stdout.strip():
            return ""
        try:
            payload = json.loads(stdout.strip().splitlines()[-1])
        except json.JSONDecodeError:
            return stdout.strip()
        return str(payload.get("log") or "")

    def fetch_outputs(self, h: Handle, dest: StoreURI) -> list[str]:
        out_dir = str(h.extra.get("out_dir") or "")
        pull_globs = [str(g) for g in (h.extra.get("pull_globs") or []) if str(g).strip()]
        if not out_dir:
            return []
        notebook = self._notebook_from_handle(h)
        pull_code = (
            "import base64, fnmatch, json, os\n"
            f"root = {out_dir!r}\n"
            f"pull_globs = {pull_globs!r}\n"
            "files = {}\n"
            "if root and os.path.isdir(root):\n"
            "    root_real = os.path.realpath(root)\n"
            "    for dirpath, dirnames, filenames in os.walk(root_real):\n"
            "        dirnames.sort()\n"
            "        for fname in sorted(filenames):\n"
            "            full = os.path.join(dirpath, fname)\n"
            "            if not os.path.isfile(full) or os.path.islink(full):\n"
            "                continue\n"
            "            real = os.path.realpath(full)\n"
            "            if not (real == root_real or real.startswith(root_real + os.sep)):\n"
            "                continue\n"
            f"            if os.path.getsize(real) > {MAX_PULL_FILE_BYTES}:\n"
            "                continue\n"
            "            rel = os.path.relpath(real, root_real).replace(os.sep, '/')\n"
            "            if pull_globs and not any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(fname, p) for p in pull_globs):\n"
            "                continue\n"
            "            with open(real, 'rb') as fh:\n"
            "                files[rel] = base64.b64encode(fh.read()).decode('ascii')\n"
            "print(json.dumps(files))\n"
        )
        stdout = self._exec_checked(notebook, pull_code, timeout_sec=60.0)
        text = stdout.strip()
        if not text:
            return []
        payload = json.loads(text.splitlines()[-1])
        if not isinstance(payload, dict):
            return []

        dest_dir = Path(dest).expanduser()
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()
        written: list[str] = []
        for rel_path in sorted(payload.keys()):
            cleaned = str(rel_path).replace("\\", "/")
            parts = Path(cleaned).parts
            if not cleaned or cleaned.startswith("/") or any(p in ("", ".", "..") for p in parts):
                continue
            target = (dest_dir / Path(*parts)).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(base64.b64decode(payload[rel_path]))
            written.append(Path(*parts).as_posix())
        return written

    def cancel(self, h: Handle) -> None:
        notebook = self._notebook_from_handle(h)
        pid = h.extra.get("pid")
        pid_path = str(h.extra.get("pid_path") or "")
        rclone_path = str(h.extra.get("rclone_path") or "")
        kill_code = (
            "import os, signal\n"
            f"pid = {pid!r}\n"
            f"pid_path = {pid_path!r}\n"
            f"rclone_path = {rclone_path!r}\n"
            "if pid is None and pid_path and os.path.exists(pid_path):\n"
            "    raw = open(pid_path, 'r', encoding='utf-8').read().strip()\n"
            "    pid = int(raw) if raw.isdigit() else None\n"
            "if pid is not None:\n"
            "    try:\n"
            "        os.killpg(int(pid), signal.SIGTERM)\n"
            "    except ProcessLookupError:\n"
            "        pass\n"
            "    except PermissionError:\n"
            "        try:\n"
            "            os.kill(int(pid), signal.SIGTERM)\n"
            "        except ProcessLookupError:\n"
            "            pass\n"
            "if rclone_path:\n"
            "    try:\n"
            "        os.remove(rclone_path)\n"
            "    except FileNotFoundError:\n"
            "        pass\n"
        )
        self.backend.execute_code(notebook, kill_code, timeout_sec=30.0)

    def reap_orphans(self) -> list[str]:
        return []

    def reconcile_usage(self) -> list[UsageEvent]:
        self.backend.list_notebooks()
        return []

    def _evaluate_sku(
        self,
        sku: SkuSpec,
        spec: JobSpec,
        state: QuotaState,
        now: datetime,
    ) -> Quote | Reject:
        if not _modelscope_gpu_matches(spec.resources.gpu, sku.gpu):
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

        if sku.vram_gb < spec.resources.min_vram_gb:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.VRAM,
                detail=f"sku vram {sku.vram_gb}GB < min_vram_gb {spec.resources.min_vram_gb}GB",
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

        if spec.max_minutes > sku.max_runtime_minutes or (
            not spec.checkpointable and spec.max_minutes > sku.max_runtime_minutes * 0.8
        ):
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.RUNTIME_LIMIT,
                detail=f"max_minutes {spec.max_minutes} exceeds cap {sku.max_runtime_minutes}",
            )

        cooldown = state.cooldowns.get((self.name, sku.sku))
        if cooldown is not None and cooldown.until > now:
            return Reject(
                provider=self.name,
                sku=sku.sku,
                pool=sku.pool,
                reason=RejectReason.COOLDOWN,
                detail=f"cooldown until {cooldown.until.isoformat()} ({cooldown.reason})",
            )

        est_minutes = spec.est_minutes if spec.est_minutes is not None else spec.max_minutes
        est_run_sec = max(1, int((est_minutes * 60) / max(sku.speed_factor, 0.05)))
        est_start_sec = max(0, sku.setup_sec)
        billable_hours = (est_run_sec + est_start_sec) / 3600.0
        est_cost_units = billable_hours * sku.units_per_hour

        pool = state.pools.get(sku.pool)
        reasons: list[str] = []
        est_cash_usd = 0.0

        if pool is not None:
            if pool.exhausted_until is not None and pool.exhausted_until > now:
                return Reject(
                    provider=self.name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool exhausted until {pool.exhausted_until.isoformat()}",
                )
            if pool.unit != "none":
                required_with_margin = est_cost_units * 1.2
                if required_with_margin > 0 and pool.remaining <= required_with_margin:
                    return Reject(
                        provider=self.name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.POOL_EMPTY,
                        detail=f"remaining {pool.remaining:.3f} {pool.unit} <= required {required_with_margin:.3f}",
                    )
            if pool.is_cash:
                est_cash_usd = est_cost_units * pool.cash_equiv_rate
                if est_cash_usd > spec.max_cash_usd:
                    return Reject(
                        provider=self.name,
                        sku=sku.sku,
                        pool=sku.pool,
                        reason=RejectReason.CASH_CAP,
                        detail=f"est_cash_usd {est_cash_usd:.2f} > max_cash_usd {spec.max_cash_usd:.2f}",
                    )
            shadow_rate, rate_reason = compute_shadow_rate(pool, now)
            shadow_cost_usd = est_cost_units * shadow_rate
            reasons.append(rate_reason)
        else:
            if sku.units_per_hour > 0:
                return Reject(
                    provider=self.name,
                    sku=sku.sku,
                    pool=sku.pool,
                    reason=RejectReason.POOL_EMPTY,
                    detail=f"pool {sku.pool} not configured",
                )
            shadow_cost_usd = 0.0
            reasons.append("untracked pool (shadow_cost=0)")

        alpha = _URGENCY_ALPHA[spec.urgency]
        score = shadow_cost_usd + alpha * (est_start_sec + est_run_sec)
        reasons.append(f"est_total_sec={est_start_sec + est_run_sec}")
        return Quote(
            provider=self.name,
            sku=sku.sku,
            pool=sku.pool,
            est_cost_units=est_cost_units,
            shadow_cost_usd=shadow_cost_usd,
            est_cash_usd=est_cash_usd,
            est_start_sec=est_start_sec,
            est_run_sec=est_run_sec,
            score=score,
            vram_gb=sku.vram_gb,
            reasons=reasons,
        )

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

    def _stage_workspace(
        self,
        *,
        notebook: ModelScopeNotebookInfo,
        spec: JobSpec,
        remote_root: str,
        code_dir: str,
        in_dir: str,
        out_dir: str,
        ckpt_dir: str,
    ) -> None:
        remote_tar = f"{remote_root}/code.tar.gz"
        init_code = (
            "import os, shutil\n"
            f"os.makedirs({remote_root!r}, exist_ok=True)\n"
            f"shutil.rmtree({code_dir!r}, ignore_errors=True)\n"
            f"for d in ({code_dir!r}, {in_dir!r}, {out_dir!r}, {ckpt_dir!r}):\n"
            "    os.makedirs(d, exist_ok=True)\n"
        )
        self._exec_checked(notebook, init_code, timeout_sec=30.0)

        skip_code_bundle = bool(
            spec.extra.get("skip_code_bundle") or spec.code.extra.get("skip_code_bundle")
        )
        code_uri = (spec.code.uri or "").strip()
        if skip_code_bundle or not code_uri:
            return

        local_code = Path(code_uri).expanduser()
        if not local_code.is_dir():
            return

        raw_extra_packages = spec.code.extra.get("extra_packages")
        extra_packages = raw_extra_packages if isinstance(raw_extra_packages, Mapping) else None
        raw_include_paths = spec.code.extra.get("include_paths")
        include_paths = list(raw_include_paths) if isinstance(raw_include_paths, (list, tuple)) else None
        raw_exclude_dirs = spec.code.extra.get("exclude_dirs")
        extra_exclude_dirs = list(raw_exclude_dirs) if isinstance(raw_exclude_dirs, (list, tuple)) else None
        raw_exclude_globs = spec.code.extra.get("exclude_globs")
        exclude_globs = list(raw_exclude_globs) if isinstance(raw_exclude_globs, (list, tuple)) else None

        bundle_bytes = pack_workspace_bundle(
            local_code,
            extra_packages=extra_packages,
            include_paths=include_paths,
            extra_exclude_dirs=extra_exclude_dirs,
            exclude_globs=exclude_globs,
        )
        if not bundle_bytes:
            return

        self._exec_checked(
            notebook,
            f"open({remote_tar!r}, 'wb').close()\n",
            timeout_sec=30.0,
        )
        chunk_step = max(3, (self.upload_raw_chunk_bytes // 3) * 3)
        for offset in range(0, len(bundle_bytes), chunk_step):
            chunk_b64 = base64.b64encode(bundle_bytes[offset : offset + chunk_step]).decode("ascii")
            chunk_code = (
                "import base64\n"
                f"with open({remote_tar!r}, 'ab') as fh:\n"
                f"    fh.write(base64.b64decode({chunk_b64!r}))\n"
            )
            self._exec_checked(notebook, chunk_code, timeout_sec=60.0)

        extract_code = (
            "import os, pathlib, tarfile\n"
            f"code_root = pathlib.Path({code_dir!r}).resolve()\n"
            f"with tarfile.open({remote_tar!r}, 'r:gz') as tf:\n"
            "    for member in tf.getmembers():\n"
            "        cleaned = str(member.name).replace('\\\\', '/').lstrip('/')\n"
            "        parts = pathlib.Path(cleaned).parts\n"
            "        if not cleaned or any(p in ('', '.', '..') for p in parts):\n"
            "            continue\n"
            "        target = (code_root / pathlib.Path(*parts)).resolve()\n"
            "        try:\n"
            "            target.relative_to(code_root)\n"
            "        except ValueError:\n"
            "            continue\n"
            "        if member.isdir():\n"
            "            target.mkdir(parents=True, exist_ok=True)\n"
            "        elif member.isfile():\n"
            "            target.parent.mkdir(parents=True, exist_ok=True)\n"
            "            src = tf.extractfile(member)\n"
            "            if src is not None:\n"
            "                target.write_bytes(src.read())\n"
            f"if os.path.exists({remote_tar!r}):\n"
            f"    os.remove({remote_tar!r})\n"
        )
        self._exec_checked(notebook, extract_code, timeout_sec=60.0)

    def _stage_rclone(
        self,
        *,
        notebook: ModelScopeNotebookInfo,
        spec: JobSpec,
        remote_root: str,
    ) -> str | None:
        raw_rclone_conf = spec.extra.get("rclone_conf")
        rclone_bytes: bytes | None = None
        if isinstance(raw_rclone_conf, bytes) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf
        elif isinstance(raw_rclone_conf, str) and raw_rclone_conf:
            rclone_bytes = raw_rclone_conf.encode("utf-8")
        else:
            rclone_override = (
                spec.extra.get("rclone_config_path")
                or spec.extra.get("rclone_config")
                or spec.extra.get("rclone_conf_path")
            )
            rclone_cfg_path = rclone_override if rclone_override is not None else self.rclone_config_path
            rclone_bytes = _read_rclone_conf(rclone_cfg_path)

        if not rclone_bytes:
            return None

        rclone_remote_path = f"{remote_root}/.rclone.conf"
        rclone_b64 = base64.b64encode(rclone_bytes).decode("ascii")
        stage_code = (
            "import base64, os\n"
            f"p = {rclone_remote_path!r}\n"
            "fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)\n"
            "with os.fdopen(fd, 'wb') as fh:\n"
            f"    fh.write(base64.b64decode({rclone_b64!r}))\n"
            "os.chmod(p, 0o600)\n"
        )
        self._exec_checked(notebook, stage_code, timeout_sec=30.0)
        return rclone_remote_path
