from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import yaml

from gpupie.accounts import describe_provider_accounts, init_google_account
from gpupie.mcp_server import GpupieMCPTools, run_mcp_server
from gpupie.models import CodeRef, JobSpec, JobState, ResourceReq, RoutingPlan
from gpupie.runtime import Runtime, build_runtime
from gpupie.service import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    install_service,
    service_status,
    uninstall_service,
)
from gpupie.smoke import run_provider_smoke
from gpupie.sweep import SweepResult, SweepRunner, SweepSpec, format_sweep_table
from gpupie.web import create_server, reap_all_providers


def _apply_checkpoint_flags(spec: JobSpec, args: argparse.Namespace) -> JobSpec:
    remote = getattr(args, "checkpoint_remote", None)
    interval = getattr(args, "checkpoint_interval", None)
    if remote is None and (interval is None or interval == 120):
        return spec
    extra = dict(spec.extra)
    if remote is not None:
        extra["checkpoint_remote"] = remote
        extra["checkpoint_sync_interval_sec"] = int(interval if interval is not None else 120)
    elif interval is not None:
        extra["checkpoint_sync_interval_sec"] = int(interval)
    return spec.model_copy(update={"extra": extra})


def _parse_param_scalar(raw: str) -> Any:
    text = raw.strip()
    if text == "":
        return ""
    parsed = yaml.safe_load(text)
    if isinstance(parsed, (int, float, bool, str)):
        return parsed
    return text


def _parse_params(raw_params: list[str] | None) -> dict[str, list[Any]]:
    matrix: dict[str, list[Any]] = {}
    for item in raw_params or []:
        if "=" not in item:
            raise SystemExit(f"Invalid --param '{item}', expected key=v1,v2,...")
        key, raw_values = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Invalid --param '{item}', empty key.")
        values = [_parse_param_scalar(part) for part in raw_values.split(",") if part.strip() != ""]
        if not values:
            raise SystemExit(f"Invalid --param '{item}', provide at least one value.")
        matrix[key] = values
    return matrix


def _load_spec_from_args(args: argparse.Namespace) -> JobSpec:
    if getattr(args, "spec", None):
        raw_text = Path(args.spec).expanduser().read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
        return _apply_checkpoint_flags(JobSpec.model_validate(data), args)

    if not getattr(args, "entry", None):
        raise SystemExit("Provide either --spec <file> or --entry <command>.")

    entry = shlex.split(args.entry)
    resource_kwargs: dict[str, Any] = {
        "gpu": args.gpu,
        "min_vram_gb": args.min_vram_gb,
    }
    if getattr(args, "cpu", None) is not None:
        resource_kwargs["cpu"] = args.cpu
    if getattr(args, "mem_gb", None) is not None:
        resource_kwargs["mem_gb"] = args.mem_gb
    if getattr(args, "gpus", None) is not None:
        resource_kwargs["gpus"] = args.gpus
    spec = JobSpec(
        kind=args.kind,
        entry=entry,
        code=CodeRef(uri=args.cwd),
        resources=ResourceReq(**resource_kwargs),
        est_minutes=args.est_minutes,
        max_minutes=args.max_minutes,
        checkpointable=args.checkpointable,
        urgency=args.urgency,
        trust_class=args.trust_class,
        allow=args.allow,
        deny=args.deny or [],
        max_cash_usd=args.max_cash_usd,
        outputs_dest=args.outputs_dest,
    )
    return _apply_checkpoint_flags(spec, args)


def _load_sweep_spec_from_args(args: argparse.Namespace) -> SweepSpec:
    cli_matrix = _parse_params(getattr(args, "params", None))
    if getattr(args, "sweep_file", None):
        raw_text = Path(args.sweep_file).expanduser().read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text)
        sweep_spec = SweepSpec.model_validate(data)
        updates: dict[str, Any] = {
            "base_spec": _apply_checkpoint_flags(sweep_spec.base_spec, args),
        }
        if cli_matrix:
            merged_matrix = dict(sweep_spec.matrix)
            merged_matrix.update(cli_matrix)
            updates["matrix"] = merged_matrix
        if args.name:
            updates["name"] = args.name
        if args.max_concurrency is not None:
            updates["max_concurrency"] = args.max_concurrency
        if args.fail_fast:
            updates["fail_fast"] = True
        if args.metric_regex is not None:
            updates["metric_regex"] = args.metric_regex
        if args.metric_key is not None:
            updates["metric_key"] = args.metric_key
        return sweep_spec.model_copy(update=updates)

    base_spec = _load_spec_from_args(args)
    return SweepSpec(
        name=args.name or "",
        base_spec=base_spec,
        matrix=cli_matrix,
        max_concurrency=args.max_concurrency if args.max_concurrency is not None else 8,
        fail_fast=bool(args.fail_fast),
        metric_regex=args.metric_regex,
        metric_key=args.metric_key,
    )


def _add_spec_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--spec", type=str, default=None)
    parser.add_argument("--entry", type=str, default=None)
    parser.add_argument("--cwd", type=str, default=".")
    parser.add_argument("--kind", type=str, default="batch")
    parser.add_argument("--gpu", type=str, default=None)
    parser.add_argument("--min-vram-gb", "--min-vram", dest="min_vram_gb", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=None)
    parser.add_argument("--mem-gb", dest="mem_gb", type=int, default=None)
    parser.add_argument("--gpus", type=int, default=None)
    parser.add_argument("--est-minutes", type=int, default=None)
    parser.add_argument("--max-minutes", type=int, default=60)
    parser.add_argument("--checkpointable", action="store_true")
    parser.add_argument("--urgency", choices=("batch", "interactive"), default="batch")
    parser.add_argument("--trust-class", choices=("private", "any"), default="private")
    parser.add_argument("--allow", nargs="*", default=None)
    parser.add_argument("--deny", nargs="*", default=None)
    parser.add_argument("--max-cash-usd", type=float, default=0.0)
    parser.add_argument("--outputs-dest", type=str, default=None)
    parser.add_argument("--checkpoint-remote", type=str, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=120)


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


_TERMINAL_JOB_STATES = {JobState.OK, JobState.FAILED, JobState.CANCELLED}


def _read_job_logs(rt: Runtime, job_id: str, tail: int) -> str:
    active_handles = getattr(rt.runner, "_active_handles", {})
    if job_id in active_handles:
        return rt.runner.logs(job_id, tail=tail)

    local_provider = rt.router.get_provider("local")
    runs_root = getattr(local_provider, "runs_root", None)
    if runs_root is not None:
        job_dir = Path(runs_root) / job_id
        if job_dir.is_dir():
            attempt_logs = sorted(
                job_dir.glob("attempt-*/output.log"),
                key=lambda p: (
                    int(p.parent.name.split("-", 1)[1])
                    if "-" in p.parent.name and p.parent.name.split("-", 1)[1].isdigit()
                    else 0
                ),
            )
            if attempt_logs and attempt_logs[-1].is_file():
                content = attempt_logs[-1].read_text(encoding="utf-8", errors="replace")
                if tail > 0:
                    return "\n".join(content.splitlines()[-tail:])
                return content

    return rt.runner.logs(job_id, tail=tail)


def _follow_job_logs(rt: Runtime, job_id: str, tail: int, interval: float) -> None:
    prev_lines: list[str] = []
    first_emit = True
    poll_sec = max(0.01, float(interval))

    def _emit_delta(text: str) -> None:
        nonlocal prev_lines, first_emit
        if not text:
            return
        lines = text.splitlines()
        if not lines:
            return
        if first_emit:
            start_idx = max(0, len(lines) - tail) if tail > 0 else 0
            for line in lines[start_idx:]:
                print(line, flush=True)
            prev_lines = lines
            first_emit = False
            return
        if len(lines) >= len(prev_lines) and lines[: len(prev_lines)] == prev_lines:
            new_lines = lines[len(prev_lines) :]
        else:
            new_lines = lines
        for line in new_lines:
            print(line, flush=True)
        prev_lines = lines

    try:
        while True:
            job = rt.ledger.get_job(job_id)
            _emit_delta(_read_job_logs(rt, job_id, tail=0))
            if job is None or job["state"] in _TERMINAL_JOB_STATES:
                _emit_delta(_read_job_logs(rt, job_id, tail=0))
                break
            time.sleep(poll_sec)
    except KeyboardInterrupt:
        pass


def _format_native_units(metered_by_unit: dict[str, Any]) -> str:
    if not metered_by_unit:
        return "-"
    parts = [f"{float(val):.3f} {unit}" for unit, val in sorted(metered_by_unit.items())]
    return ", ".join(parts)


def _format_spend_table(summary: dict[str, Any]) -> str:
    headers = ("provider", "est_usd", "actual_usd", "native_units", "source", "jobs", "events")
    providers = summary.get("providers") or {}
    rows: list[tuple[str, ...]] = []
    for name in sorted(providers):
        item = providers[name]
        est_usd = f"${float(item.get('est_usd', 0.0)):.4f}"
        actual_raw = item.get("actual_usd")
        actual_usd = f"${float(actual_raw):.4f}" if actual_raw is not None else "-"
        rows.append(
            (
                str(name),
                est_usd,
                actual_usd,
                _format_native_units(item.get("metered_by_unit") or {}),
                str(item.get("billing_source") or "none"),
                str(item.get("jobs_count", 0)),
                str(item.get("events_count", 0)),
            )
        )

    total_actual_raw = summary.get("actual_usd")
    total_row = (
        "TOTAL",
        f"${float(summary.get('est_usd', 0.0)):.4f}",
        f"${float(total_actual_raw):.4f}" if total_actual_raw is not None else "-",
        _format_native_units(summary.get("metered_by_unit") or {}),
        str(summary.get("billing_source") or "none"),
        str(summary.get("jobs_count", 0)),
        str(summary.get("events_count", 0)),
    )

    all_rows = [*rows, total_row]
    widths = [len(h) for h in headers]
    for row in all_rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(values: tuple[str, ...]) -> str:
        return "  ".join(val.ljust(widths[i]) for i, val in enumerate(values))

    sep = "  ".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep, *(_fmt_row(r) for r in rows), sep, _fmt_row(total_row)]
    return "\n".join(lines)


def _format_explain_table(plan: RoutingPlan) -> str:
    selected = plan.selected
    if selected is None:
        lines = ["Selected: none"]
    else:
        lines = [
            f"Selected: provider={selected.provider}  sku={selected.sku}  pool={selected.pool}  "
            f"shadow_cost_usd=${selected.shadow_cost_usd:.4f}  est_start_sec={selected.est_start_sec}"
        ]

    def _append_table(title: str, headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        widths = [len(header) for header in headers]
        for row in rows:
            for idx, cell in enumerate(row):
                widths[idx] = max(widths[idx], len(cell))

        def _fmt_row(values: tuple[str, ...]) -> str:
            return "  ".join(val.ljust(widths[i]) for i, val in enumerate(values))

        lines.extend([
            "", title, _fmt_row(headers), "  ".join("-" * w for w in widths),
            *(_fmt_row(row) for row in rows),
        ])

    if plan.quotes:
        _append_table(
            "Quotes",
            ("provider", "sku", "pool", "vram_gb", "shadow_usd", "est_cash", "start_s", "run_s", "score"),
            [
                (
                    quote.provider, quote.sku, quote.pool, str(quote.vram_gb),
                    f"${quote.shadow_cost_usd:.4f}", f"${quote.est_cash_usd:.4f}",
                    str(quote.est_start_sec), str(quote.est_run_sec), f"{quote.score:.4f}",
                )
                for quote in plan.quotes
            ],
        )
    if plan.rejects:
        _append_table(
            "Rejects",
            ("provider", "sku", "pool", "reason", "detail"),
            [
                (reject.provider, reject.sku or "-", reject.pool or "-", reject.reason.value, reject.detail)
                for reject in plan.rejects
            ],
        )
    action = plan.extra.get("recommended_action")
    if action:
        lines.extend(["", "Recommended Action", action["summary"]])
        lines.append(f"Top reasons: {', '.join(action['top_reasons'])}")
        lines.extend(
            f"- {suggestion['detail']} (hint: {suggestion['flag_hint']})"
            for suggestion in action["suggestions"]
        )
    return "\n".join(lines)


def _format_sweep_list_table(sweeps: list[dict[str, Any]]) -> str:
    headers = ("sweep_id", "name", "status", "progress", "failed", "updated_at")
    rows: list[tuple[str, ...]] = [
        (
            str(s.get("sweep_id", "")),
            str(s.get("name") or "-"),
            str(s.get("status", "")),
            f"{s.get('succeeded', 0)}/{s.get('total', 0)}",
            str(s.get("failed", 0)),
            str(s.get("updated_at") or "-"),
        )
        for s in sweeps
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(values: tuple[str, ...]) -> str:
        return "  ".join(val.ljust(widths[i]) for i, val in enumerate(values))

    lines = [
        _fmt_row(headers),
        "  ".join("-" * w for w in widths),
        *(_fmt_row(r) for r in rows),
    ]
    return "\n".join(lines)


def _format_account_table(accounts: list[dict[str, Any]]) -> str:
    columns = ("NAME", "TYPE", "SLOTS", "POOLS", "ACCOUNT SETTINGS")
    rows = [columns]
    for account in accounts:
        settings = ", ".join(
            f"{key}={value}" for key, value in account.items()
            if key not in {"name", "provider_type", "max_slots", "pools"} and value != ""
        )
        rows.append((account["name"], account["provider_type"], str(account["max_slots"]),
                     ", ".join(account["pools"]) or "-", settings or "-"))
    widths = [max(map(len, column)) for column in zip(*rows)]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gpm")
    parser.add_argument("--db", type=str, default=None)
    parser.add_argument("--pools", type=str, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p_submit = sub.add_parser("submit")
    _add_spec_flags(p_submit)

    p_run = sub.add_parser("run")
    _add_spec_flags(p_run)

    p_status = sub.add_parser("status")
    p_status.add_argument("job_id", type=str)

    p_logs = sub.add_parser("logs")
    p_logs.add_argument("job_id", type=str)
    p_logs.add_argument("--tail", type=int, default=200)
    p_logs.add_argument("-f", "--follow", action="store_true")
    p_logs.add_argument("--interval", type=float, default=1.5)

    p_cancel = sub.add_parser("cancel")
    p_cancel.add_argument("job_id", type=str)

    sub.add_parser("quota")
    sub.add_parser("reap")

    account = sub.add_parser("account").add_subparsers(dest="action", required=True)
    account.add_parser("list").add_argument("--table", action="store_true")
    init = account.add_parser("init")
    init.add_argument("alias")
    init.add_argument("--project", default="")
    init.add_argument("--base-dir")
    init.add_argument("--colab-cu", type=float, default=500.0)
    init.add_argument("--gcp-usd", type=float, default=100.0)
    init.add_argument("--instance", default="gpupie-l4")
    init.add_argument("--base-snapshot", default="gpupie-l4-base-snap")
    init.add_argument("--zone", default="us-central1-c")
    init.add_argument("--provisioning-model", choices=("SPOT", "STANDARD"), default="SPOT")
    init.add_argument("--no-colab", dest="include_colab", action="store_false")
    init.add_argument("--no-gcp", dest="include_gcp", action="store_false")
    init.add_argument("--yaml", action="store_true")

    p_spend = sub.add_parser("spend")
    p_spend.add_argument("--provider", type=str, default=None)
    p_spend.add_argument("--pool", type=str, default=None)
    p_spend.add_argument("--since", type=str, default=None)
    p_spend.add_argument("--until", type=str, default=None)
    p_spend.add_argument("--table", action="store_true")

    p_explain = sub.add_parser("explain")
    _add_spec_flags(p_explain)
    p_explain.add_argument("--table", action="store_true")

    p_sweep = sub.add_parser("sweep")
    _add_spec_flags(p_sweep)
    p_sweep.add_argument("--sweep-file", type=str, default=None)
    p_sweep.add_argument("--param", action="append", dest="params", default=None)
    p_sweep.add_argument("--name", type=str, default="")
    p_sweep.add_argument("--max-concurrency", type=int, default=None)
    p_sweep.add_argument("--fail-fast", action="store_true")
    p_sweep.add_argument("--metric-regex", type=str, default=None)
    p_sweep.add_argument("--metric-key", type=str, default=None)
    p_sweep.add_argument("--table", action="store_true")
    p_sweep.add_argument("--list", action="store_true", dest="list_sweeps")
    p_sweep.add_argument("--status", type=str, default=None, dest="sweep_status_id")
    p_sweep.add_argument("--limit", type=int, default=50)

    sub.add_parser("mcp")

    p_ui = sub.add_parser("ui")
    p_ui.add_argument("--host", type=str, default=DEFAULT_HOST)
    p_ui.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_ui.add_argument("--open", action="store_true")

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--provider", action="append", dest="providers", default=None)
    p_smoke.add_argument("--live", action="store_true")

    p_service = sub.add_parser("service")
    p_service.add_argument("action", choices=("install", "uninstall", "status"))
    p_service.add_argument("--host", type=str, default=DEFAULT_HOST)
    p_service.add_argument("--port", type=int, default=DEFAULT_PORT)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "account" and args.action == "init":
        try:
            account = init_google_account(
                args.alias, base_dir=args.base_dir, project=args.project, colab_cu=args.colab_cu,
                gcp_usd=args.gcp_usd, instance=args.instance, base_snapshot=args.base_snapshot,
                zone=args.zone, provisioning_model=args.provisioning_model,
                include_colab=args.include_colab, include_gcp=args.include_gcp,
            )
        except ValueError as exc:
            _print_json({"error": str(exc)})
            return 2
        if args.yaml:
            print(account["pools_yaml_snippet"], end="")
        else:
            _print_json(account)
        return 0

    if args.command == "mcp":
        run_mcp_server(db_path=args.db, pools_yaml=args.pools)
        return 0

    if args.command == "service":
        if args.action == "install":
            payload = install_service(host=args.host, port=args.port)
            _print_json(payload)
            return 0 if payload.get("installed") else 1
        if args.action == "uninstall":
            payload = uninstall_service()
            _print_json(payload)
            return 0 if payload.get("uninstalled") else 1
        payload = service_status(host=args.host, port=args.port)
        _print_json(payload)
        return 0

    rt = build_runtime(db_path=args.db, pools_yaml=args.pools)
    tools = GpupieMCPTools(rt)

    if args.command == "account":
        accounts = describe_provider_accounts(rt.providers, rt.ledger)
        if args.table:
            print(_format_account_table(accounts))
        else:
            _print_json(accounts)
        return 0

    if args.command == "submit":
        spec = _load_spec_from_args(args)
        plan = rt.router.explain(spec)
        rt.ledger.create_job(spec, state=JobState.QUEUED)
        _print_json({"job_id": spec.job_id, "state": JobState.QUEUED.value, "plan": plan.model_dump(mode="json")})
        return 0

    if args.command == "run":
        spec = _load_spec_from_args(args)
        result = rt.runner.run(spec)
        _print_json(result.model_dump(mode="json"))
        return 0 if result.status == "ok" else 1

    if args.command == "status":
        payload = tools.gpu_status(args.job_id)
        _print_json(payload)
        return 0 if payload.get("found") else 1

    if args.command == "logs":
        if args.follow:
            _follow_job_logs(rt, args.job_id, tail=args.tail, interval=args.interval)
        else:
            text = _read_job_logs(rt, args.job_id, tail=args.tail)
            print(text)
        return 0

    if args.command == "cancel":
        payload = tools.gpu_cancel(args.job_id)
        _print_json(payload)
        return 0 if payload.get("cancelled") else 1

    if args.command == "quota":
        _print_json(tools.gpu_quota())
        return 0

    if args.command == "spend":
        try:
            payload = tools.gpu_spend(
                provider=args.provider,
                pool=args.pool,
                since=args.since,
                until=args.until,
            )
        except ValueError as exc:
            _print_json({"error": str(exc)})
            return 2
        if args.table:
            print(_format_spend_table(payload))
        else:
            _print_json(payload)
        return 0

    if args.command == "reap":
        payload = reap_all_providers(rt)
        _print_json(payload)
        return 0 if not payload.get("errors") else 1

    if args.command == "explain":
        spec = _load_spec_from_args(args)
        plan = rt.router.explain(spec)
        if args.table:
            print(_format_explain_table(plan))
        else:
            _print_json(plan.model_dump(mode="json"))
        return 0

    if args.command == "sweep":
        if args.list_sweeps:
            sweeps = rt.ledger.list_sweeps(limit=args.limit)
            if args.table:
                print(_format_sweep_list_table(sweeps))
            else:
                _print_json({"sweeps": sweeps})
            return 0
        if args.sweep_status_id:
            sweep_row = rt.ledger.get_sweep(args.sweep_status_id)
            if sweep_row is None:
                _print_json({"sweep_id": args.sweep_status_id, "found": False})
                return 1
            if args.table and isinstance(sweep_row.get("result"), dict):
                print(format_sweep_table(SweepResult.model_validate(sweep_row["result"])))
            else:
                _print_json(sweep_row)
            return 0
        sweep_spec = _load_sweep_spec_from_args(args)
        sweep_result = SweepRunner(rt.runner).run(sweep_spec)
        if args.table:
            print(format_sweep_table(sweep_result))
        else:
            _print_json(sweep_result.model_dump(mode="json"))
        return 0 if sweep_result.failed == 0 else 1

    if args.command == "smoke":
        provider_names: list[str] | None = None
        if args.providers:
            parsed = [item.strip() for raw in args.providers for item in raw.split(",") if item.strip()]
            provider_names = parsed if parsed else None
        results = run_provider_smoke(rt, provider_names=provider_names, live=args.live)
        _print_json({"results": [r.model_dump(mode="json") for r in results]})
        return 0 if all(r.ok for r in results) else 1

    if args.command == "ui":
        server = create_server(rt, host=args.host, port=args.port)
        actual_host, actual_port = server.server_address[:2]
        url = f"http://{actual_host}:{actual_port}"
        print(f"gpupie dashboard listening on {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
