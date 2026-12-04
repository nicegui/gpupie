# gpupie (GPU Magpie)

Quota-aware personal GPU batch job router with a SQLite event ledger, shadow-price routing, failure classification, `LocalProvider`, `gpm` CLI, and non-blocking FastMCP server.

## Quickstart

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
.venv/bin/gpm quota
.venv/bin/gpm explain --entry "python3 -c 'print(1)'"
.venv/bin/gpm run --entry "python3 -c 'print(1)'"
```

## CLI Commands

- `gpm submit` — enqueue a job spec and return its `job_id` + routing plan
- `gpm run` — submit and execute a job synchronously through the router
- `gpm status <job_id>` — inspect job and attempt status
- `gpm logs <job_id> [--tail N]` — read tail logs from the latest attempt
- `gpm cancel <job_id>` — cancel a queued or running job
- `gpm quota` — display pool balances, slots, and active cooldowns
- `gpm explain` — dry-run routing and show ranked quotes + machine-readable rejects
- `gpm mcp` — start the non-blocking stdio FastMCP server
