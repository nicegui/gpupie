# gpupie

A quota-aware GPU batch job router with a SQLite event ledger, shadow-price routing, and failure classification.

Submit a job with resource requirements and a cash budget. gpupie ranks provider quotes against quota balances, slot availability, cooldowns, and resource limits. Shadow prices account for the value of scarce quota when comparing routes. The ledger records jobs, attempts, usage, and spend.

Use the `gpm` CLI, the local Web UI (`gpm ui`), or the non-blocking FastMCP server (`gpm mcp`). MCP job submission returns a job ID immediately, so clients can poll status and fetch logs while the job runs.

## Supported providers

| Provider | Execution backend |
| --- | --- |
| `local` | Processes on the current machine. |
| `ssh_host` | A host reachable through SSH, enabled by `GPUPIE_SSH_HOST`. |
| `colab` | Google Colab runtimes through the Colab MCP API, using Google application default credentials. |
| `kaggle` | Kaggle kernels through the Kaggle CLI, using Kaggle credentials. |
| `modal` | Modal jobs through the optional Modal SDK and Modal credentials. |
| `modelscope` | ModelScope notebook sessions through `ego-browser`, using an authenticated browser session. |
| `hf_jobs` | Hugging Face Jobs through the `hf` CLI, using a Hugging Face token. |
| `gcp_vm` | Google Compute Engine VMs through `gcloud` and SSH. |

Remote providers require their respective accounts, credentials, and client tools. Install Modal support with `python -m pip install -e '.[modal]'`.

## Quickstart

Requires Python 3.11 or later. Clone the repository and install gpupie in a virtual environment:

```bash
git clone https://github.com/nicegui/gpupie.git
cd gpupie
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Inspect quota, preview a route, and run a local job:

```bash
gpm quota
gpm explain --entry "python -c 'print(1)'" --allow local --table
gpm run --entry "python -c 'print(1)'" --allow local
```

The routing preview selects `local`. The run returns JSON with the job ID and result. No pool configuration is required for local execution.

Start the dashboard at `http://127.0.0.1:7865`:

```bash
gpm ui --open
```

For an MCP client, configure `gpm` as the server command with `mcp` as its argument. `gpm mcp` uses stdio transport. It exposes submission, status, bounded waits, logs, cancellation, artifacts, quota, routing explanations, sweeps, and spend tools.

## Configuration

Copy [pools.example.yaml](pools.example.yaml) to the default configuration location:

```bash
mkdir -p ~/.config/gpupie
cp pools.example.yaml ~/.config/gpupie/pools.yaml
```

Adjust the example balances to match your accounts. Each pool names a provider and defines quota units, granted quota, a safety cap, cash-equivalent rates, and demand estimates for shadow prices. The `slots` mapping sets provider concurrency limits. Pool balances are stored in SQLite, and loading configuration preserves recorded usage. A `local-default` pool is created automatically when missing.

Use environment variables to select paths and configure providers:

| Variable | Purpose or default |
| --- | --- |
| `GPUPIE_DB` | SQLite ledger path. Defaults to `~/.local/share/gpupie/ledger.db`. |
| `GPUPIE_POOLS` | Pool YAML path. Defaults to `~/.config/gpupie/pools.yaml` when present. |
| `GPUPIE_RCLONE_CONFIG` | rclone configuration for providers that stage data or outputs. Falls back to `RCLONE_CONFIG`. |
| `GPUPIE_SSH_HOST` | SSH target, such as `user@gpu-box`. Enables the `ssh_host` provider and creates its pool when missing. |
| `GPUPIE_SSH_PORT` | Optional SSH port. |
| `GPUPIE_SSH_GPU`, `GPUPIE_SSH_VRAM_GB` | SSH host GPU description. Defaults to `rtx3060` and `12`. |
| `GPUPIE_SSH_CPU_CORES`, `GPUPIE_SSH_MEM_GB` | SSH host CPU and memory capacity. Defaults to `8` and `16`. |
| `GPUPIE_SSH_POOL`, `GPUPIE_SSH_SKU`, `GPUPIE_SSH_MAX_SLOTS` | SSH pool, SKU, and concurrency. Defaults to `ssh-free`, `ssh-gpu`, and `1`. |
| `GPUPIE_SSH_PATH_PREFIX` | Prefix for the remote `PATH`, such as `/opt/envs/ml/.venv/bin`. |
| `GPUPIE_GCP_PROJECT`, `GPUPIE_GCP_ZONE`, `GPUPIE_GCP_INSTANCE` | GCP target. Defaults to `my-gcp-project`, `us-central1-c`, and `gpupie-l4`. |
| `GPUPIE_GCP_BASE_SNAPSHOT` | Base snapshot for VM creation. Defaults to `gpupie-l4-base-snap`. |
| `GPUPIE_GCP_AUTO_STOP` | Stop the GCP VM after a job. Defaults to `true`. |
| `GPUPIE_GCP_ROAMING`, `GPUPIE_GCP_CANDIDATE_ZONES`, `GPUPIE_GCP_PROVISIONING_MODEL` | Control GCP zone roaming, candidate zones, and provisioning model. |
| `GPUPIE_GCP_BILLING_BQ_TABLE` | Optional BigQuery billing export table for GCP spend reconciliation. |
| `GPUPIE_COLAB_TOKEN_CACHE` | Colab token cache path. Defaults to `~/.cache/gpupie/colab_access_token.json`. |
| `GPUPIE_MODELSCOPE_SPACE_ID` | ModelScope notebook space ID. |

Provider credentials also use native settings, such as `HF_TOKEN`, `KAGGLE_USERNAME` and `KAGGLE_KEY`, or Google application default credentials. Configure these for the providers you use.

The global `--db` and `--pools` flags override their environment variables. Put them before the subcommand:

```bash
gpm --pools ./pools.example.yaml --db ./ledger.db quota
```

Local run files and collected outputs default to `~/.local/share/gpupie/runs` and `~/.local/share/gpupie/outputs`.

## Multi-account configuration

Give each Google AI Ultra account its own Google Cloud configuration directory. Run the following commands with your project IDs.

```bash
gpm account init ultra1 --project my-project-1
gpm account init ultra2 --project my-project-2
```

Each command creates a private directory and prints JSON. Run the returned `login_commands` for the corresponding Google account. Use `--yaml` to print just the configuration. Merge entries under the existing `pools`, `providers`, and `slots` keys, or copy [pools.multi-account.example.yaml](pools.multi-account.example.yaml) to `~/.config/gpupie/pools.yaml`. Adjust project IDs, VM settings, CU grants, and USD budgets. The example disables the default Google providers so only the two named accounts serve Google jobs.

```bash
gpm account list --table
gpm explain --entry 'python train.py' --gpu l4 --allow colab
gpm smoke --provider colab-ultra2
gpm spend --provider colab --table
```

`--allow colab` considers every Colab instance. Add `--deny colab-ultra2` to exclude one or use `--allow colab-ultra2` to pin the job. Smoke and spend filters accept the same family and instance names. Each instance has its own pool and slot limit. For additional SSH nodes, use `type: ssh_host` and set `host` on each entry.

## CLI commands

| Command | Behavior |
| --- | --- |
| `gpm submit` | Queue a job and return its job ID and routing plan. A running Web UI queue scheduler can execute queued jobs. |
| `gpm run` | Submit and execute a job synchronously through the router. |
| `gpm status <job_id>` | Show job and attempt status. |
| `gpm logs <job_id> [--tail N] [-f]` | Read logs from the latest attempt, optionally following updates. |
| `gpm cancel <job_id>` | Request cancellation of a queued or running job. |
| `gpm quota` | Show pool balances, slots, cooldowns, and circuit breakers. |
| `gpm spend [--table]` | Summarize estimated and reconciled spend, with optional provider, pool, and time filters. |
| `gpm explain [--table]` | Preview routing with ranked quotes and rejection reasons. Outputs JSON by default. |
| `gpm sweep` | Run parameter combinations. Use `--list` or `--status <sweep_id>` to inspect stored sweeps. |
| `gpm smoke [--provider NAME] [--live]` | Probe provider capabilities and usage reconciliation. Add `--live` to launch smoke jobs. |
| `gpm reap` | Reap orphaned provider resources and reconcile stale slots. |
| `gpm ui [--open] [--host HOST] [--port PORT]` | Start the local Web UI and its queue scheduler. |
| `gpm mcp` | Start the non-blocking FastMCP server over stdio. |
| `gpm service install\|uninstall\|status` | Manage the Web UI as a macOS LaunchAgent. |

For `submit`, `run`, and `explain`, provide `--entry '<command>'` or `--spec <yaml-or-json-file>`. Resource and routing flags include `--gpu`, `--min-vram-gb`, `--cpu`, `--mem-gb`, `--gpus`, `--allow`, `--deny`, and `--max-cash-usd`. The cash budget defaults to `0.0`.

Run `gpm <command> --help` for all options. The `gpupie` executable is an alias for `gpm`.

## Development

```bash
python -m pip install -e '.[dev]'
pytest
```

## License

[MIT](LICENSE). Copyright (c) 2026 nicegui.
