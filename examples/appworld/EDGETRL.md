# AppWorld through JiuwenSwarm and EdgeTRL

Tina's AppWorld driver and MCP bridge are reused. EdgeTRL replaces the
model-router gateway: it selects the tier, invokes the downstream model,
and owns router training through the optional outcome adapter.
AppWorld's engine checkout is unmodified.

## Prepared setup

- Driver repository: `/data/r50058044/model-router-appworld`, `appworld-eval`
  based on `08d8fee` (local integration changes are uncommitted).
- JiuwenSwarm source: `/data/r50058044/jiuwenswarm-appworld`, revision
  `6f09530627ae8a40c4150457b192125289cfd475`, version `workswarm 0.2.5b1`.
  This matches the clean source revision available in Tina's checkout.
- JiuwenSwarm environment: `/data/r50058044/envs/jiuwenswarm-appworld`,
  installed with `uv sync --frozen --no-dev` from that source's lockfile.
- AppWorld engine: `/data/r50058044/appworld-clean`.
- AppWorld environment: `/data/r50058044/envs/appworld-jiuwenswarm`.
  Keep `pydantic==2.13.5` for AppWorld's datetime patch.
- EdgeTRL code: `/home/r50058044/EdgeTRL-dev-router-opt`.
- New EdgeTRL instance: `/data/r50058044/EdgeTRL_appworld_jiuwenswarm_inst`.
  Uses pool-2 models and the base Qwen3.5-0.8B router. Both agent and router
  weight training are disabled. No previous instance or checkpoint is reused.
- JiuwenSwarm model endpoint: `http://127.0.0.1:37711/v1` (EdgeTRL).
- JiuwenSwarm WebSocket: `ws://127.0.0.1:29001/tui`.
- MCP endpoint: `http://127.0.0.1:8790/mcp` (the AppWorld driver).

Machine paths and ports are in `configs/aw_edgetrl.env`. Run helpers with:

```bash
cd /data/r50058044/model-router-appworld
bash scripts/appworld_edgetrl.sh prepare
```

`prepare` preserves an existing backend config. Edit the generated backend
YAML directly if changing its GPU or ports after initial preparation.
The initial GPU is 0; backend services have not been launched.

The dedicated JiuwenSwarm home is under `.e2e/aw-edgetrl/jw-home`.
Tina's MCP and loop settings are applied there. The `appworld_tools` extension
restricts tool discovery and execution to `mcp_appworld_execute_python`,
replacing her gateway's `keep_tools` filter. Image capability probing is off
because these tasks use text and Python execution only.

## Static smoke run (not executed yet)

First set `CLOUD_API_KEY` using your existing OpenRouter credentials. Backend
startup loads only the router for this strict cloud-only configuration.
EdgeTRL infers this from the existing NONE tier, strict fallback handling,
disabled privacy enforcement, and disabled policy training/skill evolution.
Task-level router training also skips the local generation server. Existing
local-tier, privacy, fallback, and local-shadow reward configurations retain it.
No additional inference-enabled flag or driver startup logic is needed.

```bash
cd /data/r50058044/model-router-appworld
bash scripts/appworld_edgetrl.sh start-backend
```

Then start the driver in another terminal. This starts MCP before JiuwenSwarm
connects, as required by Tina's integration:

```bash
cd /data/r50058044/model-router-appworld
bash scripts/appworld_edgetrl.sh run --dataset dev --limit 2 \
  --run-dir /data/r50058044/model-router-appworld/.e2e/aw-edgetrl/smoke-dev
```

While that driver waits for the gateway, start the agent in another terminal:

```bash
cd /data/r50058044/model-router-appworld
bash scripts/appworld_edgetrl.sh start-agent
```

After a run, stop the agent before opening another driver's MCP bridge:

```bash
bash scripts/appworld_edgetrl.sh stop-agent
bash scripts/appworld_edgetrl.sh stop-backend
```

No wrapper invokes Tina's `appworld_exp.sh` or starts her routing gateway.
Her summary tool expects gateway-specific decision logs; use the driver
grades plus EdgeTRL's `runtime/routing_turns.jsonl` for this setup.

## Optional training adapter

See [TRAINING_ADAPTER.md](TRAINING_ADAPTER.md) for the implementation,
artifact formats, preservation contract, activation commands, and validation.

Use `--edgetrl` to record and validate an episode against backend request
receipts. Add `--edgetrl-report` to submit its outcome to a training-enabled
backend. Both are off by default. A static backend supports observation;
it does not collect sampled training actions or run an optimizer.

The `appworld_training` extension is installed by `prepare`. It activates
only for driver-created episode manifests in `AW_EDGETRL_TRACE_ROOT`.
Restart the dedicated agent after installing/updating extensions.

## One-update live GPU smoke

With the dedicated services stopped:

```bash
cd /data/r50058044/model-router-appworld
bash scripts/appworld_edgetrl.sh smoke-gpu --gpu 1
```

`scripts/smoke_appworld_gpu.py` creates a separate backend instance under a
timestamped `.e2e/aw-edgetrl/gpu-smoke-*` directory. It runs one real training
task (`287e338_1` by default), collects its native agent/model/tool trace,
submits its grade, and waits for one REINFORCE++ epoch to be published and
loaded by the serving router. Services are stopped afterward. The existing
static instance's config and dynamic model pointer are untouched.

This quick configuration uses terminal-score rewards instead of hindsight
judging and one round per update; the unused local model config is retained
but its serving process is skipped by EdgeTRL's cloud-only check;
the cloud tier mapping and agent code are unchanged. The episode has a
12-execution/240-second budget. An unfinished episode cannot count as a
successful training smoke. Cold vLLM startup and checkpoint reload can take
longer than the actual optimizer step.

The script uses `CLOUD_API_KEY`, or the existing documented
`~/.openrouter_key` file, without writing the key into artifacts. Inspect
`report.json`, `driver.log`, and `backend/logs/proxy_server.log` in its printed
artifact directory for the result.

## Deferred full baseline

`scripts/run_appworld_baseline_when_free.py` waits for a GPU with at least
36 GiB free, utilization at most 10%, and no compute processes, sustained for
one minute. The wrapper action is `baseline-when-free --run-dir ABSOLUTE_DIR`.
It preserves the base router, cloud models, and normal episode limits, runs
all 168 test_normal tasks with observation and no training/reporting, and
cleans up its dedicated services afterward. It creates a separate backend
instance instead of modifying the existing static instance.

The current queued job is recorded in `.e2e/aw-edgetrl/baseline-job.json`.
Its run directory contains `status.json` with GPU/phase/progress information
and `watcher.log`. The user-requested job was detached on 2026-10-20 at
19:49 UTC and continues monitoring independently of the terminal.

`training-when-free --run-dir ABSOLUTE_DIR` uses the same GPU eligibility
checks to run one pass over the 90 `train` tasks with REINFORCE++. It starts
from the base router, uses hindsight rewards, cost weight 0.5 / reference
$0.20, ten episodes per update, and the staged optimizer defaults (three
epochs, learning rate 5e-6). Final completion waits for nine published updates.
It records `.e2e/aw-edgetrl/reinforce-pp-job.json`.

The baseline and training jobs have separate job locks and share a per-GPU
reservation held for their entire lifetimes. They can run concurrently only
on distinct free GPUs. Each creates an isolated agent home, workspace, trace
root, temporary directory, and backend instance. The training service ports
are the baseline ports plus 100. `job.env` selects these settings through
`AW_EDGETRL_ENV_FILE`; it never contains the cloud API key.

GPU 2 has a user-requested exception: it is eligible when `nvidia-smi`
reports strictly less than 2,048 MiB used and at least 36 GiB free, even with
existing compute processes or 100% utilization from the stale workers.
The one-minute stability window and atomic per-GPU reservation still apply.
Other GPUs retain the idle/no-compute-process rule. Eligibility is checked
again after acquiring the reservation, immediately before preparing services.

Per-job `TMPDIR` uses `/data/r50058044/.tmp/aw-<hash>` instead of the long
experiment directory: vLLM appends a UUID Unix socket name, whose complete
path must fit within 107 bytes. The isolation test binds a real Unix socket
under each job's temporary directory. `--gpu N` optionally pins a watcher
to one device without changing eligibility or reservation checks.
`--gpu N --start-now` skips only the stability delay for an explicitly
requested immediate launch; memory eligibility and reservation still apply.
Both jobs configure the vLLM router with eager execution, one concurrent
sequence and a 2,048-token prefill batch. This reduces compiled startup work
and also applies when the router restarts after training updates. The model,
routing sampling parameters, and cloud pool stay the same.

For a completed REINFORCE++ merge that failed serving validation specifically
because GPU memory was claimed by another process, queue recovery with:

```bash
bash scripts/appworld_edgetrl.sh training-when-free \
  --resume-run /absolute/path/to/failed-training-run \
  --run-dir /absolute/path/to/new-continuation-run
```

Recovery checks contiguous completed update metrics, settled episode grades,
the memory-collision error, and complete safetensors shards. It preserves the
quarantined candidate, links it under its original `merged-vN` name in the
new run, and restores that policy version through the existing trainer.
The first recovery here starts from version 2, skips 20 valid graded tasks,
and reruns the invalid 21st task as the first of 70 remaining tasks. It waits
for seven further updates, ending at version 9. It uses the same per-update
fresh optimizer lifecycle as ordinary training. Earlier batches are not
replayed. After the recovered service returns a valid five-action probability
distribution, `recovery_publication.json` records publication; until then the
candidate remains staged. The original run's dynamic pointer stays untouched.

## Verification performed

- AppWorld imports, dataset split counts, and driver CLI help.
- EdgeTRL's actual Config loader accepts the new static instance.
- JiuwenSwarm's extension loader imports the allowlist; allowed calls pass,
  while other tools are hidden and execution is rejected.
- JiuwenSwarm services start and the Gateway WebSocket acknowledges a ping,
  with a temporary MCP bridge listening. Services were stopped afterward.
- CPU-only scripted integration replay is available in
  `tests/parity_replay.py`; it uses real AppWorld, MCP, and JiuwenSwarm with a
  local fake model endpoint. It does not measure task-solving quality.
- Live GPU smoke passed on 2026-10-20: task `287e338_1` passed, seven model
  decisions trained for one REINFORCE++ epoch, and the merged router loaded
  and published as policy version 1. This used terminal-score rewards rather
  than hindsight judging. See
  `.e2e/aw-edgetrl/gpu-smoke-20261020-180441/README.md`. All smoke services
  were stopped; the original static instance remains unchanged.
