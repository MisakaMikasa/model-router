# Training adapter for Tina's driver

The adapter records native JiuwenSwarm requests and results, joins them to
EdgeTRL's sampled router decisions, and submits AppWorld's authoritative grade.
It does not replace the agent or feed judge feedback into its conversation.

The JiuwenSwarm GRPO and REINFORCE++ profiles use
`router.training.task_level_cost_weight: 0.5` and
`router.training.task_level_cost_ref: 0.20`. These override the older pool-2
template's $0.11 reference. The per-turn cost term is
`-0.5 * min(deployment_cost_usd / 0.20, 1.0)`, using frozen benchmark prices.
With task reward weight 1.0 and before caps, an additional success is worth
$0.40. The staged profiles and preparation script share these settings;
editing them does not activate training or change a running baseline.

EdgeTRL derives whether local generation is required from the existing routing
and training settings. Strict cloud-only task-level runs skip local policy
startup, shutdown polling, and restart. The router optimizer still uses the
configured inference Python environment. An unexpected local dispatch raises
an explicit error. The passive tool observer records only `after_tool_call`:
the SDK fires it after final failures too, so also observing
`on_tool_exception` would duplicate failed-tool results.

## Ownership and flow

```mermaid
flowchart TD
  D["Tina: run_appworld.py / Episode.run"] -->|chat.send, same prompt| J["JiuwenSwarm agent"]
  J -->|same model request body| H["ADD: runtime.request_headers"]
  H -->|episode + task + SDK call ID headers| E["EdgeTRL proxy / existing router"]
  E --> M["Existing model pool"]
  M -->|unchanged response| J
  J -->|native tool call| B["Tina: bridge.py"]
  B -->|main-thread execution| W["Clean AppWorld / world.execute"]
  W -->|same tool result| J
  J -. complete responses/tool results .-> T["ADD: passive trace.jsonl"]
  E -. ordered main-call receipts .-> R["ADD: GET /admin/episode_trace/SID"]
  W --> G["Tina: world.evaluate, then close world"]
  G --> A["ADD: driver.finish / exact join + outcome.json"]
  T --> A
  R --> A
  A -->|optional existing outcome POST| F["Existing EdgeTRL finalizer + hindsight rewards"]
  F --> Q["Existing GRPO groups / REINFORCE++ rounds"]
  Q --> O["Existing optimizer + checkpoint publication + restart"]
  O --> E
```

The earlier choice to replace Tina's HTTP routing gateway with EdgeTRL
changes model selection. That is separate from this adapter. The JiuwenSwarm
WebSocket gateway remains in the agent path.

## Changes in the driver repository

### `run_appworld.py`

Two optional hooks are added around the existing episode:

1. `Episode.__init__` writes a manifest before the first `chat.send`.
2. `run_task` reports only after `world.evaluate()` and after the AppWorld
   context manager has closed. AppWorld freezes process clocks while open;
   reporting outside that context also keeps network retry timers reliable.

The methods that execute Python, render prompts, forward WebSocket requests,
handle terminal events, continue unfinished tasks, and enforce budgets are
unchanged. A metadata preparation failure is logged and the agent continues.
After an episode, invalid data or unresolved reporting stops the outer
coordinator with exit code 4, after saving its ordinary `results.jsonl` row.

`--rollouts-per-task K` repeats the ordinary `run_task` call. Each opens a
fresh AppWorld world and uses a fresh JiuwenSwarm session. For K > 1, distinct
`rNNN` run/workspace/experiment subdirectories prevent rollouts overwriting
each other's files. `--skip-done` is rejected for observed runs so a partial
GRPO group cannot silently become a new collection.

### `edgetrl_training/driver.py`

`prepare` creates the cross-process manifest, keyed by a SHA-256 hash of the
unchanged JiuwenSwarm conversation ID. The separate training session ID is:

```
appworld:{run_label}:{collection_nonce}:{task_id}:r{rollout_index}:{uuid}
```

All K rollouts share the prefix before `:r...`, which the existing EdgeTRL
group gate recognizes. The manifest includes the full task instruction,
an ASCII single-line header representation, and optional group metadata.

`finish` marks the manifest inactive, fetches backend receipts, validates the
trace, and writes the exact outcome body. The score is
`float(record['success'])`, directly from AppWorld's grade. It is separate
from the agent's `complete_task` call: a completed episode can score zero.

The existing outcome fields are retained: session/task/instruction, score,
valid, truncated, stop_reason, indexed step_results, and optional group ID,
rollout index, and group size. `model_call_ids` is an optional additional
integrity check. Timeout, max-steps, and driver-error stops are truncated.
Chat/driver errors and trace-integrity errors invalidate the episode.

Network failures, HTTP 429, and 5xx retry the identical serialized payload
up to four times. Other 4xx responses stop delivery immediately. A 202
response is saved as **accepted**, then the read-only receipt endpoint is
polled until backend finalization completes. Acceptance is not settlement.
The driver allows 2,000 seconds for settlement. New training jobs, including
recovered jobs, use a 64,000-token judge budget and a hard 300-second deadline
per attempt. Three total attempts share the same budget across transport and
output-validation failures (initial attempt plus two retries).
If this times out, the exact payload remains available for diagnosis/retry.
This does not provide crash recovery of the backend's in-memory pending
action traces: resend to the same surviving backend process.

### `appworld_training/rail.py` and `edgetrl_training/runtime.py`

The rail uses the SDK's normal extension lifecycle. `before_invoke` binds a
manifest using the real conversation ID. `after_invoke` clears the binding.
It does nothing for sessions without an active manifest.

The low-level invoke/stream input transforms copy only request-local HTTP
headers, adding `X-Session-Id`, `X-Task-Instruction`, `X-Turn-Type`,
`X-EdgeTRL-Trace-Type`, and `X-EdgeTRL-Call-Id`. They preserve positional inputs, model request body,
existing headers, and the shared ModelClient configuration.

The SDK's `get_current_llm_call_id()` identifies each request across streaming
child tasks. Responses are observed at `LLM_INVOKE_OUTPUT` or
`LLM_STREAM_COMPLETED`, where a complete response is available. Individual
stream chunks are not treated as separate turns.

Calls marked `request_purpose` by the SDK (including compaction) and calls
under its observation-suppression scope are classified as `side` **for training
collection only**, using `X-EdgeTRL-Trace-Type`. The routing header remains
`X-Turn-Type: main`: EdgeTRL's existing routing-side flag forces local serving
and would change which model handles the call. Helpers still execute through
the normal router and are recorded separately. No helper operation is rejected
or disabled. Unmarked model calls within the bound main invocation count as
main calls. General/subagent execution remains disabled by the pre-existing
AppWorld-specific configuration.

Tool hooks use `resolve_tool_result_text`, the SDK helper for exactly the
text delivered to the model, and preserve tool-call IDs. Neither tool result
nor assistant response is replaced or truncated. Trace errors are logged
and detected at post-episode validation; they are not raised into the agent.

### `edgetrl_training/trace.py`

`build_steps` orders turns by **backend receipt order**. Each complete model
response becomes one step. All its tool results join by tool-call ID and
remain in the response's declared tool order, even if tools finish in a
different order. A text-only response becomes a step with `[]` environment
results. Tool execution count is never used as a turn index.

It rejects missing/duplicate responses, missing/duplicate/unknown tool IDs,
request-order gaps, and multiple backend receipts for one SDK call ID
(transparent HTTP retries). Invalid traces produce invalid outcomes and
cannot enter the training buffer. Their placeholder steps merely allow the
backend to dispose of pending state and release a group slot.

### Setup helpers

`configs/aw_edgetrl.env` exports the shared manifest directory and the Python
import path for our adapter. `prepare_appworld_edgetrl.py` installs/refreshes
our observer extension in the dedicated JiuwenSwarm home. The original
JiuwenSwarm source and site-packages are not patched.

The earlier `appworld_tools/rail.py` also has a compatibility fix: unnamed MCP
server descriptors are excluded from the named-card view before applying the
existing tool allowlist. MCP tool discovery still uses its separate server
registry. This repairs an earlier integration error, independently of training.

`prepare_appworld_training.py` stages a GRPO or REINFORCE++ config using the
existing EdgeTRL pool-2 template. It preserves this instance's serving/model
settings, leaves inference-model training off, sets the router output under
this instance's own `training/{method}`, and sets the desired rounds per
update. It refuses to overwrite an existing staged file. It does not replace
the active config or start services.

## Small backend additions

In `/home/r50058044/EdgeTRL-dev-router-opt`:

- `EdgeTRL/proxy/server.py` reads the SDK call-ID header into a Pydantic
  private attribute. At the existing main-turn counter increment, it appends
  that ID to the episode's ordered receipts. It does not forward the ID to
  downstream models or change router decisions. A read-only
  `GET /admin/episode_trace/{session_id}` exposes these receipts and
  finalization status. The helper classification flag excludes collection
  without changing the routing `turn_type`. Finalization checks optional call IDs before training,
  and releases the receipts when the episode is settled.
- `EdgeTRL/router/episode_outcome.py` accepts optional `model_call_ids` and
  validates their correspondence to contiguous step indices. Older clients
  omit the field and retain their existing contract.
- `EdgeTRL/rewards/hindsight.py` raises the structured-output schema's
  `maxItems` to the episode's model-turn count when it exceeds 50. Native
  JiuwenSwarm may have more model turns than Python calls. The reward formula,
  judge instructions, and strict turn-by-turn validation are unchanged.

Router action token IDs, behavior probabilities, policy versions, reward
settlement, group admission, batch building, GRPO/REINFORCE++ optimization,
checkpoint publication, and inference restarts all use existing EdgeTRL code.

## Run modes

First run `bash scripts/appworld_edgetrl.sh prepare` and restart the dedicated
agent. Use the startup order in `EDGETRL.md` (backend, driver/MCP, agent).

Static observation, with no outcome submission or optimizer:

```bash
bash scripts/appworld_edgetrl.sh run --dataset dev --limit 1 \
  --run-dir /data/r50058044/model-router-appworld/.e2e/aw-edgetrl/observe-dev \
  --edgetrl
```

Use observation mode for the static comparison baseline too. This supplies the
same task-instruction metadata to the router in both static and training runs;
the header pins the task goal in the classifier's state and can affect routing
relative to a run that omits it. Request bodies and Tina's agent logic remain
unchanged. The replay freezes model responses, so it validates agent behavior
rather than claiming that different routing systems make identical decisions.

Staged profiles already generated in this workspace:

```
/data/r50058044/EdgeTRL_appworld_jiuwenswarm_inst/conf/config.grpo.yaml
/data/r50058044/EdgeTRL_appworld_jiuwenswarm_inst/conf/config.reinforce_pp.yaml
```

They request one complete group/round per update for an initial smoke run.
Review them before an actual training run. To activate GRPO with the backend
stopped:

```bash
inst=/data/r50058044/EdgeTRL_appworld_jiuwenswarm_inst
cp -n "$inst/conf/config.yaml" "$inst/conf/config.static.yaml"
cp "$inst/conf/config.grpo.yaml" "$inst/conf/config.yaml"
bash scripts/appworld_edgetrl.sh start-backend
```

Then in the driver terminal, before starting the agent in another terminal:

```bash
bash scripts/appworld_edgetrl.sh run --dataset train --limit 1 \
  --run-dir /data/r50058044/model-router-appworld/.e2e/aw-edgetrl/grpo-smoke \
  --edgetrl --edgetrl-report --rollouts-per-task 4
```

For REINFORCE++, activate `config.reinforce_pp.yaml` and use
`--rollouts-per-task 1`. This does not provide validation that an actual
optimizer update succeeds on this GPU; that remains a separate live smoke.
Keep the existing driver timeouts; expected trainer pauses must fit within
them, otherwise the episode is marked truncated using Tina's usual behavior.

## Artifacts and tests

Each manifest directory under `.e2e/aw-edgetrl/episodes/<conversation_hash>/`
contains `manifest.json`, `trace.jsonl`, `validation.json`, `outcome.json`, and
optionally `delivery.json`/`reporting_error.json`. Ordinary driver results
retain their old fields and add one `edgetrl` reporting record.

Adapter unit tests:

```bash
/data/r50058044/envs/jiuwenswarm-appworld/bin/python -m unittest discover \
  -s examples/appworld/tests -v
```

Real CPU-only parity replay, with dedicated services stopped:

```bash
cd /data/r50058044/appworld-clean
/data/r50058044/envs/appworld-jiuwenswarm/bin/python \
  /data/r50058044/model-router-appworld/examples/appworld/tests/parity_replay.py
```

The local model script exercises multiple tool calls, a text-only final reply,
and completion with a deliberately failing task grade. It
compares model request bodies and task results with observation off/on. It
normalizes wall-clock timestamps, run-directory names, and the session-derived
coding-memory directory hash. No model/tool data is normalized. The fixed
WebSocket replay in the unit suite separately compares continuations against
Tina's original `08d8fee` implementation. A live early text-only reply can
receive multiple terminal/status events at different times; that pre-existing
continuation behavior is preserved rather than changed by this adapter.

The successful real replay report is at
`.e2e/aw-edgetrl/parity-replay-20261020-161053/report.json`:
three model requests, three Python calls (two in one model response), identical
request bodies after runtime-field normalization, identical completion/grade,
and a valid three-turn observed trace. The grade is deliberately zero because
the fake model reports failure instead of solving the task. All replay
services were stopped afterward.

No replay calls paid models or establishes task-solving accuracy. The existing
backend unit suite checks sampled-action joins, invalid-episode exclusion,
reward settlement, group gating, and idempotency, including the new receipts.
Final checks passed: six adapter tests and 48 backend tests. Both staged
profiles were accepted by EdgeTRL's actual Config loader. A live GPU smoke
also passed on 2026-10-20: one real AppWorld task passed, seven model decisions
trained for one REINFORCE++ epoch, and the actual server loaded/validated the
merged checkpoint and published policy version 1. Its artifact directory is
`.e2e/aw-edgetrl/gpu-smoke-20261020-180441/`. It used terminal-score rewards;
live hindsight judging and grouped GRPO remain separate checks. All smoke
services were stopped, and the original static config remains training-off.
