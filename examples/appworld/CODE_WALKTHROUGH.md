# Code walkthrough: AppWorld training adapter

The driver and JiuwenSwarm run in different Python processes and environments.
They share small JSON files under `AW_EDGETRL_TRACE_ROOT`. The driver owns
AppWorld and grading. JiuwenSwarm owns the agent, model calls, and tools.
EdgeTRL owns routing, action probabilities, rewards, and optimization.

## 1. `run_appworld.py`: entry and exit hooks

The added `if getattr(args, "edgetrl", False)` in `Episode.__init__` calls
`edgetrl_training.driver.prepare(self)`. `getattr` preserves compatibility
with callers that construct the old argument namespace. The exception handler
logs metadata failures without raising them into the agent.

At the end of `run_task`, the second conditional calls `finish(episode,
record)`. Its indentation is outside `with AppWorld(...) as world`, after
the original evaluator has populated `record['success']`. This matters both
for task correctness and because AppWorld freezes Python clocks while open.

The CLI adds optional observation/reporting flags. The outer loop builds
`task_rollouts = [(task_id, rollout) ...]`, then calls the ordinary `run_task`
for each entry. For multiple rollouts it changes only the session/output
identity and opens a fresh world. Invalid reporting stops the *outer* loop
after the completed task's result has been saved, with exit code 4.

The original `Episode.run`, `execute`, `should_continue`, `render_prompt`,
`chat_send`, and `chat_interrupt` implement the same behavior as before.

## 2. `edgetrl_training/driver.py`: cross-process manifest and reporting

`prepare` computes a group prefix and a unique training session ID. The
JiuwenSwarm conversation ID itself stays unchanged. `episode_dir(root,
conversation_id)` tells both processes where the manifest lives.

`instruction_header` collapses whitespace, replaces non-ASCII characters,
and caps the HTTP-header representation at 2,000 characters. The original
Unicode instruction remains in `task_instruction` for outcome reporting.

`group` is `{}` for a single rollout, or contains all three GRPO grouping
fields for K > 1. Keeping them together matches the existing backend parser.

`finish` sets the manifest inactive, fetches the backend's ordered call IDs,
loads the observer's trace, and calls `build_steps`. It sets `valid=False`
when the trace or driver has errors; a false AppWorld score alone does not
make a trace invalid. A model can fail the task and still supply usable RL
data if it finished normally.

`score = float(record['success'])` is authoritative task feedback. The agent's
claimed completion or final answer is not substituted for AppWorld's grade.

`request_json` serializes once before retrying. This ensures each retry sends
the same body and session ID. Network failures, 429, and 5xx are retried;
other 4xx errors are surfaced immediately. A 202 response is persisted as
accepted, and the read-only receipt endpoint is polled for final settlement.
Unresolved delivery remains visible in the ordinary task result.

## 3. `appworld_training/rail.py`: SDK lifecycle hooks

`AppWorldTrainingRail` inherits the SDK's `DeepAgentRail`. The extension loader
discovers that class and registers the methods it overrides.

- `init(agent)` calls `runtime.register()` once for the callback framework.
- `before_invoke(ctx)` reads `ctx.inputs.conversation_id`, binds its manifest,
  and saves the state in `ctx.extra`.
- `after_invoke(ctx)` removes the session binding.
- `after_tool_call(ctx)` looks up the same state using the SDK session and
  calls `runtime.tool_result`.
- `on_tool_exception(ctx)` records model-facing tool failure text through
  the same path.

These hooks do not replace `ctx.inputs`, call a stop method, register new
agent tools, or add messages. The separate `appworld_tools` rail handles the
earlier AppWorld tool allowlist.

## 4. `edgetrl_training/runtime.py`: the passive observer

There are two different identities here:

1. `_sessions[sdk_session_id]` identifies the AppWorld episode.
2. `_calls[llm_call_id]` identifies an individual model request within it.

`bind` reads the manifest only when it exists and is active. `_sessions` is
needed because SDK callbacks and streaming operations can run in child tasks:
changes to a child task's ContextVar do not propagate back to its parent.
The ContextVar is retained as a context-local fallback, while the SDK's
injected session provides the stable lookup key.

`register` attaches callbacks to `Runner.callback_framework`. Its `_registered`
identity guard prevents multiple agent instances from installing duplicates.

The input callback is registered as `callback_type='transform'` because it
adds metadata. Its return contract is `(args, kwargs)`. The explicit `session`
parameter consumes SDK callback injection so that object is not accidentally
passed to the model provider. It returns the original positional arguments
and copies kwargs/headers:

```python
headers = dict(kwargs.get('extra_headers') or {})
# Add episode ID, instruction, call ID, and training classification.
kwargs = {**kwargs, 'extra_headers': headers}
return args, kwargs
```

`get_current_llm_call_id()` returns the SDK identity shared by input and output
events for one call, including streaming child tasks. The observer does not
guess the current request using the most recent response or a tool counter.

SDK-marked compaction/suppressed calls receive `X-EdgeTRL-Trace-Type: side`.
The routing header remains `X-Turn-Type: main`; EdgeTRL's routing-side flag
has a different meaning and would force a local model. The new flag excludes
collection without changing normal model selection.

The output observer is an ordinary callback, not an output transform.
`LLM_INVOKE_OUTPUT` supplies a complete nonstreaming response;
`LLM_STREAM_COMPLETED` supplies a complete assembled streaming response.
`plain(result)` serializes a copy with `model_dump(mode='json')`. The SDK
continues with the original response object.

`tool_result` reads `ctx.inputs.tool_call.id` and calls the SDK's
`resolve_tool_result_text`. This captures the model-facing text, including
driver completion notes. It does not reuse the driver's truncated display
log or rewrite the result. Write failures are caught; missing data makes
post-episode validation fail rather than becoming an agent error message.

## 5. `edgetrl_training/trace.py`: join and validation

`write_json` writes a temporary file and replaces the target atomically.
Readers see a complete manifest/outcome. `append` writes one JSONL event
synchronously, with no await point that would let another SDK task interleave
its record. `plain` converts SDK Pydantic objects into serializable values.

`build_steps` builds dictionaries of requests, responses, and tool results.
It compares request order to the backend receipts, then enumerates those
receipts to get `turn_index`. For each response it walks the response's
declared tool-call IDs and joins their results. It never counts tool calls
to invent a model-turn index.

For example, request A can call tools X and Y, while request B only says
"done". The outcome contains two steps: A with results X/Y, B with `[]`.
Out-of-order tool completion does not alter their association.

Duplicate or missing responses, repeated backend requests for one SDK ID,
and unmatched tool IDs are errors. Invalid outcomes cannot enter training.
`edgetrl_training/__init__.py` is only the package marker.

## 6. EdgeTRL `proxy/server.py`: receipts and integrity

`ChatCompletionRequest` has two private Pydantic attributes. The HTTP handler
fills them from observer headers. Private attributes are not forwarded as
provider request-body fields.

At the existing main-turn counter, the backend excludes helper calls and
appends the call ID. Main requests are counted even if a particular request
does not yield a trainable sampled router action; router drafts can therefore
be a subset of the complete model trajectory.

`GET /admin/episode_trace/{session_id}` exposes receipt order, pending/finalized
state, training mode, and settlement details. The adapter uses it for joins
and to distinguish asynchronous acceptance from settlement.

Finalization compares an optional submitted `model_call_ids` list with the
receipts before settling a valid trajectory. Identical outcome re-delivery
still uses the existing idempotency check. Receipt memory is released when
the episode is finalized. Router action sampling and behavior probabilities
come from the existing backend; the frontend does not reconstruct them.

## 7. EdgeTRL `router/episode_outcome.py`: optional contract field

The new parser block accepts `model_call_ids`. It requires nonempty string
IDs, the same count as step results, and contiguous step indices. Valid
outcomes require unique IDs. Invalid outcomes can describe duplicate receipt
IDs so pending data can be discarded. Older clients omit the field and keep
the existing contract.

## 8. EdgeTRL `rewards/hindsight.py`: schema capacity

`_request_output` deep-copies the output schema and adjusts the array's
`maxItems` to `max(50, turn_count)`. A native agent can have more model turns
than its 50 Python-execution budget. `JSONDecoder.raw_decode` reads the
leading trajectory JSON even when a corrective retry appends prose.
Judge instructions, reward arithmetic, and exact index validation are unchanged.

## 9. Setup files

- `configs/aw_edgetrl.env`: machine paths/ports, shared trace root, adapter
  import path, and the isolated JiuwenSwarm home.
- `scripts/prepare_appworld_edgetrl.py`: creates the separate static backend
  config if absent, applies Tina's MCP settings in the isolated agent home,
  and installs/refreshes our two extensions. It does not launch training.
- `examples/appworld/appworld_tools/rail.py`: the earlier tool allowlist. Its
  compatibility fix filters unnamed MCP server descriptors from the named-card
  view before calling JiuwenSwarm's allowlist helper. The SDK's separate MCP
  registry still handles discovery.
- `scripts/prepare_appworld_training.py`: copies existing GRPO/REINFORCE++
  training settings into staged configs, gives them separate output paths,
  and refuses to overwrite an existing staged file. It does not activate them.
- `scripts/appworld_edgetrl.sh`: sources the dedicated environment and
  dispatches prepare, service, driver, and GPU-smoke commands.
- `scripts/smoke_appworld_gpu.py`: creates a new timestamped instance, runs
  one real episode and one epoch, waits for successful publication/reload,
  saves artifacts, and stops its dedicated services. Its terminal-reward
  configuration is explicitly a fast smoke rather than the hindsight setup.

## 10. Verification files

- `examples/appworld/tests/test_edgetrl_training.py`: checks the original
  Tina loop against a fixed replay, exact joins, child-task binding, helper
  classification, unchanged inputs, reporting, and retry behavior.
- `examples/appworld/tests/parity_replay.py`: real AppWorld/MCP/JiuwenSwarm
  comparison against a local scripted model, with observation off/on.
- EdgeTRL `tests/ut/test_router_action_collection.py`: verifies that helper
  classification preserves cloud routing while excluding training collection.
- EdgeTRL `tests/ut/test_router_episode_finalization.py`: verifies exact
  receipts, retry/order rejection, invalid-data exclusion, and idempotency.
- EdgeTRL `tests/ut/test_reward_evaluator_config.py`: verifies schema capacity
  above 50 turns, including corrective retries.
- `EDGETRL.md` and `TRAINING_ADAPTER.md`: setup/run instructions and the
  architecture/contract reference. This file explains how the code works.
