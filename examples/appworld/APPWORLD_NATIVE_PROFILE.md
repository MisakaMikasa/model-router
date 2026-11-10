# AppWorld prompt experiment

`AW_AGENT_PROFILE=appworld_native` selects an experimental AppWorld prompt in
the isolated JiuwenSwarm home. The default remains `tina`. Do not switch an
existing training collection midway: start a separate job/home for comparison.

The initial output limit is **10,000 completion tokens**, matching the old
AppWorld pipeline. This is not a fixed input length. The input consists of the
official instructions, ten examples, the current task, and its growing history.
There is no padding or new history truncation.

## Changes

* `agent_profile.py` renders AppWorld's own
  `experiments/prompts/react_code_agent/instructions.txt`, with the supervisor,
  task instruction, and app descriptions populated as in the old pipeline.
  Each example's Python block becomes one native tool call; its corresponding
  output becomes a tool result with the same example ID. Domain instructions
  and example code are preserved. Only the code-block transport instruction
  changes to the native tool contract.
* `run_appworld.py` writes `agent_profile.json` beside each task's events and
  atomically places a copy in the shared profile root before sending the task.
  The file records the source path/hash and conversation ID. A dedicated
  `AW_APPWORLD_PROFILE_ROOT` can be used; otherwise the existing shared
  `AW_EDGETRL_TRACE_ROOT` is used. This works without enabling training.
* `appworld_prompt/rail.py` installs a supported SDK context processor and uses
  the shared system-prompt builder to replace the generic coding prompt. It
  omits marked host runtime reminders and unwraps the initial task query. It
  seeds the ten demonstrations once into actual SDK context, preserving token
  accounting, subsequent assistant calls, tool results, errors and continuations.
  Examples are context only: they do not execute or become observed actions.
* `prepare_appworld_edgetrl.py` installs/enables this rail only for the selected
  profile. It sets the model's `max_completion_tokens` to
  `AW_MAX_COMPLETION_TOKENS` (default 10000). Setting only `max_tokens` would
  still encounter EdgeTRL's existing 16384-token cloud floor. Preparation saves
  the previous limit in `appworld_prompt_budget.json`; selecting `tina` and
  preparing again restores that previous limit and disables the prompt rail.
* `configs/aw_edgetrl.env` exposes those two options. No SDK, JiuwenSwarm,
  clean AppWorld, backend routing, training observer, temperature or retry
  implementation changes are required for this experiment.

For a **new isolated job**, export the profile before preparing and starting
its agent and driver (use the same job environment file for all commands):

```bash
export AW_AGENT_PROFILE=appworld_native
export AW_MAX_COMPLETION_TOKENS=10000
export AW_EDGETRL_ENV_FILE=/absolute/path/to/new-job/job.env
bash scripts/appworld_edgetrl.sh prepare
# Start that job's backend, driver and agent using the existing launch flow.
```

## Validation and limits

The October 22 trial artifacts live under `.e2e/aw-edgetrl/`:

* `appworld-native-capture-verification.json`: actual outgoing SDK requests,
  including the 10000-token limit, ten example pairs, unchanged tool schema,
  and byte-identical real conversation history after the first three actions.
* `appworld-native-matched-replays-20261022/report.json`: at 10000 tokens,
  the original generic prompt produced malformed JSON in both replays; the
  new AppWorld prompt produced valid tool calls in all three replays.
* `appworld-native-live-luna-20261022/`: real AppWorld tasks through the driver,
  MCP bridge and isolated JiuwenSwarm agent, with Luna fixed as the cloud model.
  A diagnostic relay forwards nonstreaming cloud requests and supplies SSE to
  the SDK, as the current backend does. This test bypasses router decisions,
  judge calls and training updates; it does not change the running jobs.
* `appworld-native-live-step7-text-20261022/`: the later failing live request
  converted to the old Python-block output format, at the same 10000-token cap.
* `appworld-native-live-step7-stream-20261022/`: a direct upstream streaming
  replay of the same native-tool request. It also exhausted the output cap
  with invalid arguments, so streaming alone is not a demonstrated fix.

**The prompt change is not a complete fix.** Later calls in the first live
task still repeated code and produced malformed JSON at the output limit.
Keep this profile opt-in; the trial does not establish a solution for a full
baseline or training run. See the experiment report in that artifact directory
for final task outcomes and timing.

Tests: `test_agent_profile.py` runs in the AppWorld environment;
`test_native_window.py` and existing `test_edgetrl_training.py` run in the
pinned JiuwenSwarm environment. These check example pairing, atomic handoff,
initial reminder handling, seeding once, unchanged real tool history, and
training/driver regression behavior.
