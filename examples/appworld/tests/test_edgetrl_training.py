"""Run with the pinned JiuwenSwarm Python and unittest (no router extension)."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edgetrl_training import runtime
from edgetrl_training.trace import build_steps, episode_dir, write_json
from edgetrl_training.driver import prepare, finish, request_json


class TraceTests(unittest.TestCase):
    def test_sdk_failed_tool_is_observed_once(self):
        from openjiuwen.core.single_agent.rail.base import (
            AgentCallbackContext, AgentCallbackEvent, ToolCallInputs, rail,
        )
        from appworld_training.rail import AppWorldTrainingRail

        observer = AppWorldTrainingRail()
        async def dispatch(event, ctx):
            if event is AgentCallbackEvent.AFTER_TOOL_CALL:
                await observer.after_tool_call(ctx)
            elif event is AgentCallbackEvent.ON_TOOL_EXCEPTION:
                await observer.on_tool_exception(ctx)

        class Tool:
            @rail(after=AgentCallbackEvent.AFTER_TOOL_CALL,
                  on_exception=AgentCallbackEvent.ON_TOOL_EXCEPTION)
            async def invoke(self, ctx):
                ctx.inputs.tool_msg = SimpleNamespace(content="Invalid tool arguments JSON")
                raise ValueError("Invalid tool arguments JSON")

        agent = SimpleNamespace(agent_callback_manager=SimpleNamespace(execute=dispatch))
        ctx = AgentCallbackContext(agent=agent, inputs=ToolCallInputs(
            tool_call=SimpleNamespace(id="failed-call"), tool_name="mcp_appworld_execute_python"))
        with tempfile.TemporaryDirectory() as directory:
            state = {"path": Path(directory)}
            ctx.extra["appworld_training"] = state
            with patch.object(runtime, "lookup", return_value=state):
                with self.assertRaisesRegex(ValueError, "Invalid tool arguments JSON"):
                    asyncio.run(Tool().invoke(ctx))
            events = [json.loads(line) for line in (Path(directory) / "trace.jsonl").read_text().splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["tool_call_id"], "failed-call")
        self.assertTrue(events[0]["agent_error"])

    def test_tina_agent_loop_matches_original_with_metadata_enabled(self):
        """Logical turns retain Tina's prompts/tools with explicit stream boundaries."""
        import subprocess
        from collections import deque
        import run_appworld as adapted
        source = subprocess.check_output(
            ["git", "show", "08d8fee:examples/appworld/run_appworld.py"],
            cwd=Path(__file__).resolve().parents[3], text=True)
        original = {"__file__": adapted.__file__, "__name__": "tina_replay_original"}
        exec(compile(source, adapted.__file__, "exec"), original)

        class World:
            def __init__(self):
                self.codes = []
            def execute(self, code):
                self.codes.append(code)
                return "observed " + code
            def task_completed(self):
                return "complete" in self.codes

        async def replay(episode_class, root, enabled):
            queue = deque()
            outputs, frames = [], []
            events = deque([
                {"type": "event", "event": "connection.ack"},
                {"type": "event", "event": "chat.tool_call", "payload": {"tool_call": {"name": "mcp_appworld_execute_python"}}, "code": "inspect"},
                {"type": "event", "event": "chat.final", "payload": {"content": "continue needed"}},
                {"type": "event", "event": "chat.tool_call", "payload": {"tool_call": {"name": "mcp_appworld_execute_python"}}, "code": "complete"},
                {"type": "event", "event": "chat.final", "payload": {"content": "done"}},
            ])
            if episode_class is adapted.Episode:
                # The original treats final as the turn boundary. The fixed
                # driver waits for the Gateway's actual processing boundary.
                wire_events = deque()
                wire_events.append(events.popleft())
                wire_events.append({"type": "event", "event": "chat.processing_status",
                                    "payload": {"is_processing": True}})
                while events:
                    event = events.popleft()
                    wire_events.append(event)
                    if event.get("event") == "chat.final":
                        wire_events.append({"type": "event", "event": "chat.processing_status",
                                            "payload": {"is_processing": False}})
                        if events:
                            wire_events.append({"type": "event", "event": "chat.processing_status",
                                                "payload": {"is_processing": True}})
                events = wire_events
            bridge = SimpleNamespace(received=0, activate=lambda: None, deactivate=lambda: None,
                                     next_call=lambda: queue.popleft() if queue else None)
            class Socket:
                async def __aenter__(self): return self
                async def __aexit__(self, *args): pass
                async def recv(self):
                    await asyncio.sleep(.001)
                    event = events.popleft()
                    if episode_class is adapted.Episode and event.get("type") == "event":
                        event.setdefault("payload", {})["session_id"] = "aw-nonce-task"
                        if event.get("event") != "connection.ack":
                            event["payload"][adapted.REQUEST_FIELD] = self.request_id
                            if event.get("event") == "chat.processing_status" and event["payload"].get("is_processing") is False:
                                event["payload"][adapted.FINISHED_FIELD] = True
                    code = event.pop("code", None)
                    if code:
                        bridge.received += 1
                        queue.append(SimpleNamespace(code=code, reply=outputs.append))
                    return json.dumps(event)
                async def send(self, text):
                    frame = json.loads(text)
                    if frame["method"] == adapted.PROBE_METHOD:
                        events.appendleft({"type": "res", "id": frame["id"], "ok": True,
                                           "payload": {"protocol": adapted.PROTOCOL, "build_id": adapted.BUILD_ID}})
                        return
                    self.request_id = frame["id"]
                    frame.pop("id")
                    frame["params"].pop("appworld_lifecycle_protocol", None)
                    frames.append(frame)
            args = SimpleNamespace(workspace_root=root, run_dir=root, run_label="same", max_steps=50,
                max_continuations=3, task_timeout_s=1800, completion_grace_s=90, interrupt_wait_s=60,
                gateway_url="ws://fake", mode="agent", edgetrl=enabled)
            world = World()
            # The same rendered Tina prompt enters both loops. Metadata setup
            # is supplied separately because this fixture has no real task.
            with patch("websockets.connect", return_value=Socket()), \
                 patch("edgetrl_training.driver.prepare", side_effect=lambda ep: None):
                episode = episode_class(args, bridge, world, "task", "nonce")
                await episode.run()
            return frames, outputs, world.codes, episode.continuations, episode.stop_reason, episode.final_text

        with tempfile.TemporaryDirectory() as root:
            with patch.object(adapted, "render_prompt", return_value="same Tina prompt"):
                original["render_prompt"] = lambda task: "same Tina prompt"
                # Episode.run reads world.task before rendering.
                World.task = object()
                expected = asyncio.run(replay(original["Episode"], root, False))
                actual = asyncio.run(replay(adapted.Episode, root, True))
            self.assertEqual(actual, expected)
            self.assertEqual(actual[2:], (["inspect", "complete"], 1, "completed", "done"))

    def test_multiple_tools_text_only_continuation_and_full_results(self):
        long_output = "x" * 12000
        events = [
            {"kind": "request", "call_id": "a", "turn_type": "main"},
            {"kind": "response", "call_id": "a", "turn_type": "main", "response": {
                "content": "two tools", "tool_calls": [{"id": "t1"}, {"id": "t2"}]}},
            {"kind": "tool", "tool_call_id": "t2", "output": long_output, "agent_error": False},
            {"kind": "tool", "tool_call_id": "t1", "output": "first", "agent_error": False},
            {"kind": "request", "call_id": "helper", "turn_type": "side"},
            {"kind": "response", "call_id": "helper", "turn_type": "side", "response": {"content": "summary"}},
            {"kind": "request", "call_id": "b", "turn_type": "main"},
            {"kind": "response", "call_id": "b", "turn_type": "main", "response": {"content": "done"}},
        ]
        steps, errors = build_steps(events, ["a", "b"])
        self.assertEqual(errors, [])
        self.assertEqual(len(steps), 2)
        results = json.loads(steps[0]["environment_output"])
        self.assertEqual([row["tool_call_id"] for row in results], ["t1", "t2"])
        self.assertEqual(results[1]["output"], long_output)
        self.assertEqual(steps[1]["environment_output"], "[]")
        for ids in (["a", "a", "b"], ["b", "a"], ["a"]):
            self.assertTrue(build_steps(events, ids)[1])

    def test_missing_and_duplicate_tool_results_invalidate_trace(self):
        events = [{"kind": "request", "call_id": "a", "turn_type": "main"},
                  {"kind": "response", "call_id": "a", "turn_type": "main",
                   "response": {"tool_calls": [{"id": "missing"}]}}]
        self.assertTrue(build_steps(events, ["a"])[1])

    def test_sdk_hooks_preserve_inputs_results_and_helper_calls(self):
        from openjiuwen.core.runner import Runner
        from openjiuwen.core.foundation.llm.call_scope import LlmCallScope
        from openjiuwen.core.foundation.llm.schema.message import AssistantMessage
        from openjiuwen.core.runner.callback.events import LLMCallEvents

        async def run(root):
            state = {"active": True, "session_id": "training-sid", "instruction_header": "goal"}
            path = episode_dir(root, "conversation")
            write_json(path / "manifest.json", state)
            session = SimpleNamespace(get_session_id=lambda: "sdk-session")
            runtime.unbind()
            async def child_task_bind():
                runtime.bind("conversation", session)
            with patch.dict("os.environ", {"AW_EDGETRL_TRACE_ROOT": root}):
                await asyncio.create_task(child_task_bind())
            self.assertIsNone(runtime._bound.get())
            self.assertIsNotNone(runtime.lookup(session))
            runtime.register()
            framework = Runner.callback_framework
            body = {"messages": [{"role": "user", "content": "unchanged"}],
                    "tools": [{"type": "function", "function": {"name": "python"}}],
                    "extra_headers": {"Existing": "preserved"}}
            before = deepcopy(body)
            response = AssistantMessage(content="same response")
            for event, output_event, kwargs in (
                (LLMCallEvents.LLM_INVOKE_INPUT, LLMCallEvents.LLM_INVOKE_OUTPUT, body),
                (LLMCallEvents.LLM_STREAM_INPUT, LLMCallEvents.LLM_STREAM_COMPLETED,
                 {**body, "request_purpose": "compaction"}),
            ):
                with LlmCallScope():
                    args, changed = await framework.trigger_transform(event, session=session, **kwargs)
                    self.assertEqual(args, ())
                    self.assertEqual({k: v for k, v in changed.items() if k != "extra_headers"},
                                     {k: v for k, v in kwargs.items() if k != "extra_headers"})
                    self.assertEqual(changed["extra_headers"]["X-Turn-Type"], "main")
                    self.assertEqual(changed["extra_headers"]["X-EdgeTRL-Trace-Type"],
                                     "side" if kwargs.get("request_purpose") else "main")
                    await framework.trigger(output_event, result=response)
            self.assertEqual(body, before)
            self.assertEqual(response.content, "same response")
            events = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
            ids = [event["call_id"] for event in events if event["kind"] == "request" and event["turn_type"] == "main"]
            self.assertFalse(build_steps(events, ids)[1])
            # A broken trace sink cannot raise into the model call.
            with patch.object(runtime, "append", side_effect=OSError("disk failure")):
                with LlmCallScope():
                    await runtime.request_headers(session=session, **body)
            runtime.unbind(session)
            args, untouched = await runtime.request_headers(**body)
            self.assertEqual(untouched, body)

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(run(root))

    def test_preparation_and_report_only_after_grade_with_exact_payload(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(edgetrl_trace_root=root, edgetrl_collection="run:nonce",
                rollouts_per_task=4, edgetrl_rollout_index=2, edgetrl_url="http://backend",
                edgetrl_report=True, edgetrl_settlement_timeout_s=2)
            episode = SimpleNamespace(args=args, session_id="aw-conversation", task_id="task",
                world=SimpleNamespace(task=SimpleNamespace(instruction="Unicode \u6d4b\u8bd5\n goal")))
            prepare(episode)
            path = episode.edgetrl_path
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertRegex(manifest["session_id"], r"^appworld:run:nonce:task:r2:[0-9a-f]+$")
            self.assertNotIn("\n", manifest["instruction_header"])
            (path / "trace.jsonl").write_text(json.dumps({"kind": "request", "call_id": "a", "turn_type": "main"}) + "\n" +
                json.dumps({"kind": "response", "call_id": "a", "turn_type": "main", "response": {"content": "done"}}) + "\n")
            record = {"success": True, "stop_reason": "completed", "chat_errors": [],
                      "driver_lifecycle": {"protocol": 1, "verified": True}}
            with patch("edgetrl_training.driver.request_json", side_effect=[
                (200, {"model_call_ids": ["a"], "task_level_online": True, "process_grpo": True}), (202, {"accepted": True}),
                (200, {"finalized": True, "settlement": {"samples_finalized": 1}}),
            ]) as request:
                finish(episode, record)
            self.assertTrue(record["edgetrl"]["ok"])
            payload = request.call_args_list[1].args[1]
            self.assertEqual(payload["score"], 1.0)
            self.assertEqual(payload["rollout_index"], 2)
            self.assertEqual(payload["model_call_ids"], ["a"])
            self.assertFalse(json.loads((path / "manifest.json").read_text())["active"])
            self.assertEqual(json.loads((path / "delivery.json").read_text())["state"], "settled")
            with patch("edgetrl_training.driver.write_json", side_effect=OSError("disk unavailable")):
                finish(episode, record)
            self.assertFalse(record["edgetrl"]["ok"])

    def test_settlement_progress_and_timeout_logs_keep_trace_validity_separate(self):
        for settles in [True, False]:
            with self.subTest(settles=settles), tempfile.TemporaryDirectory() as root:
                args = SimpleNamespace(edgetrl_trace_root=root, edgetrl_collection="run",
                    rollouts_per_task=1, edgetrl_rollout_index=0, edgetrl_url="http://backend",
                    edgetrl_report=True, edgetrl_settlement_timeout_s=70 if settles else 60)
                episode = SimpleNamespace(args=args, session_id="aw-conversation", task_id="task",
                    world=SimpleNamespace(task=SimpleNamespace(instruction="PRIVATE_TASK_INSTRUCTION")))
                prepare(episode)
                path = episode.edgetrl_path
                events = [{"kind": "request", "call_id": "a", "turn_type": "main"},
                          {"kind": "response", "call_id": "a", "turn_type": "main",
                           "response": {"content": "PRIVATE_MODEL_OUTPUT"}}]
                (path / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events))
                record = {"success": True, "stop_reason": "completed", "chat_errors": [],
                          "driver_lifecycle": {"protocol": 1, "verified": True}}
                pending = {"finalized": False, "pending": True, "model_call_ids": ["a"]}
                responses = [(200, {"model_call_ids": ["a"], "task_level_online": True,
                                    "process_grpo": False}), (202, {"accepted": True}),
                             (200, pending), (200, pending)]
                if settles:
                    responses.append((200, {"finalized": True, "settlement": {"samples_finalized": 1}}))
                clock = [0.0]
                def advance(_seconds):
                    clock[0] += 31
                with (patch("edgetrl_training.driver.request_json", side_effect=responses),
                      patch("edgetrl_training.driver.time.monotonic", side_effect=lambda: clock[0]),
                      patch("edgetrl_training.driver.time.sleep", side_effect=advance),
                      self.assertLogs("edgetrl_training.driver", level="INFO") as logs):
                    finish(episode, record)
                text = "\n".join(logs.output)
                self.assertIn("settlement accepted", text)
                self.assertIn("settlement waiting", text)
                self.assertIn("remaining_s=", text)
                self.assertNotIn("PRIVATE_", text)
                self.assertTrue(record["edgetrl"]["trace_valid"])
                self.assertEqual(record["edgetrl"]["ok"], settles)
                self.assertIn("settlement completed" if settles else "settlement timeout", text)
                if not settles:
                    self.assertIn("trace_valid=True", text)

    def test_complete_trace_with_unverified_lifecycle_is_not_a_valid_training_outcome(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(edgetrl_trace_root=root, edgetrl_collection="run", rollouts_per_task=1,
                edgetrl_rollout_index=0, edgetrl_url="http://backend", edgetrl_report=True)
            episode = SimpleNamespace(args=args, session_id="aw-session", task_id="task",
                                      world=SimpleNamespace(task=SimpleNamespace(instruction="task")))
            prepare(episode)
            events = [{"kind": "request", "call_id": "a", "turn_type": "main"},
                      {"kind": "response", "call_id": "a", "turn_type": "main", "response": {"content": "done"}}]
            (episode.edgetrl_path / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            record = {"success": False, "official_success": True, "stop_reason": "completed", "chat_errors": [],
                      "driver_lifecycle": {"protocol": 1, "verified": False}}
            with patch("edgetrl_training.driver.request_json", side_effect=[
                (200, {"model_call_ids": ["a"], "task_level_online": True, "process_grpo": False}),
                (200, {"samples_finalized": 0}),
            ]) as request:
                finish(episode, record)
            self.assertFalse(request.call_args_list[1].args[1]["valid"])
            self.assertEqual(request.call_args_list[1].args[1]["score"], 1.0)
            self.assertFalse(record["edgetrl"]["ok"])
            self.assertIn("unverified driver lifecycle", record["edgetrl"]["errors"])

    def test_http_delivery_retries_identical_body_and_stops_on_permanent_error(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading
        requests = []
        statuses = [429, 503, 200, 400]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_POST(self):
                requests.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(statuses.pop(0))
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/admin/episode_outcome"
            payload = {"session_id": "same-session", "task_instruction": "\u6d4b\u8bd5"}
            with patch("edgetrl_training.driver.time.sleep"):
                self.assertEqual(request_json(url, payload), (200, {"ok": True}))
            self.assertEqual(requests, [requests[0]] * 3)
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                request_json(url, payload)
            self.assertEqual(len(requests), 4)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
