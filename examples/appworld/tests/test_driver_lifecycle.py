"""Exercise turn boundaries over a real local WebSocket, without paid models."""
import asyncio
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_appworld as driver


async def accept_probe(ws):
    probe = json.loads(await ws.recv())
    assert probe["method"] == driver.PROBE_METHOD
    await ws.send(json.dumps({"type": "res", "id": probe["id"], "ok": True,
                              "payload": {"protocol": driver.PROTOCOL, "build_id": driver.BUILD_ID}}))


class LifecycleTests(unittest.TestCase):
    def test_duplicate_terminals_wait_for_stream_and_preserve_all_continuations(self):
        async def exercise(root):
            calls, frames, replies, server_errors = deque(), [], [], []
            current_request_id = None
            bridge = SimpleNamespace(received=0, activate=lambda: None, deactivate=lambda: None,
                                     next_call=lambda: calls.popleft() if calls else None)
            world = SimpleNamespace(task=object(), execute=lambda code: replies.append(code) or "done",
                                    task_completed=lambda: bool(replies))
            args = SimpleNamespace(workspace_root=root, run_dir=root, run_label="test", max_steps=50,
                max_continuations=3, task_timeout_s=5, completion_grace_s=5, interrupt_wait_s=1,
                mode="agent", edgetrl=False)
            episode = driver.Episode(args, bridge, world, "task", "nonce")

            async def agent(ws):
                nonlocal current_request_id
                async def event(name, **payload):
                    await ws.send(json.dumps({"type": "event", "event": name,
                        "payload": {"session_id": episode.session_id,
                                    driver.REQUEST_FIELD: current_request_id, **payload}}))

                async def no_early_request():
                    # A final reply, duplicate stop, or another session's stop
                    # must not start another request or close the socket.
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(ws.recv(), .03)

                try:
                    await ws.send(json.dumps({"type": "event", "event": "connection.ack"}))
                    await accept_probe(ws)
                    for turn in range(4):
                        frame = json.loads(await asyncio.wait_for(ws.recv(), 2))
                        frames.append(frame)
                        self.assertEqual(frame["method"], "chat.send")
                        previous = current_request_id
                        current_request_id = frame["id"]
                        if turn:
                            # Delayed duplicates from the preceding turn.
                            await event("chat.final", content="previous final", **{driver.REQUEST_FIELD: previous})
                            await event("chat.processing_status", is_processing=False,
                                        **{driver.REQUEST_FIELD: previous, driver.FINISHED_FIELD: True})
                            await no_early_request()
                        await event("chat.processing_status", is_processing=True)
                        if turn:
                            # The October 27 session-only guard mishandles this
                            # ordering: old stop arrives AFTER the new start.
                            await event("chat.processing_status", is_processing=False,
                                        **{driver.REQUEST_FIELD: previous, driver.FINISHED_FIELD: True})
                            await event("chat.error", error="old error", **{driver.REQUEST_FIELD: previous})
                            await no_early_request()
                        await event("chat.processing_status", session_id="other-session", is_processing=False)
                        await no_early_request()
                        await event("chat.final", content="done" if turn == 3 else "more needed")
                        await event("chat.processing_status", is_processing=False)
                        await no_early_request()
                        if turn == 3:
                            # Work/observer response settles after final text,
                            # before processing finishes. It must be retained.
                            bridge.received += 1
                            calls.append(SimpleNamespace(code="complete", reply=lambda output: None))
                            await event("chat.tool_call", tool_call={"name": "mcp_appworld_execute_python"})
                            while not replies:
                                await asyncio.sleep(.001)
                        await event("chat.processing_status", is_processing=False, **{driver.FINISHED_FIELD: True})
                    await ws.wait_closed()
                except Exception as exc:
                    server_errors.append(exc)
                    raise

            async with websockets.serve(agent, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                args.gateway_url = f"ws://127.0.0.1:{port}"
                with patch.object(driver, "render_prompt", return_value="original prompt"):
                    await asyncio.wait_for(episode.run(), 5)
            if server_errors:
                raise server_errors[0]
            self.assertEqual(len(frames), 4)
            self.assertEqual(len({frame["id"] for frame in frames}), 4)
            self.assertEqual(frames[0]["params"]["content"], "original prompt")
            self.assertTrue(all(frame["params"]["content"] == driver.CONTINUE_PROMPT for frame in frames[1:]))
            self.assertEqual((episode.continuations, episode.steps, episode.completed), (3, 1, True))
            self.assertEqual(episode.final_text, "done")
            self.assertEqual(episode.stop_reason, "completed")
            self.assertTrue(episode.lifecycle_verified)
            self.assertEqual(episode.chat_errors, [])
            events = [json.loads(line) for line in episode.events_path.read_text().splitlines()]
            self.assertEqual(sum(event["kind"] == "terminal" for event in events), 4)
            self.assertEqual(sum(event["kind"] == "ignored_event" for event in events), 12)

        with tempfile.TemporaryDirectory() as root:
            asyncio.run(exercise(root))

    def test_error_is_recorded_but_is_not_a_second_turn_boundary(self):
        async def exercise(root, rejected):
            bridge = SimpleNamespace(received=0, activate=lambda: None, deactivate=lambda: None,
                                     next_call=lambda: None)
            args = SimpleNamespace(workspace_root=root, run_dir=root, run_label="errors", max_steps=50,
                max_continuations=0, task_timeout_s=5, completion_grace_s=5, interrupt_wait_s=1,
                mode="agent", edgetrl=False)
            episode = driver.Episode(args, bridge, SimpleNamespace(task=object()), "task", "nonce")
            server_errors = []

            async def agent(ws):
                try:
                    await ws.send(json.dumps({"type": "event", "event": "connection.ack"}))
                    await accept_probe(ws)
                    frame = json.loads(await ws.recv())
                    if rejected:
                        await ws.send(json.dumps({"type": "res", "id": frame["id"],
                                                  "ok": False, "error": "dispatch failed"}))
                    else:
                        for name, payload in (("chat.processing_status", {"is_processing": True}),
                                              ("chat.error", {"error": "model failed"})):
                            await ws.send(json.dumps({"type": "event", "event": name,
                                "payload": {"session_id": episode.session_id,
                                            driver.REQUEST_FIELD: frame["id"], **payload}}))
                        with self.assertRaises(asyncio.TimeoutError):
                            await asyncio.wait_for(ws.recv(), .03)
                        await ws.send(json.dumps({"type": "event", "event": "chat.processing_status",
                            "payload": {"session_id": episode.session_id, "is_processing": False,
                                        driver.REQUEST_FIELD: frame["id"], driver.FINISHED_FIELD: True}}))
                    await ws.wait_closed()
                except Exception as exc:
                    server_errors.append(exc)
                    raise

            async with websockets.serve(agent, "127.0.0.1", 0) as server:
                args.gateway_url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                with patch.object(driver, "render_prompt", return_value="unchanged"):
                    if rejected:
                        with self.assertRaisesRegex(RuntimeError, "chat.send rejected: dispatch failed"):
                            await asyncio.wait_for(episode.run(), 2)
                    else:
                        await asyncio.wait_for(episode.run(), 2)
                        self.assertIn("model failed", episode.chat_errors[0])
                        self.assertFalse(episode.completed)
            if server_errors:
                raise server_errors[0]

        for rejected in (False, True):
            with self.subTest(rejected=rejected), tempfile.TemporaryDirectory() as root:
                asyncio.run(exercise(root, rejected))

    def test_unconfirmed_interrupt_and_missing_identity_fail_closed(self):
        async def exercise(root, missing_identity):
            deactivated = []
            bridge = SimpleNamespace(received=0, activate=lambda: None,
                                     deactivate=lambda: deactivated.append(True), next_call=lambda: None)
            args = SimpleNamespace(workspace_root=root, run_dir=root, run_label="invalid", max_steps=50,
                max_continuations=3, task_timeout_s=.02, completion_grace_s=5, interrupt_wait_s=.02,
                mode="agent", edgetrl=False)
            episode = driver.Episode(args, bridge, SimpleNamespace(task=object()), "task", "nonce")
            interrupted = []

            async def agent(ws):
                await ws.send(json.dumps({"type": "event", "event": "connection.ack"}))
                await accept_probe(ws)
                request = json.loads(await ws.recv())
                payload = {"session_id": episode.session_id, "is_processing": True}
                if not missing_identity:
                    payload[driver.REQUEST_FIELD] = request["id"]
                await ws.send(json.dumps({"type": "event", "event": "chat.processing_status", "payload": payload}))
                if not missing_identity:
                    interrupt = json.loads(await ws.recv())
                    self.assertEqual(interrupt["method"], "chat.interrupt")
                    interrupted.append(True)
                    # A UI idle event / synthetic interrupt acknowledgement
                    # cannot certify that AgentServer's work has stopped.
                    await ws.send(json.dumps({"type": "event", "event": "chat.processing_status", "payload": {
                        "session_id": episode.session_id, "is_processing": False,
                        driver.REQUEST_FIELD: request["id"]}}))
                await ws.wait_closed()

            async with websockets.serve(agent, "127.0.0.1", 0) as server:
                args.gateway_url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                with patch.object(driver, "render_prompt", return_value="same"):
                    pattern = "missing AppWorld request identity" if missing_identity else "interrupt deadline"
                    with self.assertRaisesRegex(driver.LifecycleError, pattern):
                        await asyncio.wait_for(episode.run(), 3)
            self.assertFalse(episode.lifecycle_verified)
            self.assertEqual(deactivated, [True])
            self.assertEqual(bool(interrupted), not missing_identity)

        for missing in [False, True]:
            with self.subTest(missing_identity=missing), tempfile.TemporaryDirectory() as root:
                asyncio.run(exercise(root, missing))

    def test_unsupported_gateway_rejected_before_bridge_activation(self):
        async def exercise(root, stale):
            activated = []
            bridge = SimpleNamespace(received=0, activate=lambda: activated.append(True),
                                     deactivate=lambda: None, next_call=lambda: None)
            args = SimpleNamespace(workspace_root=root, run_dir=root, run_label="old", mode="agent", edgetrl=False)
            episode = driver.Episode(args, bridge, SimpleNamespace(task=object()), "task", "nonce")

            async def old_gateway(ws):
                await ws.send(json.dumps({"type": "event", "event": "connection.ack"}))
                probe = json.loads(await ws.recv())
                await ws.send(json.dumps({"type": "res", "id": probe["id"], "ok": stale,
                    "error": "unknown method", "payload": {"protocol": driver.PROTOCOL, "build_id": "old-build"}}))
                await ws.wait_closed()

            async with websockets.serve(old_gateway, "127.0.0.1", 0) as server:
                args.gateway_url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                with patch.object(driver, "render_prompt", return_value="same"):
                    pattern = "adapter is stale" if stale else "lacks AppWorld lifecycle protocol"
                    with self.assertRaisesRegex(driver.LifecycleError, pattern):
                        await episode.run()
            self.assertEqual(activated, [])
            self.assertEqual(episode.request_ids, [])

        for stale in [False, True]:
            with self.subTest(stale=stale), tempfile.TemporaryDirectory() as root:
                asyncio.run(exercise(root, stale))


if __name__ == "__main__":
    unittest.main()
