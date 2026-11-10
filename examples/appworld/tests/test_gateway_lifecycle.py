"""Use the pinned Gateway's real stream handler/serializers, without any models."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gateway_runtime as runtime


class GatewayLifecycleTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.home = tempfile.TemporaryDirectory()
        cls.environment = patch.dict(os.environ, {"JIUWENSWARM_HOME": cls.home.name,
                                                  "JIUWENSWARM_DATA_DIR": cls.home.name + "/.jiuwenswarm"})
        cls.environment.start()
        from jiuwenswarm.gateway import app_gateway
        from jiuwenswarm.gateway.message_handler.message_handler import MessageHandler

        cls.gateway = app_gateway
        cls.handler_class = MessageHandler
        cls.original = (MessageHandler.publish_robot_messages, MessageHandler.publish_robot_messages_nowait,
                        MessageHandler.process_stream, app_gateway.GatewayServer.start)
        runtime.install(app_gateway)

    @classmethod
    def tearDownClass(cls):
        (cls.handler_class.publish_robot_messages, cls.handler_class.publish_robot_messages_nowait,
         cls.handler_class.process_stream, cls.gateway.GatewayServer.start) = cls.original
        del cls.handler_class._appworld_lifecycle_protocol
        cls.environment.stop()
        cls.home.cleanup()

    def handler(self, source):
        # Concrete empty subclass: real process_stream, real chunk conversion,
        # real queue publisher. Only AgentServer IO and bookkeeping are stubbed.
        class Handler(self.handler_class):
            pass
        Handler.__abstractmethods__ = frozenset()
        handler = object.__new__(Handler)
        handler.agent_client = SimpleNamespace(send_request_stream=source)
        handler._robot_messages = asyncio.Queue()
        handler._outbound_pipeline = None
        handler._sync_agentos_cron_jobs = AsyncMock()
        handler._apply_session_login_owner = AsyncMock()
        handler._handle_evolution_chunk = AsyncMock(return_value=True)
        handler._pop_stream_tracking_and_broadcast = AsyncMock()
        handler._session_has_streams_blocking_processing_false = Mock(return_value=False)
        handler._broadcast_task_global_running = AsyncMock()
        handler._evolution_approval = SimpleNamespace(clear_session_in_progress=Mock())
        handler._stream_sessions = {}
        handler._stream_modes = {}
        handler._stream_app_ids = {}
        handler._active_chat_tasks = {}
        return handler

    def envelope(self):
        return SimpleNamespace(request_id="aw-request", channel="tui",
                               params={"appworld_lifecycle_protocol": runtime.PROTOCOL})

    def chunk(self, **payload):
        return SimpleNamespace(request_id="aw-request", channel_id="tui", payload=payload,
                               is_complete=False, metadata=None, agent_ref=None)

    def frames(self, handler):
        # This is the actual pinned Gateway wire serializer.
        return [self.gateway._build_event_frame(handler._robot_messages.get_nowait())
                for _ in range(handler._robot_messages.qsize())]

    async def test_completion_marker_follows_actual_handler_cleanup(self):
        async def source(env):
            yield self.chunk(event_type="chat.final", content="done")
            yield self.chunk(event_type="chat.processing_status", is_processing=False)
            # Even a producer-supplied marker cannot certify cleanup.
            yield self.chunk(event_type="chat.usage_metadata", **{runtime.FINISHED_FIELD: True})

        handler = self.handler(source)
        published_after_cleanup = []

        async def cleaned(_):
            published_after_cleanup.extend(self.frames(handler))

        handler._pop_stream_tracking_and_broadcast.side_effect = cleaned
        await handler.process_stream(self.envelope(), "aw-session", None)
        handler._pop_stream_tracking_and_broadcast.assert_awaited_once()
        self.assertEqual(len(published_after_cleanup), 3)
        self.assertTrue(all(not f['payload'].get(runtime.FINISHED_FIELD) for f in published_after_cleanup))
        final = self.frames(handler)
        self.assertEqual(len(final), 1)
        self.assertTrue(final[0]['payload'][runtime.FINISHED_FIELD])
        self.assertEqual(final[0]['payload'][runtime.REQUEST_FIELD], "aw-request")
        self.assertTrue(all(f['payload'][runtime.REQUEST_FIELD] == "aw-request" for f in published_after_cleanup))

    async def test_cancelled_consumer_does_not_certify_agent_shutdown(self):
        waiting = asyncio.Event()

        async def source(env):
            yield self.chunk(event_type="chat.final", content="still working")
            waiting.set()
            await asyncio.Event().wait()

        handler = self.handler(source)
        task = asyncio.create_task(handler.process_stream(self.envelope(), "aw-session", None))
        await waiting.wait()
        task.cancel()
        await task
        frames = self.frames(handler)
        self.assertTrue(any(f['payload'].get('is_processing') is False for f in frames))
        self.assertFalse(any(f['payload'].get(runtime.FINISHED_FIELD) for f in frames))

    async def test_probe_is_local_and_gateway_command_keeps_dotenv(self):
        gateway = object.__new__(self.gateway.GatewayServer)
        gateway.config = SimpleNamespace(routes={})
        gateway._running = True  # start() registers the probe, then skips network startup.
        await gateway.start()
        handler = gateway.config.routes['/tui'].local_handlers[runtime.PROBE_METHOD]
        sent = []
        ws = SimpleNamespace(send=AsyncMock(side_effect=sent.append))
        await handler(ws, "probe-id", {}, "probe-session")
        reply = json.loads(sent[0])
        self.assertEqual((reply['id'], reply['ok'], reply['payload']['protocol']), ('probe-id', True, runtime.PROTOCOL))
        self.assertEqual(reply['payload']['build_id'], runtime.BUILD_ID)
        command = runtime.gateway_command(['python', '-m', 'jiuwenswarm.gateway.app_gateway', '--dotenv', '/tmp/example.env'])
        self.assertEqual(command[-2:], ['--dotenv', '/tmp/example.env'])
        with self.assertRaisesRegex(RuntimeError, 'Unsupported'):
            runtime.gateway_command(['python', '-m', 'different.gateway'])

    async def test_real_gateway_socket_passes_driver_preflight_without_an_agentserver(self):
        import websockets
        import run_appworld
        from jiuwenswarm.gateway.channel_manager.base import RobotMessageRouter

        gateway = self.gateway.GatewayServer(self.gateway.GatewayServerConfig(host='127.0.0.1', port=0),
                                             RobotMessageRouter())
        await gateway.start()
        try:
            port = gateway._server.sockets[0].getsockname()[1]
            async with websockets.connect(f'ws://127.0.0.1:{port}/tui') as ws:
                self.assertEqual(await run_appworld.verify_protocol(ws), runtime.BUILD_ID)
        finally:
            await gateway.stop()


if __name__ == '__main__':
    unittest.main()
