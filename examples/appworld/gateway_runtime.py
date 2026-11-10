"""AppWorld-only lifecycle transport for the pinned JiuwenSwarm Gateway.

Run JiuwenSwarm's normal app supervisor, with this module wrapping its Gateway
child. No installed source files, agent prompts, model calls or tools change.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import functools
import hashlib
from pathlib import Path
import sys
import time

PROTOCOL = 1
BUILD_ID = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PROBE_METHOD = "appworld.lifecycle"
REQUEST_FIELD = "appworld_request_id"
FINISHED_FIELD = "appworld_stream_finished"


def install(gateway_module):
    from jiuwenswarm.common.schema.message import EventType, Message
    from jiuwenswarm.gateway.message_handler.message_handler import MessageHandler

    if getattr(MessageHandler, "_appworld_lifecycle_protocol", None) == PROTOCOL:
        return
    publish = MessageHandler.publish_robot_messages
    publish_nowait = MessageHandler.publish_robot_messages_nowait
    process = MessageHandler.process_stream
    start = gateway_module.GatewayServer.start

    def identified(msg):
        if msg.type == "event" and str(msg.session_id or "").startswith("aw-"):
            payload = dict(msg.payload) if isinstance(msg.payload, dict) else {"content": str(msg.payload or "")}
            # Only our post-cleanup publisher may certify stream completion.
            payload.pop(FINISHED_FIELD, None)
            payload[REQUEST_FIELD] = msg.id
            msg = replace(msg, payload=payload)
        return msg

    @functools.wraps(publish)
    async def publish_with_identity(self, msg):
        return await publish(self, identified(msg))

    @functools.wraps(publish_nowait)
    def publish_nowait_with_identity(self, msg):
        return publish_nowait(self, identified(msg))

    @functools.wraps(process)
    async def process_with_completion(self, env, session_id, request_metadata, *, emit_processing_status=True):
        await process(self, env, session_id, request_metadata,
                      emit_processing_status=emit_processing_status)
        # This runs AFTER process_stream's own finally/stream tracking cleanup.
        # A cancelled consumer is not proof that AgentServer's work has stopped.
        task = asyncio.current_task()
        if (emit_processing_status and str(session_id or "").startswith("aw-")
                and (env.params or {}).get("appworld_lifecycle_protocol") == PROTOCOL
                and not (task and task.cancelling())):
            await publish(self, Message(
                id=env.request_id, type="event", channel_id=env.channel,
                session_id=session_id, params={}, timestamp=time.time(), ok=True,
                app_id=getattr(env, "app_id", None), metadata=request_metadata,
                event_type=EventType.CHAT_PROCESSING_STATUS,
                payload={"event_type": "chat.processing_status", "session_id": session_id,
                         "is_processing": False, REQUEST_FIELD: env.request_id, FINISHED_FIELD: True},
            ))

    @functools.wraps(start)
    async def start_with_probe(self):
        async def probe(ws, req_id, params, session_id):
            await self.send_response(ws, req_id, ok=True, payload={"protocol": PROTOCOL, "build_id": BUILD_ID})

        self.register_local_handler("/tui", PROBE_METHOD, probe)
        return await start(self)

    MessageHandler.publish_robot_messages = publish_with_identity
    MessageHandler.publish_robot_messages_nowait = publish_nowait_with_identity
    MessageHandler.process_stream = process_with_completion
    MessageHandler._appworld_lifecycle_protocol = PROTOCOL
    gateway_module.GatewayServer.start = start_with_probe


def gateway_command(command):
    """Fail at startup if an upstream change bypasses the expected Gateway entrypoint."""
    if command[1:3] != ["-m", "jiuwenswarm.gateway.app_gateway"]:
        raise RuntimeError(f"Unsupported JiuwenSwarm Gateway command: {command!r}")
    return [command[0], str(Path(__file__).resolve()), "--appworld-gateway", *command[3:]]


def main():
    if "--appworld-gateway" in sys.argv:
        sys.argv.remove("--appworld-gateway")
        from jiuwenswarm.gateway import app_gateway
        install(app_gateway)
        app_gateway.main()
    else:
        from jiuwenswarm import app
        supervise = app.supervise

        def supervised(commands, kwargs):
            commands = dict(commands)
            commands["gateway"] = gateway_command(commands["gateway"])
            return supervise(commands, kwargs)

        app.supervise = supervised
        app.main()


if __name__ == "__main__":
    main()
