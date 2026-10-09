"""MCP server that lets a JiuwenSwarm agent run Python inside the current AppWorld world.

JiuwenSwarm runs in its own process and virtual environment; the AppWorld world
(its databases, frozen clock and API server) lives in the driver process. This
module serves one MCP tool, ``execute_python``, over streamable HTTP. JiuwenSwarm connects
to it once (``mcp.servers`` in its config.yaml) and keeps the connection across
tasks; the driver binds the tool to each task's world in turn.

The transport is streamable HTTP (``/mcp``): JiuwenSwarm 0.2.5 probes an
HTTP MCP server with a POST before registering it, which an SSE endpoint
(GET only) answers with 405, and the server is then skipped.

The server is stateless: a stateful session is reaped by an idle timer that
runs on time.monotonic, which AppWorld's frozen clock throws off, and a
reaped session fails every later call with "Session terminated".

The MCP server runs in a background thread, but AppWorld's world must be used
from the thread that opened it. A tool call therefore only queues the code;
the driver's main thread takes it with ``next_call()``, runs it in the world
and answers with ``call.reply()``, which completes the MCP response.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("appworld-bridge")

TOOL_NAME = "execute_python"
TOOL_DESCRIPTION = (
    "Execute Python code in the AppWorld environment and return its printed output. "
    "The environment is a persistent Python REPL: variables defined in one call are "
    "available in later calls. App APIs are available as `apis.<app_name>.<api_name>(...)`."
)
NOT_ACTIVE = (
    "Error: there is no active AppWorld task. The task this session belonged to "
    "has ended; do not call execute_python again."
)


@dataclass
class Call:
    code: str
    future: concurrent.futures.Future = field(default_factory=concurrent.futures.Future)

    def reply(self, output: str) -> None:
        if not self.future.done():
            self.future.set_result(output)


class AppWorldBridge:
    """Serve ``execute_python`` on ``http://host:port/mcp`` and hand calls to the main thread."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8790) -> None:
        self.host = host
        self.port = port
        self._calls: "queue.Queue[Call]" = queue.Queue()
        self._active = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.stale_calls = 0
        self.received = 0  # calls that reached this bridge, all tasks

    @property
    def url(self) -> str:
        return "http://{0}:{1}/mcp".format(self.host, self.port)

    def start(self) -> None:
        from mcp.server.fastmcp import FastMCP

        server = FastMCP("appworld", host=self.host, port=self.port, log_level="WARNING", stateless_http=True)
        bridge = self

        @server.tool(name=TOOL_NAME, description=TOOL_DESCRIPTION)
        async def execute_python(code: str) -> str:
            if not bridge._active.is_set():
                bridge.stale_calls += 1
                log.warning("execute_python called with no active task; refused")
                return NOT_ACTIVE
            bridge.received += 1
            call = Call(code)
            bridge._calls.put(call)
            return await asyncio.wrap_future(call.future)

        self._thread = threading.Thread(
            target=lambda: server.run(transport="streamable-http"), name="appworld-mcp", daemon=True
        )
        self._thread.start()

    def activate(self) -> None:
        """Accept calls for a new task (drops anything left from the last one)."""
        self._drain(NOT_ACTIVE)
        self._active.set()

    def deactivate(self) -> None:
        """Refuse further calls and answer any queued ones."""
        self._active.clear()
        self._drain(NOT_ACTIVE)

    def next_call(self, timeout: float = 0.0) -> Optional[Call]:
        try:
            return self._calls.get(timeout=timeout) if timeout > 0 else self._calls.get_nowait()
        except queue.Empty:
            return None

    def _drain(self, answer: str) -> None:
        while True:
            call = self.next_call()
            if call is None:
                return
            call.reply(answer)
