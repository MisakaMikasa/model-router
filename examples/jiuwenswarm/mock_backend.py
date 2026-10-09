"""A minimal OpenAI-compatible model backend for end-to-end tests.

Answers every ``/v1/chat/completions`` request with a short deterministic
reply that names the backend and the model it was asked for, so a test can
tell — from the response alone — which target the router picked and that the
call really reached a backend. Standard library only; no keys, no weights.

    python examples/jiuwenswarm/mock_backend.py --port 8766

Endpoints:
    GET  /health               liveness, plus the request counter
    GET  /v1/models            the models this backend claims to serve
    POST /v1/chat/completions  streaming (SSE) and non-streaming, tools ignored
    GET  /requests             the last requests seen (model, preview, stream)

Environment (all optional):
    MOCK_BACKEND_HOST   bind address                  (default 127.0.0.1)
    MOCK_BACKEND_PORT   bind port                     (default 8766)
    MOCK_BACKEND_NAME   name echoed in every reply    (default "mock-backend")
    MOCK_BACKEND_DELAY_MS   artificial latency per request (default 0)

The reply text is ``[<name>/<model>] <echo>`` where ``<echo>`` is the last user
message, so a marker placed in the prompt comes back verbatim. Any tools in the
request are ignored: the reply always ends the turn with ``finish_reason=stop``,
which is what an agent loop needs in order to terminate.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Deque, Dict, List, Optional

__all__ = ["MockBackendServer", "build_reply", "main"]

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8766
DEFAULT_NAME = "mock-backend"
HISTORY = 200


# Agent frameworks append runtime context as extra user turns; those are not
# the prompt a person typed, so the echo skips them.
_SCAFFOLD_PREFIXES = ("<system-reminder>", "<prompt-attachment", "<runtime")


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    """The most recent user turn that is not framework scaffolding."""
    fallback = ""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = _text_of(message.get("content"))
        if text.lstrip().startswith(_SCAFFOLD_PREFIXES):
            fallback = fallback or text
            continue
        return text
    return fallback


def build_reply(name: str, model: str, messages: List[Dict[str, Any]]) -> str:
    """The deterministic assistant reply for a request."""
    echo = _last_user_text(messages).strip()
    if len(echo) > 400:
        echo = echo[:400] + "…"
    return "[{0}/{1}] {2}".format(name, model, echo or "(empty prompt)")


def _usage(prompt_text: str, reply: str) -> Dict[str, Any]:
    prompt_tokens = max(1, len(prompt_text) // 4)
    completion_tokens = max(1, len(reply) // 4)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        # OpenRouter-style bill for the call, so cost plumbing can be tested offline.
        "cost": round((prompt_tokens + completion_tokens) * 1e-6, 9),
    }


class MockBackendServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, name: str, delay_ms: int = 0) -> None:
        super().__init__(address, _Handler)
        self.name = name
        self.delay_ms = int(delay_ms)
        self.requests_seen = 0
        self.history: Deque[Dict[str, Any]] = collections.deque(maxlen=HISTORY)
        self.lock = threading.Lock()

    def record(self, entry: Dict[str, Any]) -> None:
        with self.lock:
            self.requests_seen += 1
            self.history.append(entry)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: MockBackendServer

    # -- plumbing ----------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter default log
        sys.stderr.write("[mock-backend] {0} {1}\n".format(self.address_string(), fmt % args))

    def _send_json(self, status: int, payload: Any, headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 — http.server API
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok", "name": self.server.name, "requests": self.server.requests_seen})
        elif path == "/v1/models":
            with self.server.lock:
                seen = sorted({entry["model"] for entry in self.server.history})
            self._send_json(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in seen]})
        elif path == "/requests":
            with self.server.lock:
                items = list(self.server.history)
            self._send_json(200, {"requests": items})
        else:
            self._send_json(404, {"error": {"message": "not found: {0}".format(path)}})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/chat/completions", "/chat/completions"):
            self._send_json(404, {"error": {"message": "not found: {0}".format(path)}})
            return
        try:
            body = self._read_json()
        except ValueError as exc:
            self._send_json(400, {"error": {"message": "invalid JSON: {0}".format(exc)}})
            return

        model = str(body.get("model") or "unknown")
        messages = body.get("messages") or []
        stream = bool(body.get("stream"))
        reply = build_reply(self.server.name, model, messages)
        prompt_text = json.dumps(messages, ensure_ascii=False)
        self.server.record({
            "ts": time.time(),
            "model": model,
            "stream": stream,
            "messages": len(messages),
            "tools": len(body.get("tools") or []),
            "max_tokens": body.get("max_tokens"),
            "provider": body.get("provider"),
            "temperature": body.get("temperature"),
            "preview": _last_user_text(messages)[:200],
        })
        if self.server.delay_ms:
            time.sleep(self.server.delay_ms / 1000.0)

        completion_id = "chatcmpl-mock-{0}".format(uuid.uuid4().hex[:12])
        created = int(time.time())
        usage = _usage(prompt_text, reply)
        if not stream:
            self._send_json(200, {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }],
                "usage": usage,
            }, headers={"X-Mock-Backend": self.server.name})
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Mock-Backend", self.server.name)
        self.end_headers()

        def chunk(delta: Dict[str, Any], finish: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> None:
            event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            if extra:
                event.update(extra)
            self._write_chunk("data: {0}\n\n".format(json.dumps(event, ensure_ascii=False)).encode("utf-8"))

        chunk({"role": "assistant", "content": ""})
        # A few pieces, so streaming consumers exercise their delta path.
        step = max(1, len(reply) // 4)
        for start in range(0, len(reply), step):
            chunk({"content": reply[start:start + step]})
        chunk({}, finish="stop")
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        if include_usage:
            self._write_chunk("data: {0}\n\n".format(json.dumps({
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": usage,
            })).encode("utf-8"))
        self._write_chunk(b"data: [DONE]\n\n")
        self._write_chunk(b"")

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write("{0:x}\r\n".format(len(data)).encode("ascii") + data + b"\r\n")
        self.wfile.flush()


def serve(host: str, port: int, name: str, delay_ms: int = 0) -> MockBackendServer:
    server = MockBackendServer((host, port), name=name, delay_ms=delay_ms)
    thread = threading.Thread(target=server.serve_forever, name="mock-backend", daemon=True)
    thread.start()
    return server


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=os.environ.get("MOCK_BACKEND_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MOCK_BACKEND_PORT", DEFAULT_PORT)))
    parser.add_argument("--name", default=os.environ.get("MOCK_BACKEND_NAME", DEFAULT_NAME))
    parser.add_argument("--delay-ms", type=int, default=int(os.environ.get("MOCK_BACKEND_DELAY_MS", "0")))
    args = parser.parse_args(argv)

    try:
        server = MockBackendServer((args.host, args.port), name=args.name, delay_ms=args.delay_ms)
    except OSError as exc:
        print("mock-backend: cannot bind {0}:{1}: {2}".format(args.host, args.port, exc), file=sys.stderr)
        return 2
    print("mock-backend '{0}' listening on http://{1}:{2}/v1".format(args.name, args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
