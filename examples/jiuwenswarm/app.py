"""JiuwenSwarm application driver for the router E2E flow.

Sends one prompt to a running JiuwenSwarm instance over its Gateway WebSocket
(`/tui`, the same protocol `jiuwenswarm chat` speaks) and collects the answer,
the tool activity and the model usage it reports. JiuwenSwarm itself decides
what to send to the model; the model endpoint it talks to is the router
gateway, because its ``API_BASE`` points there (see scripts/start_jiuwenswarm.py).

    JiuwenSwarm app (this file) ──ws──▶ JiuwenSwarm Gateway ──▶ AgentServer
                                                                   │ OpenAI-compatible
                                                                   ▼
                                                          router gateway ──▶ backend

Run from the JiuwenSwarm virtual environment (it needs ``websockets``, a
JiuwenSwarm dependency; nothing else)::

    python examples/jiuwenswarm/app.py --gateway-url ws://127.0.0.1:23001/tui \\
        --mode agent --timeout 300 "Reply with exactly: hello router"

    python examples/jiuwenswarm/app.py --ping     # only check the Gateway answers

``--json`` prints one JSON object with ``ok``, ``content``, ``usage``,
``tool_calls``, ``events`` and timings; tests/e2e_smoke_test.py consumes it.

``--show-routing`` asks the router gateway (``--router-url``, default
``ROUTER_URL`` or http://127.0.0.1:8765) which decisions it made while the
prompt was running and prints them, one line per model call.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as _dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

__all__ = ["ping", "run_prompt", "build_chat_frame", "router_decisions", "main"]

DEFAULT_GATEWAY_URL = "ws://127.0.0.1:19001/tui"
DEFAULT_MODE = "agent"
DEFAULT_TIMEOUT = 300.0
CONNECT_TIMEOUT = 10.0

# Events a JiuwenSwarm Gateway emits for one chat.send (jiuwenswarm.cli.events).
_TERMINAL_ERROR = "chat.error"
_FINAL = "chat.final"
_STATUS = "chat.processing_status"


def _connect(url: str):
    """websockets' asyncio client, whichever API the installed version exposes."""
    try:
        import websockets
    except ImportError:  # pragma: no cover — jiuwenswarm always installs it
        raise SystemExit("app.py needs the `websockets` package; run it from the JiuwenSwarm venv")
    return websockets.connect(url, max_size=8 * 2 ** 20, close_timeout=2.0, ping_interval=20, ping_timeout=60)


def default_gateway_url() -> str:
    port = os.environ.get("JW_GATEWAY_PORT") or os.environ.get("GATEWAY_PORT") or "19001"
    host = os.environ.get("JW_GATEWAY_HOST") or os.environ.get("GATEWAY_HOST") or "127.0.0.1"
    return os.environ.get("JW_GATEWAY_URL") or "ws://{0}:{1}/tui".format(host, port)


def new_session_id(prefix: str = "e2e") -> str:
    now = _dt.datetime.now(_dt.timezone.utc)
    return "{0}-{1}-{2}".format(prefix, now.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:8])


def build_chat_frame(prompt: str, session_id: str, mode: str, cwd: str) -> Dict[str, Any]:
    """The ``chat.send`` request frame, shaped like ``jiuwenswarm.cli.chat._build_request``."""
    project_dir = str(Path(cwd).resolve())
    return {
        "type": "req",
        "id": "chat-{0}".format(uuid.uuid4().hex[:12]),
        "method": "chat.send",
        "is_stream": True,
        "params": {
            "session_id": session_id,
            "content": prompt,
            "query": prompt,
            "mode": mode,
            "cwd": project_dir,
            "project_dir": project_dir,
            "trusted_dirs": [project_dir],
            # No human is attached: the agent must not wait on ask_user.
            "supports_user_interaction": False,
            "agent_ref": {"mode": mode, "id": "default"},
        },
    }


async def _expect_ack(ws: Any) -> Dict[str, Any]:
    raw = await asyncio.wait_for(ws.recv(), timeout=CONNECT_TIMEOUT)
    data = json.loads(raw)
    if data.get("type") != "event" or data.get("event") != "connection.ack":
        raise ConnectionError("expected connection.ack, got {0}/{1}".format(data.get("type"), data.get("event")))
    return data


async def _ping(url: str) -> Dict[str, Any]:
    started = time.time()
    async with _connect(url) as ws:
        ack = await _expect_ack(ws)
    return {"ok": True, "gateway_url": url, "ack": ack.get("payload", {}), "elapsed_ms": int((time.time() - started) * 1000)}


def ping(url: str) -> Dict[str, Any]:
    """Connect to the Gateway and wait for its ``connection.ack``."""
    return asyncio.run(_ping(url))


async def _run_prompt(url: str, prompt: str, mode: str, session_id: str, cwd: str, timeout: float,
                      verbose: bool = False) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "ok": False, "gateway_url": url, "session_id": session_id, "mode": mode, "prompt": prompt,
        "content": "", "deltas": "", "tool_calls": [], "usage": [], "events": [], "error": None,
    }
    started = time.time()
    frame = build_chat_frame(prompt, session_id, mode, cwd)
    deadline = started + timeout
    async with _connect(url) as ws:
        await _expect_ack(ws)
        await ws.send(json.dumps(frame, ensure_ascii=False))
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                result["error"] = "timeout after {0:.0f}s waiting for JiuwenSwarm".format(timeout)
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
            except asyncio.TimeoutError:
                result["error"] = "timeout after {0:.0f}s waiting for JiuwenSwarm".format(timeout)
                break
            data = json.loads(raw)
            if data.get("type") != "event":
                continue
            event = str(data.get("event", ""))
            payload = data.get("payload") or {}
            result["events"].append(event)
            if verbose:
                print("[event] {0} {1}".format(event, json.dumps(payload, ensure_ascii=False)[:300]), file=sys.stderr)

            if event == "chat.delta":
                result["deltas"] += str(payload.get("content") or "")
            elif event == "chat.tool_call":
                result["tool_calls"].append({k: payload.get(k) for k in ("tool_name", "name", "tool_call_id", "arguments") if k in payload})
            elif event == "chat.usage_metadata":
                result["usage"].append(payload)
            elif event == _TERMINAL_ERROR:
                result["error"] = str(payload.get("error") or payload.get("message") or payload)
                break
            elif event == _FINAL:
                inner = payload.get("event_type", "")
                if inner == "team.error":
                    result["error"] = str(payload.get("error") or payload)
                    break
                if inner in ("", _FINAL):
                    if isinstance(payload.get("content"), str):
                        result["content"] = payload["content"]
                    if mode not in ("team", "team.plan", "code.team"):
                        break
            elif event == _STATUS and payload.get("is_processing") is False:
                break
    if not result["content"]:
        result["content"] = result["deltas"]
    result["ok"] = result["error"] is None and bool(result["content"])
    result["elapsed_ms"] = int((time.time() - started) * 1000)
    return result


def run_prompt(prompt: str, gateway_url: Optional[str] = None, mode: str = DEFAULT_MODE, session_id: Optional[str] = None,
               cwd: Optional[str] = None, timeout: float = DEFAULT_TIMEOUT, verbose: bool = False) -> Dict[str, Any]:
    """Send ``prompt`` and wait for the final answer. Never raises on protocol errors; see ``result["error"]``."""
    url = gateway_url or default_gateway_url()
    session = session_id or new_session_id()
    workdir = cwd or os.getcwd()
    try:
        return asyncio.run(_run_prompt(url, prompt, mode, session, workdir, timeout, verbose))
    except (OSError, ConnectionError) as exc:
        return {"ok": False, "gateway_url": url, "session_id": session, "content": "", "usage": [], "tool_calls": [],
                "events": [], "error": "cannot connect to JiuwenSwarm Gateway {0}: {1}".format(url, exc)}


def default_router_url() -> str:
    return os.environ.get("ROUTER_URL") or "http://{0}:{1}".format(
        os.environ.get("ROUTER_HOST", "127.0.0.1").replace("0.0.0.0", "127.0.0.1"), os.environ.get("ROUTER_PORT", "8765"))


def router_decisions(router_url: str, since: float, limit: int = 100) -> List[Dict[str, Any]]:
    """Decisions the router gateway recorded at or after ``since`` (a ``time.time()`` value)."""
    url = "{0}/router/decisions?limit={1}".format(router_url.rstrip("/"), limit)
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ConnectionError("cannot read {0}: {1}".format(url, getattr(exc, "reason", exc)))
    return [d for d in payload.get("decisions", []) if float(d.get("ts", 0)) >= since - 1.0]


def print_routing(decisions: List[Dict[str, Any]], stream: Any = None) -> None:
    out = stream or sys.stderr
    if not decisions:
        print("[routing] no router decisions in this window — did JiuwenSwarm call the router?", file=out)
        return
    print("[routing] {0} model call(s) went through the router:".format(len(decisions)), file=out)
    for d in decisions:
        print("  #{attempt} {selected:<16} -> {backend}/{model:<22} {status} {latency:>5} ms  {reasoning}".format(
            attempt=d.get("attempt"), selected=d.get("selected_model_id") or "-", backend=d.get("backend") or "-",
            model=d.get("backend_model") or "-", status=d.get("upstream_status") or d.get("error"),
            latency=d.get("latency_ms", "-"), reasoning=d.get("reasoning") or ""), file=out)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="*", help="prompt text; read from stdin when omitted")
    parser.add_argument("--gateway-url", default=None, help="JiuwenSwarm Gateway WebSocket URL (default: JW_GATEWAY_URL or ws://127.0.0.1:$JW_GATEWAY_PORT/tui)")
    parser.add_argument("--mode", default=os.environ.get("JW_MODE", DEFAULT_MODE), help="agent | code | code.normal | team ... (default: %(default)s)")
    parser.add_argument("--session", default=None, help="session id to reuse (default: a fresh one)")
    parser.add_argument("--cwd", default=None, help="working directory the agent sees (default: current)")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("E2E_TIMEOUT", DEFAULT_TIMEOUT)))
    parser.add_argument("--json", action="store_true", help="print one JSON object instead of the answer text")
    parser.add_argument("--verbose", action="store_true", help="print every Gateway event to stderr")
    parser.add_argument("--ping", action="store_true", help="only connect and wait for connection.ack")
    parser.add_argument("--show-routing", action="store_true", help="after the answer, list the router decisions made meanwhile")
    parser.add_argument("--router-url", default=None, help="router gateway base URL for --show-routing (default ROUTER_URL or http://127.0.0.1:8765)")
    args = parser.parse_args(argv)

    url = args.gateway_url or default_gateway_url()
    if args.ping:
        try:
            info = ping(url)
        except Exception as exc:  # noqa: BLE001
            info = {"ok": False, "gateway_url": url, "error": "{0}: {1}".format(type(exc).__name__, exc)}
        print(json.dumps(info, ensure_ascii=False))
        return 0 if info["ok"] else 3

    prompt = " ".join(args.prompt).strip() if args.prompt else sys.stdin.read().strip()
    if not prompt:
        parser.error("a prompt is required")
    started = time.time()
    result = run_prompt(prompt, url, args.mode, args.session, args.cwd, args.timeout, args.verbose)
    if args.show_routing:
        try:
            result["routing"] = router_decisions(args.router_url or default_router_url(), started)
        except ConnectionError as exc:
            result["routing_error"] = str(exc)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        if result.get("error"):
            print("error: {0}".format(result["error"]), file=sys.stderr)
        print(result.get("content", ""))
        if args.show_routing:
            if "routing_error" in result:
                print("[routing] " + result["routing_error"], file=sys.stderr)
            else:
                print_routing(result["routing"])
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
