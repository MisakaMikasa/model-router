"""Run AppWorld tasks through JiuwenSwarm, whose model endpoint is the router gateway.

    JiuwenSwarm ──chat/completions──▶ router gateway ──▶ the tier's backend
        │ ▲
        │ └── MCP execute_python ◀── this driver (AppWorld world, main thread)
        └──── WebSocket chat.send ◀──┘

For every task the driver opens the AppWorld world, binds the MCP tool to it
(bridge.py), sends the rendered prompt to JiuwenSwarm's Gateway as a new
session whose cwd is ``<workspace_root>/<run_label>/<task_id>`` (the gateway's
``task_id_pattern`` attributes every model call to the task from that path),
runs each ``execute_python`` call in the world, and grades the world when the
session ends. Results go to ``<run_dir>/results.jsonl`` (one line per task)
and ``<run_dir>/tasks/<task_id>/events.jsonl``.

A session ends when JiuwenSwarm sends a terminal event, or the driver
interrupts it: once the task is complete (after a grace period for the final
reply), at the step limit, or at the per-task deadline. A session that ends
before ``supervisor.complete_task`` is resumed with a short "continue" message
(at most ``--max-continuations`` times): AppWorld treats a reply without code
as one more step, while JiuwenSwarm ends the turn.

Run with the AppWorld virtual environment, from the AppWorld root (or with
APPWORLD_ROOT set)::

    python examples/appworld/run_appworld.py --dataset dev --limit 2 --run-dir .e2e/aw/smoke
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import AppWorldBridge  # noqa: E402

log = logging.getLogger("appworld-driver")

PROMPT_PATH = Path(__file__).resolve().parent / "prompt.md"
COMPLETED_NOTE = (
    "\n\n[The task is now marked complete. Do not call execute_python again; "
    "reply with one short sentence.]"
)
STEP_LIMIT_NOTE = "Error: the step limit for this task has been reached; no more code can be run."
CONTINUE_PROMPT = (
    "The task is not finished: apis.supervisor.complete_task has not been called yet. "
    "Continue working on the task with the execute_python tool, and call "
    "apis.supervisor.complete_task when it is done."
)
OUTPUT_LOG_CHARS = 4000
# This many execute_python calls in a row announced by JiuwenSwarm without one
# reaching the bridge means the MCP link is broken: stop the run instead of
# paying for an agent that retries a dead tool. Consecutive, not cumulative:
# JiuwenSwarm rejects calls whose arguments are not valid JSON before they are
# sent, and those are interleaved with calls that do arrive. Also timed: see
# LOST_CALLS_QUIET_S.
LOST_CALLS_LIMIT = 5
# ... and none has arrived for this long. JiuwenSwarm announces a turn's
# parallel tool calls before it forwards them, so a count alone misfires.
LOST_CALLS_QUIET_S = 120.0


class BridgeLinkLost(RuntimeError):
    """execute_python calls are announced by JiuwenSwarm but never reach the bridge."""


# AppWorld freezes the clock (freezegun, no tick) for as long as a world is
# open, which patches time.time and time.monotonic process-wide: the driver's
# deadlines and asyncio's timers would never expire. Read the kernel clocks
# directly instead.
def _clock(clock_id: int):
    import ctypes
    import ctypes.util

    class Timespec(ctypes.Structure):
        _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]

    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    clock_gettime = libc.clock_gettime
    clock_gettime.argtypes = [ctypes.c_int, ctypes.POINTER(Timespec)]

    def read() -> float:
        spec = Timespec()
        if clock_gettime(clock_id, ctypes.byref(spec)) != 0:
            raise OSError(ctypes.get_errno(), "clock_gettime failed")
        return spec.tv_sec + spec.tv_nsec * 1e-9

    return read


real_time = _clock(0)       # CLOCK_REALTIME
real_monotonic = _clock(1)  # CLOCK_MONOTONIC


class RealClockLoop(asyncio.SelectorEventLoop):
    """An event loop whose timers run on the real clock while AppWorld's is frozen."""

    def time(self) -> float:
        return real_monotonic()


def render_prompt(task: Any) -> str:
    from jinja2 import Template

    return Template(PROMPT_PATH.read_text(encoding="utf-8")).render(
        main_user=task.supervisor, instruction=task.instruction
    ).strip() + "\n"


def chat_send(prompt: str, session_id: str, cwd: str, mode: str) -> Dict[str, Any]:
    """Same frame as the PinchBench harness backend (lib_jiuwenswarm._build_request)."""
    return {
        "type": "req",
        "id": "aw-{0}".format(uuid.uuid4().hex[:12]),
        "method": "chat.send",
        "is_stream": True,
        "params": {
            "session_id": session_id,
            "content": prompt,
            "query": prompt,
            "mode": mode,
            "cwd": cwd,
            "project_dir": cwd,
            "trusted_dirs": [cwd],
            "agent_ref": {"mode": mode, "id": "default"},
        },
    }


def chat_interrupt(session_id: str, mode: str) -> Dict[str, Any]:
    return {
        "type": "req",
        "id": "interrupt-{0}".format(uuid.uuid4().hex[:8]),
        "method": "chat.interrupt",
        "is_stream": False,
        "params": {"session_id": session_id, "intent": "cancel", "mode": mode},
    }


def is_terminal(event: str, payload: Dict[str, Any]) -> bool:
    """jiuwenswarm.cli.events.is_terminal_event, copied: the driver cannot import JiuwenSwarm."""
    if event == "chat.error":
        return True
    if event == "chat.final":
        inner = payload.get("event_type", "")
        return inner == "team.error" or not inner or inner == "chat.final"
    if event == "chat.processing_status":
        return not payload.get("is_processing", True)
    return False


class Episode:
    """One task: its world, its JiuwenSwarm session and what happened in it."""

    def __init__(self, args: argparse.Namespace, bridge: AppWorldBridge, world: Any, task_id: str, nonce: str) -> None:
        self.args = args
        self.bridge = bridge
        self.world = world
        self.task_id = task_id
        self.session_id = "aw-{0}-{1}".format(nonce, task_id)
        self.cwd = Path(args.workspace_root).resolve() / args.run_label / task_id
        self.events_path = Path(args.run_dir) / "tasks" / task_id / "events.jsonl"
        self.steps = 0
        self.completed = False
        self.completed_at: Optional[float] = None
        self.stop_reason = "agent_finished"
        self.final_text = ""
        self.chat_errors: List[str] = []
        self.usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0, "llm_calls": 0}
        self.tool_calls: Dict[str, int] = {}
        self.continuations = 0
        self.announced = 0  # execute_python tool calls JiuwenSwarm reported
        self.announced_at_receipt = 0  # announced count when a call last reached the bridge
        self.received_seen = bridge.received
        self.last_receipt = real_monotonic()

    def should_continue(self, interrupted_at: Optional[float], started: float) -> bool:
        return (
            not self.completed
            and interrupted_at is None
            and self.steps < self.args.max_steps
            and self.continuations < self.args.max_continuations
            and real_monotonic() - started < self.args.task_timeout_s
        )

    def note(self, kind: str, **fields: Any) -> None:
        with open(self.events_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": real_time(), "kind": kind, **fields}, ensure_ascii=False) + "\n")

    def execute(self, code: str) -> str:
        if self.completed or self.steps >= self.args.max_steps:
            self.note("refused", reason="completed" if self.completed else "max_steps", code=code)
            return STEP_LIMIT_NOTE if not self.completed else COMPLETED_NOTE.strip()
        self.steps += 1
        output = self.world.execute(code)
        self.note("execute", step=self.steps, code=code, output=output[:OUTPUT_LOG_CHARS])
        if self.world.task_completed():
            self.completed = True
            self.completed_at = real_monotonic()
            self.stop_reason = "completed"
            output += COMPLETED_NOTE
        return output

    def on_event(self, event: str, payload: Dict[str, Any]) -> None:
        if event == "chat.tool_call":
            name = str((payload.get("tool_call") or {}).get("name") or "?")
            self.tool_calls[name] = self.tool_calls.get(name, 0) + 1
            if name.endswith("execute_python"):
                self.announced += 1
            else:
                self.note("other_tool", name=name)
        elif event == "chat.usage_metadata":
            usage = (payload.get("metadata") or {}).get("usage_metadata") or {}
            self.usage["input_tokens"] += usage.get("input_tokens", 0) or 0
            self.usage["output_tokens"] += usage.get("output_tokens", 0) or 0
            self.usage["total_tokens"] += usage.get("total_tokens", 0) or 0
            self.usage["cost_usd"] += usage.get("total_cost", 0.0) or 0.0
            self.usage["llm_calls"] += 1
        elif event == "chat.error":
            self.chat_errors.append(json.dumps(payload, ensure_ascii=False)[:500])
        text = payload.get("content")
        if event in ("chat.final", "chat.error") and isinstance(text, str) and text:
            self.final_text = text

    async def run(self) -> None:
        import websockets

        self.cwd.mkdir(parents=True, exist_ok=True)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        prompt = render_prompt(self.world.task)
        self.note("prompt", session_id=self.session_id, cwd=str(self.cwd), prompt=prompt)
        started = real_monotonic()
        interrupted_at: Optional[float] = None
        self.bridge.activate()
        try:
            async with websockets.connect(self.args.gateway_url, max_size=8 * 2**20,
                                          ping_interval=20, ping_timeout=60, close_timeout=2) as ws:
                ack = json.loads(await ws.recv())
                if ack.get("type") != "event" or ack.get("event") != "connection.ack":
                    raise ConnectionError("expected connection.ack, got {0}".format(ack))
                await ws.send(json.dumps(chat_send(prompt, self.session_id, str(self.cwd), self.args.mode), ensure_ascii=False))
                receiving = asyncio.ensure_future(ws.recv())
                while True:
                    call = self.bridge.next_call()
                    if call is not None:
                        call.reply(self.execute(call.code))
                        continue
                    done, _ = await asyncio.wait({receiving}, timeout=0.2)
                    if receiving in done:
                        data = json.loads(receiving.result())
                        if data.get("type") == "event":
                            event, payload = data.get("event", ""), data.get("payload") or {}
                            self.on_event(event, payload)
                            if is_terminal(event, payload):
                                self.note("terminal", event=event)
                                if self.should_continue(interrupted_at, started):
                                    # AppWorld counts a reply without code as a step and
                                    # goes on; JiuwenSwarm ends the session instead (e.g.
                                    # a reply cut off by the token cap). Resume it.
                                    self.continuations += 1
                                    self.note("continue", n=self.continuations, steps=self.steps)
                                    await ws.send(json.dumps(chat_send(CONTINUE_PROMPT, self.session_id, str(self.cwd), self.args.mode), ensure_ascii=False))
                                else:
                                    break
                        receiving = asyncio.ensure_future(ws.recv())
                    if self.bridge.received != self.received_seen:
                        self.received_seen = self.bridge.received
                        self.announced_at_receipt = self.announced
                        self.last_receipt = real_monotonic()
                    lost = self.announced - self.announced_at_receipt
                    if lost >= LOST_CALLS_LIMIT and real_monotonic() - self.last_receipt > LOST_CALLS_QUIET_S:
                        self.note("bridge_link_lost", announced=self.announced, lost_in_a_row=lost)
                        raise BridgeLinkLost("{0} execute_python calls in a row never reached the MCP bridge".format(lost))
                    now = real_monotonic()
                    reason = None
                    if self.completed and now - (self.completed_at or now) > self.args.completion_grace_s:
                        reason = "completed"
                    elif self.steps >= self.args.max_steps and not self.completed:
                        reason = "max_steps"
                    elif now - started > self.args.task_timeout_s:
                        reason = "timeout"
                    if reason and interrupted_at is None:
                        if reason != "completed":
                            self.stop_reason = reason
                        interrupted_at = now
                        self.note("interrupt", reason=reason)
                        await ws.send(json.dumps(chat_interrupt(self.session_id, self.args.mode)))
                    if interrupted_at is not None and now - interrupted_at > self.args.interrupt_wait_s:
                        self.note("abandon", waited_s=round(now - interrupted_at, 1))
                        break
                receiving.cancel()
        finally:
            self.bridge.deactivate()
            self.wall_s = round(real_monotonic() - started, 1)


def wait_for_gateway(url: str, timeout_s: float) -> bool:
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url)
    deadline = real_monotonic() + timeout_s
    while real_monotonic() < deadline:
        try:
            with socket.create_connection((parsed.hostname, parsed.port or 80), timeout=2):
                return True
        except OSError:
            time.sleep(2)
    return False


def run_task(args: argparse.Namespace, bridge: AppWorldBridge, task_id: str, nonce: str) -> Dict[str, Any]:
    from appworld import AppWorld

    record: Dict[str, Any] = {"task_id": task_id, "run_label": args.run_label}
    with AppWorld(task_id=task_id, experiment_name=args.experiment_name) as world:
        episode = Episode(args, bridge, world, task_id, nonce)
        record["session_id"] = episode.session_id
        loop = RealClockLoop()
        try:
            loop.run_until_complete(episode.run())
        except BridgeLinkLost:
            raise
        except Exception as exc:  # the episode is still graded; the error is recorded
            episode.stop_reason = "driver_error"
            record["error"] = "{0}: {1}".format(type(exc).__name__, exc)
            episode.note("driver_error", traceback=traceback.format_exc())
            log.error("task %s: %s", task_id, record["error"])
        tracker = world.evaluate()
        record.update({
            "success": bool(tracker.success),
            "difficulty": tracker.difficulty,
            "pass_count": tracker.pass_count,
            "num_tests": tracker.num_tests,
            "completed": episode.completed,
            "stop_reason": episode.stop_reason,
            "steps": episode.steps,
            "continuations": episode.continuations,
            "wall_s": getattr(episode, "wall_s", None),
            "usage": episode.usage,
            "tool_calls": episode.tool_calls,
            "chat_errors": episode.chat_errors,
            "final_text": episode.final_text[:500],
        })
    return record


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="dev", help="AppWorld dataset (dev, test_normal, ...)")
    parser.add_argument("--task-ids", default="", help="comma-separated task ids; overrides --dataset")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N tasks")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--run-label", default="", help="workspace subdirectory and session tag (default: run-dir name)")
    parser.add_argument("--experiment-name", default="", help="AppWorld experiment name (default: jiuwenswarm/<run-label>)")
    parser.add_argument("--gateway-url", default=os.environ.get("JW_GATEWAY_URL", "ws://127.0.0.1:29001/tui"))
    parser.add_argument("--mode", default=os.environ.get("JW_MODE", "agent"))
    parser.add_argument("--workspace-root", default=os.environ.get("JW_WORKSPACE_ROOT", ".e2e/aw/aw-workspaces"))
    parser.add_argument("--mcp-host", default="127.0.0.1")
    parser.add_argument("--mcp-port", type=int, default=int(os.environ.get("AW_MCP_PORT", "8790")))
    parser.add_argument("--max-steps", type=int, default=50, help="execute_python calls per task (AppWorld's max_steps)")
    parser.add_argument("--task-timeout-s", type=float, default=1800.0)
    parser.add_argument("--completion-grace-s", type=float, default=90.0)
    parser.add_argument("--interrupt-wait-s", type=float, default=60.0)
    parser.add_argument("--max-continuations", type=int, default=3,
                        help="resume a session that ends before complete_task at most this many times")
    parser.add_argument("--skip-done", action="store_true", help="skip tasks already in results.jsonl")
    parser.add_argument("--wait-gateway-s", type=float, default=600.0, help="wait this long for the JiuwenSwarm Gateway")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from appworld import load_task_ids

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    args.run_label = args.run_label or run_dir.name
    args.experiment_name = args.experiment_name or "jiuwenswarm/{0}".format(args.run_label)
    task_ids = [t for t in args.task_ids.split(",") if t] if args.task_ids else load_task_ids(args.dataset)
    if args.limit:
        task_ids = task_ids[: args.limit]
    results_path = run_dir / "results.jsonl"
    done = set()
    if args.skip_done and results_path.exists():
        done = {json.loads(line)["task_id"] for line in results_path.read_text().splitlines() if line.strip()}

    bridge = AppWorldBridge(args.mcp_host, args.mcp_port)
    bridge.start()
    time.sleep(1.0)
    # The orchestrator starts this driver before JiuwenSwarm, so the MCP
    # server is already up when JiuwenSwarm connects to it.
    if not wait_for_gateway(args.gateway_url, args.wait_gateway_s):
        log.error("JiuwenSwarm Gateway %s not reachable after %ss", args.gateway_url, args.wait_gateway_s)
        return 2
    nonce = os.environ.get("JW_RUN_NONCE") or time.strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:4]
    log.info("MCP bridge at %s; %d tasks; run %s; nonce %s", bridge.url, len(task_ids), args.run_label, nonce)

    passed = ran = 0
    for index, task_id in enumerate(task_ids, 1):
        if task_id in done:
            continue
        started = real_time()
        try:
            record = run_task(args, bridge, task_id, nonce)
        except BridgeLinkLost as exc:
            log.error("task %s: %s; stopping the run", task_id, exc)
            return 3
        record["started"] = started
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        ran += 1
        passed += int(record["success"])
        log.info("[%d/%d] %s success=%s stop=%s steps=%d wall=%ss tools=%s (%d/%d passed)",
                 index, len(task_ids), task_id, record["success"], record["stop_reason"], record["steps"],
                 record["wall_s"], record["tool_calls"], passed, ran)
    if bridge.stale_calls:
        log.warning("%d execute_python calls arrived with no active task", bridge.stale_calls)
    return 0


if __name__ == "__main__":
    sys.exit(main())
