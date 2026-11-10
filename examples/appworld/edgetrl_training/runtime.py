"""JiuwenSwarm observers: metadata headers in, unchanged responses out.

Uses the pinned SDK's request-scoped LLM IDs. In particular, streaming chunk
callbacks run in child tasks; a counter stored inside those tasks is unsafe.
Tracing failures are swallowed here and invalidate reporting after the agent
finishes. They never become an agent exception or a tool result.
"""
from __future__ import annotations

from contextvars import ContextVar
import json
import logging
import os

from .trace import append, episode_dir, plain

log = logging.getLogger(__name__)
_bound: ContextVar[dict | None] = ContextVar("aw_training_episode", default=None)
_calls: dict[str, tuple[dict, str]] = {}
_sessions: dict[str, dict] = {}
_registered = None


def record(state: dict, **event) -> None:
    try:
        append(state["path"] / "trace.jsonl", event)
    except Exception:
        # Missing trace data is detected by build_steps/backend receipts.
        log.exception("AppWorld training trace write failed; agent continues")


def bind(conversation_id: str, session=None) -> dict | None:
    _bound.set(None)
    root = os.environ.get("AW_EDGETRL_TRACE_ROOT")
    if not root or not conversation_id:
        return None
    path = episode_dir(root, conversation_id)
    manifest = path / "manifest.json"
    log.debug("Training manifest lookup: %s exists=%s", manifest, manifest.exists())
    if not manifest.exists():
        return None
    state = json.loads(manifest.read_text())
    if not state.get("active"):
        return None
    state["path"] = path
    _bound.set(state)
    if session is not None:
        _sessions[session.get_session_id()] = state
    return state


def lookup(session=None) -> dict | None:
    # SDK rail callbacks may execute in child tasks. Bindings written into a
    # ContextVar there do not propagate into the caller; the SDK's injected
    # session gives a stable key across outer/inner agents and stream tasks.
    if session is not None:
        state = _sessions.get(session.get_session_id())
        if state is not None:
            return state
    return _bound.get()


def unbind(session=None) -> None:
    if session is not None:
        _sessions.pop(session.get_session_id(), None)
    _bound.set(None)


async def request_headers(*args, session=None, **kwargs):
    """SDK transform contract: return original args + copied kwargs/headers.

    `session` is callback-framework injection, not a provider request argument.
    No global ModelClient headers or request body fields are changed.
    """
    original = kwargs
    state = lookup(session)
    if state is None:
        return args, kwargs
    try:
        from openjiuwen.core.foundation.llm.call_scope import (
            get_current_llm_call_id, is_llm_observation_suppressed,
        )
        call_id = get_current_llm_call_id()
        if not call_id:
            raise ValueError("SDK supplied no request-scoped LLM ID")
        turn_type = "side" if kwargs.get("request_purpose") or is_llm_observation_suppressed() else "main"
        _calls[call_id] = (state, turn_type)
        headers = dict(kwargs.get("extra_headers") or {})
        headers.update({
            "X-Session-Id": state["session_id"],
            "X-Task-Instruction": state["instruction_header"],
            # EdgeTRL's existing routing "side" means force-local rescue
            # continuation. Observer helper classification must not select
            # that route: it only excludes the call from training collection.
            "X-Turn-Type": "main",
            "X-EdgeTRL-Trace-Type": turn_type,
            "X-EdgeTRL-Call-Id": call_id,
        })
        kwargs = {**kwargs, "extra_headers": headers}
        record(state, kind="request", call_id=call_id, turn_type=turn_type)
    except Exception as exc:
        record(state, kind="trace_error", error=f"request metadata: {exc}")
        log.exception("AppWorld training metadata failed; agent continues")
        return args, original
    return args, kwargs


async def response_observer(result=None, **kwargs):
    from openjiuwen.core.foundation.llm.call_scope import get_current_llm_call_id
    call_id = get_current_llm_call_id()
    entry = _calls.pop(call_id, None)
    if entry is None:
        return
    state, turn_type = entry
    try:
        record(state, kind="response", call_id=call_id, turn_type=turn_type, response=plain(result))
    except Exception as exc:
        record(state, kind="trace_error", error=f"response capture: {exc}")


def register() -> None:
    from openjiuwen.core.runner import Runner
    from openjiuwen.core.runner.callback.events import LLMCallEvents
    global _registered
    framework = Runner.callback_framework
    if _registered is framework:
        return
    for event in (LLMCallEvents.LLM_INVOKE_INPUT, LLMCallEvents.LLM_STREAM_INPUT):
        framework.register_sync(event, request_headers, callback_type="transform",
                                namespace="appworld_edgetrl_training")
    for event in (LLMCallEvents.LLM_INVOKE_OUTPUT, LLMCallEvents.LLM_STREAM_COMPLETED):
        framework.register_sync(event, response_observer, namespace="appworld_edgetrl_training")
    _registered = framework


def tool_result(ctx, state: dict) -> None:
    from openjiuwen.core.single_agent.ability_manager import resolve_tool_result_text
    try:
        inputs = ctx.inputs
        text = resolve_tool_result_text(inputs, ctx.exception)
        if text is None:
            raise ValueError("no model-facing tool result")
        record(state, kind="tool", tool_call_id=getattr(inputs.tool_call, "id", None),
               tool_name=inputs.tool_name, output=text,
               agent_error=ctx.exception is not None or text.startswith("Execution failed."))
    except Exception as exc:
        record(state, kind="trace_error", error=f"tool capture: {exc}")
