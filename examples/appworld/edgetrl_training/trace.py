"""Append-only cross-process traces and strict model/tool attribution.

This module has no AppWorld or JiuwenSwarm dependency. Neither response nor
tool-result text is truncated here; the original driver's display logs can
continue to use their existing truncation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def official_task_success(record: dict) -> bool:
    """Task correctness is independent of trace validity and recovery events."""
    grade = record.get("official_success")
    return bool(record["success"] if grade is None else grade)


def with_official_task_grade(record: dict) -> dict:
    """Return a reporting copy; retain an earlier overridden grade for audit."""
    result = dict(record)
    grade = official_task_success(record)
    if record["success"] != grade:
        result.setdefault("previous_recorded_success", record["success"])
    result["success"] = grade
    return result


def episode_dir(root: str | Path, conversation_id: str) -> Path:
    return Path(root) / hashlib.sha256(conversation_id.encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def append(path: Path, value: dict) -> None:
    # One writer process (JiuwenSwarm). A synchronous write has no await point,
    # so concurrently executing SDK tasks cannot interleave JSON records.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if value is None or isinstance(value, (str, int, float, bool, dict, list)):
        return value
    raise TypeError(f"unsupported trace value: {type(value).__name__}")


def build_steps(events: list[dict], backend_call_ids: list[str]) -> tuple[list[dict], list[str]]:
    """Join using backend receipt order, never tool count or response recency.

    A missing/duplicate response, retry, unknown tool, or failed model request
    invalidates the episode. Placeholder results let the backend discard an
    invalid episode and release its rollout slot without inventing rewards.
    """
    errors: list[str] = []
    requests: dict[str, dict] = {}
    responses: dict[str, dict] = {}
    tools: dict[str, dict] = {}
    for event in events:
        kind = event["kind"]
        if kind == "trace_error":
            errors.append(str(event.get("error")))
        elif kind == "request" and event["turn_type"] == "main":
            key = event["call_id"]
            if key in requests:
                errors.append(f"duplicate request {key}")
            requests[key] = event
        elif kind == "response" and event["turn_type"] == "main":
            key = event["call_id"]
            if key in responses:
                errors.append(f"duplicate response {key}")
            responses[key] = event["response"]
        elif kind == "tool":
            key = event["tool_call_id"]
            if not key or key in tools:
                errors.append(f"missing/duplicate tool id {key!r}")
            tools[key] = event
    local_ids = list(requests)
    if local_ids != backend_call_ids or len(set(backend_call_ids)) != len(backend_call_ids):
        errors.append("model request IDs differ from backend receipts (retry, gap, or concurrent request)")
    if set(responses) != set(requests):
        errors.append("model responses do not exactly cover main requests")
    consumed: set[str] = set()
    steps = []
    for index, call_id in enumerate(backend_call_ids):
        response = responses.get(call_id, {})
        results = []
        for call in response.get("tool_calls") or []:
            tool_id = call.get("id")
            if not tool_id or tool_id in consumed or tool_id not in tools:
                errors.append(f"unmatched/duplicate tool result {tool_id!r}")
                continue
            consumed.add(tool_id)
            results.append(tools[tool_id])
        steps.append({
            "turn_index": index,
            "assistant_output": json.dumps(response, ensure_ascii=False),
            "environment_output": json.dumps(results, ensure_ascii=False),
            "agent_error": any(result["agent_error"] for result in results),
        })
    if consumed != set(tools):
        errors.append("tool results do not exactly match model tool-call IDs")
    if not backend_call_ids:
        errors.append("no main model requests received by backend")
    return steps, errors
