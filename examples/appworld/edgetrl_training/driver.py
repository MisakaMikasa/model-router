"""Post-episode training coordination, entirely outside the agent loop."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import uuid

from .trace import build_steps, episode_dir, official_task_success, write_json
from gateway_runtime import PROTOCOL

log = logging.getLogger(__name__)


def request_json(url: str, payload=None, *, attempts=4, timeout=60.0):
    """Retry the identical outcome body on transport, 429, and 5xx failures."""
    encoded = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    for attempt in range(attempts):
        retry_after = None
        try:
            request = Request(url, data=encoded, headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=timeout) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise RuntimeError(f"EdgeTRL HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc
            retry_after = exc.headers.get("Retry-After")
            failure = exc
        except (URLError, TimeoutError, OSError) as exc:
            failure = exc
        if attempt + 1 == attempts:
            raise RuntimeError(f"EdgeTRL delivery failed after {attempts} attempts: {failure}") from failure
        try:
            delay = min(30.0, max(0.0, float(retry_after))) if retry_after else 2.0 ** attempt
        except ValueError:
            delay = 2.0 ** attempt
        time.sleep(delay)


def prepare(episode) -> None:
    args = episode.args
    root = Path(args.edgetrl_trace_root).resolve()
    path = episode_dir(root, episode.session_id)
    instruction = str(episode.world.task.instruction)
    group_id = f"appworld:{args.edgetrl_collection}:{episode.task_id}"
    size = args.rollouts_per_task
    session_id = f"{group_id}:r{args.edgetrl_rollout_index}:{uuid.uuid4().hex}"
    manifest = {
        "active": True,
        "conversation_id": episode.session_id,
        "session_id": session_id,
        "task_id": episode.task_id,
        "task_instruction": instruction,
        # HTTP headers must be ASCII and have no control/newline characters.
        # The outcome retains the full original Unicode instruction.
        "instruction_header": " ".join(instruction.split()).encode("ascii", "replace").decode()[:2000],
        "group": ({"rollout_group_id": group_id, "rollout_index": args.edgetrl_rollout_index,
                   "rollout_group_size": size} if size > 1 else {}),
    }
    write_json(path / "manifest.json", manifest)
    episode.edgetrl_path = path


def finish(episode, record: dict) -> None:
    """Called after grading AND closing AppWorld's frozen-clock world.

    Failures are recorded, not raised into Tina's agent. The outer coordinator
    stops before the next episode if data is invalid or delivery is unresolved.
    """
    args = episode.args
    result = record["edgetrl"] = {"ok": False}
    path = getattr(episode, "edgetrl_path", None)
    if path is None:
        result["error"] = "episode manifest was not created; nothing submitted"
        return
    try:
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["active"] = False
        write_json(path / "manifest.json", manifest)
        result["session_id"] = manifest["session_id"]
        result["artifacts"] = str(path)
        base = args.edgetrl_url.rstrip("/")
        trace_url = base + "/admin/episode_trace/" + quote(manifest["session_id"], safe="")
        _, receipt = request_json(trace_url)
        ids = receipt["model_call_ids"]
        trace_path = path / "trace.jsonl"
        events = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()] if trace_path.exists() else []
        steps, errors = build_steps(events, ids)
        if record.get("error") or record["chat_errors"]:
            errors.append("agent/driver error")
        lifecycle = record.get("driver_lifecycle", {})
        if lifecycle.get("protocol") != PROTOCOL or lifecycle.get("verified") is not True:
            errors.append("unverified driver lifecycle")
        truncated = record["stop_reason"] in {"timeout", "max_steps", "driver_error"}
        payload = {
            "session_id": manifest["session_id"], "task_id": manifest["task_id"],
            "task_instruction": manifest["task_instruction"],
            "score": float(official_task_success(record)), "valid": not errors,
            "stop_reason": record["stop_reason"], "truncated": truncated,
            "step_results": steps, **manifest["group"],
        }
        if all(ids):
            payload["model_call_ids"] = ids
        write_json(path / "outcome.json", payload)
        write_json(path / "validation.json", {"errors": errors, "model_turns": len(ids)})
        result.update({"trace_valid": not errors, "model_turns": len(ids), "errors": errors})
        if not args.edgetrl_report:
            result.update(ok=not errors, delivery="recorded_only")
            return
        if not receipt.get("task_level_online"):
            raise RuntimeError("backend task-level online training is disabled; outcome retained locally")
        if bool(manifest["group"]) != receipt.get("process_grpo", False):
            raise RuntimeError("rollout grouping does not match the backend's training method")
        status, response = request_json(base + "/admin/episode_outcome", payload)
        delivery = {"http_status": status, "response": response,
                    "state": "accepted" if status == 202 else "settled"}
        write_json(path / "delivery.json", delivery)
        if status == 202:
            started = time.monotonic()
            deadline = started + args.edgetrl_settlement_timeout_s
            last_progress = started
            log.info("EdgeTRL settlement accepted task=%s session=%s turns=%d timeout_s=%.1f",
                     episode.task_id, manifest["session_id"], len(ids), args.edgetrl_settlement_timeout_s)
            while time.monotonic() < deadline:
                _, receipt = request_json(trace_url)
                if receipt["finalized"]:
                    delivery.update(state="settled", settlement=receipt.get("settlement"))
                    settlement = receipt.get("settlement") or {}
                    log.info("EdgeTRL settlement completed task=%s session=%s elapsed_s=%.1f samples=%s discarded=%s",
                             episode.task_id, manifest["session_id"], time.monotonic() - started,
                             settlement.get("samples_finalized"), settlement.get("discarded"))
                    break
                now = time.monotonic()
                if now - last_progress >= 30:
                    log.info("EdgeTRL settlement waiting task=%s session=%s elapsed_s=%.1f remaining_s=%.1f "
                             "pending=%s backend_turns=%d",
                             episode.task_id, manifest["session_id"], now - started, max(0, deadline - now),
                             receipt.get("pending"), len(receipt.get("model_call_ids", [])))
                    last_progress = now
                time.sleep(1)
            else:
                log.error("EdgeTRL settlement timeout task=%s session=%s elapsed_s=%.1f "
                          "trace_valid=%s pending=%s finalized=%s",
                          episode.task_id, manifest["session_id"], time.monotonic() - started,
                          not errors, receipt.get("pending"), receipt.get("finalized"))
                raise RuntimeError("outcome accepted but settlement is still pending")
            write_json(path / "delivery.json", delivery)
        settlement = delivery.get("settlement") or delivery.get("response") or {}
        result.update(ok=not errors, delivery=delivery["state"],
                      discarded=bool(settlement.get("discarded")),
                      discard_reason=settlement.get("discard_reason"))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        log.exception("Training reporting failed after task %s finished", episode.task_id)
        try:
            write_json(path / "reporting_error.json", result)
        except OSError:
            # Preserve the ordinary task result even when the trace filesystem
            # is unavailable. The caller still sees ok=False and stops safely.
            log.exception("Could not persist reporting error; ordinary task result remains available")
