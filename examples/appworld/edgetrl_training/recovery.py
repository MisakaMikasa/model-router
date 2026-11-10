"""Recover a completed router update without replaying its training batch."""
from __future__ import annotations

import json
from pathlib import Path
import struct


def baseline_recovery_plan(previous_run: Path) -> dict:
    """Keep every existing AppWorld grade, including observer-only failures."""
    previous_run = previous_run.resolve()
    status = json.loads((previous_run / "status.json").read_text())
    if status.get("training") is not False or status.get("phase") != "failed":
        raise ValueError("baseline recovery requires a stopped, failed baseline")
    task_ids = json.loads((previous_run / "task_ids.json").read_text())
    rows = [json.loads(line) for line in (previous_run / "episode/results.jsonl").read_text().splitlines()
            if line.strip()]
    completed_ids = [row["task_id"] for row in rows]
    if (len(set(task_ids)) != len(task_ids)
            or len(set(completed_ids)) != len(completed_ids)
            or not set(completed_ids) <= set(task_ids)
            or any(type(row.get("success")) is not bool for row in rows)):
        raise ValueError("baseline grades must be unique, boolean, and within the frozen task list")
    remaining = [task for task in task_ids if task not in set(completed_ids)]
    if not remaining:
        raise ValueError("baseline has no unattempted tasks")
    return {
        "previous_run": str(previous_run), "original_task_ids": task_ids,
        "completed_task_ids": completed_ids, "remaining_task_ids": remaining,
        "previous_passed": sum(row["success"] for row in rows),
        "previous_invalid_traces": sum(not row.get("edgetrl", {}).get("ok", False) for row in rows),
    }


def validate_weights(checkpoint: Path) -> None:
    """Check every safetensors shard is complete, without loading GPU weights."""
    json.loads((checkpoint / "config.json").read_text())
    index = checkpoint / "model.safetensors.index.json"
    names = (set(json.loads(index.read_text())["weight_map"].values())
             if index.exists() else {"model.safetensors"})
    for name in names:
        shard = checkpoint / name
        if shard.parent != checkpoint or not shard.is_file():
            raise ValueError(f"missing or invalid checkpoint shard {name}")
        with shard.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            if not 0 < size <= 64 * 1024 * 1024:
                raise ValueError(f"invalid safetensors header in {name}")
            header = json.loads(handle.read(size))
        tensors = [value for key, value in header.items() if key != "__metadata__"]
        end = max(value["data_offsets"][1] for value in tensors)
        if shard.stat().st_size != 8 + size + end:
            raise ValueError(f"incomplete checkpoint shard {name}")


def recovery_plan(previous_run: Path, *, _seen=None) -> dict:
    """Only admit contiguous, fully trained batches with settled task grades."""
    previous_run = previous_run.resolve()
    seen = set() if _seen is None else set(_seen)
    if previous_run in seen:
        raise ValueError("cycle in training recovery lineage")
    seen.add(previous_run)
    status = json.loads((previous_run / "status.json").read_text())
    planned_key_rotation = (status.get("phase") == "paused"
                            and status.get("pause_reason") == "api_key_rotation")
    if not status.get("training") or (status.get("phase") != "failed" and not planned_key_rotation):
        raise ValueError("recovery requires a stopped, failed training run")
    if planned_key_rotation:
        return _published_recovery_plan(previous_run, status, seen)
    if (previous_run / "recovery.json").exists():
        return _published_recovery_plan(previous_run, status, seen)
    task_ids = json.loads((previous_run / "task_ids.json").read_text())
    rows = [json.loads(line) for line in (previous_run / "episode/results.jsonl").read_text().splitlines()
            if line.strip()]
    completed = [row for row in rows if row.get("edgetrl", {}).get("ok")
                 and row["edgetrl"].get("delivery") == "settled"]
    completed_ids = [row["task_id"] for row in completed]
    if len(set(completed_ids)) != len(completed_ids) or not set(completed_ids) <= set(task_ids):
        raise ValueError("completed tasks are duplicated or outside the frozen task list")
    metrics_files = sorted((previous_run / "backend/training/reinforce_pp").glob(
        "reinforce-pp-*/reinforce-pp_metrics.json"))
    metrics = [json.loads(path.read_text()) for path in metrics_files]
    metrics.sort(key=lambda metric: metric["policy_version"])
    if not metrics or [m["policy_version"] for m in metrics] != list(range(len(metrics))):
        raise ValueError("recovery requires contiguous training versions from the base router")
    latest = metrics[-1]["policy_version"] + 1
    if ("driver exit 4" in status.get("error", "")
            and (previous_run / f"backend/training/reinforce_pp/merged-v{latest}").is_dir()):
        return _published_recovery_plan(previous_run, status, seen)
    if any(m["method"] != "reinforce_pp" or m.get("rejected_episodes")
           or m["trained_episodes"] != m["collected_episodes"] for m in metrics):
        raise ValueError("an update did not train all of its episodes")
    if sum(m["trained_episodes"] for m in metrics) != len(completed):
        raise ValueError("settled tasks do not exactly cover completed optimizer updates")
    # Recover only the known failure: a fully merged checkpoint rejected during
    # serving because another process claimed the GPU. Other errors need review.
    serving_log = (previous_run / "backend/logs/complexity_classifier.log").read_text(errors="replace")
    if "less than desired GPU memory utilization" not in serving_log:
        raise ValueError("failed serving candidate was not a confirmed GPU memory collision")
    version = metrics[-1]["policy_version"] + 1
    checkpoint = previous_run / f"backend/training/reinforce_pp/merged-v{version}.failed"
    validate_weights(checkpoint)
    completed_set = set(completed_ids)
    remaining = [task for task in task_ids if task not in completed_set]
    if not remaining or len(remaining) % 10:
        raise ValueError("remaining tasks must form complete ten-episode updates")
    return {
        "previous_run": str(previous_run), "checkpoint": str(checkpoint),
        "policy_version": version, "completed_task_ids": completed_ids,
        "previous_passed": sum(bool(row["success"]) for row in completed),
        "remaining_task_ids": remaining, "completed_updates": len(metrics),
        "original_task_ids": task_ids,
        "optimizer_state": "fresh per-update optimizer, matching the existing trainer",
    }


def _published_recovery_plan(previous_run: Path, status: dict, seen: set) -> dict:
    """Resume a published update, recollecting every episode not optimized yet."""
    planned_key_rotation = (status.get("phase") == "paused"
                            and status.get("pause_reason") == "api_key_rotation")
    if "driver exit 4" not in (status.get("error") or "") and not planned_key_rotation:
        raise ValueError("published recovery requires a confirmed trace/reporting stop")
    task_ids = json.loads((previous_run / "task_ids.json").read_text())
    if (previous_run / "recovery.json").exists():
        lineage = json.loads((previous_run / "recovery.json").read_text())
        parent = recovery_plan(Path(lineage["previous_run"]), _seen=seen)
        if (lineage["policy_version"] != parent["policy_version"]
                or lineage["completed_task_ids"] != parent["completed_task_ids"]
                or Path(lineage["checkpoint"]).resolve() != Path(parent["checkpoint"]).resolve()):
            raise ValueError("recovery lineage differs from the audited parent")
    else:
        # A fresh run can also stop after a published checkpoint. Audit its
        # archived batches exactly as for a continuation; skip optimized tasks
        # only, and recollect any partial, unoptimized window under that policy.
        source = Path(status["router_model"])
        validate_weights(source)
        parent = {"policy_version": 0, "completed_task_ids": [],
                  "remaining_task_ids": task_ids, "original_task_ids": task_ids,
                  "checkpoint": str(source), "completed_updates": 0, "previous_passed": 0}
    if task_ids != parent["remaining_task_ids"]:
        raise ValueError("recovered task list differs from the parent's remaining tasks")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("recovery task list contains duplicates")
    rows = [json.loads(line) for line in (previous_run / "episode/results.jsonl").read_text().splitlines()
            if line.strip()]
    ids = [row["task_id"] for row in rows]
    if len(set(ids)) != len(ids) or not set(ids) <= set(task_ids):
        raise ValueError("recovered grades are duplicated or outside the frozen task list")
    completed = {row["edgetrl"]["session_id"]: row for row in rows
                 if row.get("edgetrl", {}).get("ok")
                 and row["edgetrl"].get("delivery") == "settled"}
    if len(completed) != sum(bool(row.get("edgetrl", {}).get("ok")) for row in rows):
        raise ValueError("valid recovered grades must have unique, settled sessions")
    metrics = [json.loads(path.read_text()) for path in
               (previous_run / "backend/training/reinforce_pp").glob("reinforce-pp-*/reinforce-pp_metrics.json")]
    metrics.sort(key=lambda metric: metric["policy_version"])
    start = parent["policy_version"]
    if not metrics or [m["policy_version"] for m in metrics] != list(range(start, start + len(metrics))):
        raise ValueError("published updates must be contiguous from the recovered policy")
    trained = []
    trained_sessions = set()
    archive = previous_run / "backend/runtime/batch_archive"
    for metric in metrics:
        if (metric["method"] != "reinforce_pp" or metric.get("rejected_episodes")
                or metric["trained_episodes"] != metric["collected_episodes"]
                or metric["trained_episodes"] != 10):
            raise ValueError("published update must train ten complete episodes")
        version = metric["policy_version"]
        batches = list(archive.glob(f"router_reinforce_pp_batch_v{version}_*.jsonl"))
        if len(batches) != 1:
            raise ValueError("published update needs exactly one archived batch")
        samples = [json.loads(line) for line in batches[0].read_text().splitlines() if line.strip()]
        if len(samples) != metric["trained_samples"]:
            raise ValueError("archived sample count differs from optimizer metrics")
        episodes = {}
        for sample in samples:
            if sample["policy_version"] != version or sample.get("valid") is not True:
                raise ValueError("archived batch contains an invalid or mixed-policy sample")
            episodes.setdefault(sample["episode_id"], []).append(sample)
        if len(episodes) != metric["trained_episodes"]:
            raise ValueError("archived episode count differs from optimizer metrics")
        for session, turns in episodes.items():
            row = completed.get(session)
            if row is None or session in trained_sessions:
                raise ValueError("optimized episode has no unique settled grade")
            if (sorted(turn["turn_index"] for turn in turns) != list(range(row["edgetrl"]["model_turns"]))
                    or any(turn["task_id"] != row["task_id"] for turn in turns)):
                raise ValueError("optimized episode does not contain every attributed turn")
            trained_sessions.add(session)
            trained.append(row)
    version = start + len(metrics)
    checkpoint = previous_run / f"backend/training/reinforce_pp/merged-v{version}"
    dynamic = json.loads((previous_run / "backend/conf/dynamic_config.json").read_text())
    proxy_log = (previous_run / "backend/logs/proxy_server.log").read_text(errors="replace")
    if (Path(dynamic["router"]["model_path"]).resolve() != checkpoint.resolve()
            or f"published policy version {version} (batch kept at " not in proxy_log):
        raise ValueError("latest optimizer update was not confirmed published")
    validate_weights(checkpoint)
    completed_ids = parent["completed_task_ids"] + [row["task_id"] for row in trained]
    if len(set(completed_ids)) != len(completed_ids):
        raise ValueError("a task was optimized more than once across recovery runs")
    original_ids = parent["original_task_ids"]
    remaining = [task for task in original_ids if task not in set(completed_ids)]
    if not remaining or len(remaining) % 10:
        raise ValueError("remaining tasks must form complete ten-episode updates")
    return {
        "previous_run": str(previous_run), "checkpoint": str(checkpoint),
        "source_checkpoint": parent["checkpoint"], "policy_version": version,
        "completed_task_ids": completed_ids,
        "previous_passed": parent["previous_passed"] + sum(bool(row["success"]) for row in trained),
        "remaining_task_ids": remaining, "original_task_ids": original_ids,
        "completed_updates": parent["completed_updates"] + len(metrics),
        "recollect_untrained_task_ids": [row["task_id"] for session, row in completed.items()
                                        if session not in trained_sessions],
        "retry_invalid_task_ids": [row["task_id"] for row in rows if not row.get("edgetrl", {}).get("ok")],
        "optimizer_state": "fresh per-update optimizer, matching the existing trainer",
    }


def validate_serving_response(result: dict) -> None:
    import math
    probabilities = result.get("behavior_probabilities")
    if (result.get("action_code") not in {"A", "B", "C", "D", "E"}
            or not isinstance(probabilities, list) or len(probabilities) != 5
            or any(not isinstance(p, (int, float)) or not math.isfinite(p) or p < 0 for p in probabilities)
            or abs(sum(probabilities) - 1.0) > 1e-4):
        raise ValueError("recovered router did not return a valid constrained-action distribution")
