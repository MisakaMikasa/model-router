#!/usr/bin/env python3
"""Wait for a GPU, evaluate a router or run REINFORCE++/GRPO, then clean up.

Run through appworld_edgetrl.sh. This process can be detached from the terminal;
status.json and watcher.log remain the source of truth while it waits/runs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
from functools import partial
import hashlib
import json
import math
import os
import re
import shlex
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

import psutil
from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/appworld_edgetrl.sh"
sys.path.insert(0, str(REPO / "examples/appworld"))
from edgetrl_training.trace import official_task_success, write_json
from edgetrl_training.recovery import baseline_recovery_plan, recovery_plan, validate_serving_response, validate_weights

PORTS = (37710, 37711, 37713, 8790, 28092, 29000, 29001, 5181)
BASE_MODEL = "/data/r50058044/models/Qwen3.5-0.8B"
JOB_TMP_ROOT = Path("/data/r50058044/.tmp")
TASK_RECOVERY_EXIT = 7


def stop_task_processes(env, driver_pid, agent_ports):
    """Stop only this job's CPU processes; verify children, not just their parent."""
    pid_file = REPO / env["E2E_STATE_DIR"] / "pids/jiuwenswarm.json"
    owner = json.loads(pid_file.read_text())
    owner_pid = int(owner["pid"])
    groups = {driver_pid, owner_pid}
    try:
        process = psutil.Process(owner_pid)
        if (process.environ().get("JIUWENSWARM_HOME") != env["JIUWENSWARM_HOME"]
                or process.create_time() > owner["started"] + 1
                or os.getpgid(owner_pid) != owner_pid):
            raise RuntimeError("agent PID file does not identify this job's launcher")
    except psutil.NoSuchProcess:
        pass

    def survivors():
        alive = []
        for process in psutil.process_iter(["pid", "uids", "status"]):
            if process.info["uids"].real != os.getuid() or process.info["status"] == psutil.STATUS_ZOMBIE:
                continue
            try:
                group = os.getpgid(process.pid)
                settings = process.environ() if group not in groups else {}
                owned = (settings.get("JIUWENSWARM_SUPERVISOR_PID") == str(owner_pid)
                         and settings.get("JIUWENSWARM_HOME") == env["JIUWENSWARM_HOME"])
                if group in groups or owned:
                    groups.add(group)
                    alive.append(process.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
                pass
        return alive

    for signum, seconds in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        deadline, signalled = time.monotonic() + seconds, set()
        while True:
            alive = survivors()
            for group in groups - signalled:
                try:
                    os.killpg(group, signum)
                except ProcessLookupError:
                    pass
                signalled.add(group)
            if not alive:
                if occupied_ports(agent_ports):
                    raise RuntimeError("agent/MCP ports still occupied after task cleanup")
                pid_file.unlink(missing_ok=True)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(.2)
    raise RuntimeError("old agent processes survived task cleanup")


def settle_task_failure(record, *, backend_url, training):
    """Called only after agent/MCP death and proxy drain have been verified."""
    if record.get("edgetrl", {}).get("delivery") == "deferred":
        from edgetrl_training.driver import finish
        episode = SimpleNamespace(task_id=record["task_id"],
            edgetrl_path=Path(record["edgetrl"]["artifacts"]),
            args=SimpleNamespace(edgetrl_url=backend_url, edgetrl_report=training,
                                 edgetrl_settlement_timeout_s=2000))
        finish(episode, record)
    report = record.get("edgetrl", {})
    settled = (report.get("delivery") == "settled" and report.get("discarded")
               if training else report.get("delivery") == "recorded_only")
    if not settled:
        raise RuntimeError("failed task has no confirmed discard/observer receipt")
    record["recovery_completed"] = True


def recover_task_failure(record, env, driver_pid, agent_ports, *, backend_url, training):
    stop_task_processes(env, driver_pid, agent_ports)
    deadline = time.monotonic() + 600
    while True:
        with urlopen(backend_url + "/status", timeout=15) as response:
            inflight = json.load(response).get("requests_in_flight")
        if inflight == 0:
            break
        if inflight is None or time.monotonic() >= deadline:
            raise RuntimeError("cannot verify proxy drain after task failure")
        time.sleep(1)
    settle_task_failure(record, backend_url=backend_url, training=training)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def gpu_snapshot():
    fields = "index,uuid,memory.used,memory.free,memory.total,utilization.gpu"
    raw = subprocess.check_output([
        "nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True, timeout=15)
    busy = {}
    for row in csv.reader(processes.splitlines()):
        if row:
            uuid, pid = (value.strip() for value in row)
            busy.setdefault(uuid, []).append(int(pid))
    result = []
    for row in csv.reader(raw.splitlines()):
        index, uuid, used, free, total, util = (value.strip() for value in row)
        result.append({"index": int(index), "uuid": uuid, "used_mib": int(used), "free_mib": int(free),
                       "total_mib": int(total), "utilization": int(util),
                       "compute_pids": busy.get(uuid, [])})
    return result


def eligible(gpu, min_free_mib=36 * 1024, max_utilization=10, *, shared_memory_fraction=None,
             shared_headroom_mib=2048):
    if shared_memory_fraction is not None:
        # vLLM reserves a fraction of total device memory, not free memory.
        return gpu["free_mib"] >= math.ceil(gpu["total_mib"] * shared_memory_fraction) + shared_headroom_mib
    # User-authorized exception for GPU 2's small stale workers. Use reported
    # memory.used, not total-free: the latter also includes reserved memory.
    if gpu["index"] == 2:
        return gpu["used_mib"] < 2048 and gpu["free_mib"] >= min_free_mib
    return (gpu["free_mib"] >= min_free_mib
            and gpu["utilization"] <= max_utilization
            and not gpu["compute_pids"])


def stable_candidate(snapshot, first_seen, now, stable_seconds, *, eligibility=eligible):
    available = {gpu["uuid"]: gpu for gpu in snapshot if eligibility(gpu)}
    for uuid in list(first_seen):
        if uuid not in available:
            del first_seen[uuid]
    for uuid in available:
        first_seen.setdefault(uuid, now)
    ready = [gpu for uuid, gpu in available.items()
             if now - first_seen[uuid] >= stable_seconds]
    return min(ready, key=lambda gpu: (-gpu["free_mib"], gpu["index"])) if ready else None


def occupied_ports(ports=PORTS):
    occupied = []
    for port in ports:
        with socket.socket() as sock:
            sock.settimeout(.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                occupied.append(port)
    return occupied


def reserve_gpu(state_dir, candidate, *, shared_memory_fraction=None, shared_headroom_mib=2048,
                concurrent_shared_training=False, shared_eval_slot=1, shared_training_slot=1):
    """Atomically claim a GPU across jobs, then repeat the eligibility check."""
    suffix = "-shared-baseline" if shared_memory_fraction is not None else ""
    if concurrent_shared_training:
        suffix = "-shared-training" if shared_training_slot == 1 else f"-shared-training-{shared_training_slot}"
    elif shared_memory_fraction is not None and shared_eval_slot != 1:
        suffix = f"-shared-eval-{shared_eval_slot}"
    reservation = (state_dir / f"gpu-{candidate['index']}{suffix}.lock").open("a+")
    try:
        fcntl.flock(reservation, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        reservation.close()
        return None
    try:
        confirmed = next(gpu for gpu in gpu_snapshot() if gpu["uuid"] == candidate["uuid"])
        if eligible(confirmed, shared_memory_fraction=shared_memory_fraction,
                    shared_headroom_mib=shared_headroom_mib):
            return reservation, confirmed
    except BaseException:
        reservation.close()
        raise
    reservation.close()
    return None


def baseline_config(source, old_instance, instance, gpu):
    # Never turn a trained configuration into a baseline silently.
    if source["router"]["training_enabled"] or source["inference"]["training_enabled"]:
        raise ValueError("baseline source must have both training flags disabled")
    if source["router"]["model_path"] != BASE_MODEL:
        raise ValueError("baseline requires the original Qwen3.5-0.8B router")
    return relocate_config(source, old_instance, instance, gpu)


def evaluation_config(source, old_instance, instance, gpu, *, checkpoint):
    if source["router"]["training_enabled"] or source["inference"]["training_enabled"]:
        raise ValueError("evaluation source must have both training flags disabled")
    if Path(source["router"]["model_path"]).resolve() != checkpoint:
        raise ValueError("evaluation router must match the explicitly selected checkpoint")
    result = relocate_config(source, old_instance, instance, gpu)
    result["router"]["model_path"] = str(checkpoint)
    return result


def fixed_model_config(source, old_instance, instance, gpu, *, tier):
    router = source["router"]
    if (router["training_enabled"] or source["inference"]["training_enabled"]
            or not router["enabled"] or router["complexity_classifier"]
            or router.get("fixed_capability_level") != tier
            or router.get("local_capability_level") != "NONE"
            or not router.get("cloud_models", {}).get(tier)):
        raise ValueError("fixed-model evaluation requires a cloud-only fixed tier and disabled training/classifier")
    return relocate_config(source, old_instance, instance, "")


def local_model_config(source, old_instance, instance, gpu, *, model):
    router = source["router"]
    if (router["training_enabled"] or source["inference"]["training_enabled"]
            or not router["enabled"] or router["complexity_classifier"]
            or router.get("fixed_capability_level") != "SIMPLE"
            or router.get("local_capability_level") != "SIMPLE"
            or router.get("privacy_enforcement")
            or not router.get("experiment_fail_on_fallback")
            or Path(source["inference"]["model_path"]).resolve() != model):
        raise ValueError("local evaluation requires the selected local model, fixed local routing, and disabled training/classifier/privacy")
    return relocate_config(source, old_instance, instance, gpu)


def relocate_config(source, old_instance, instance, gpu):
    def copy(value):
        if isinstance(value, str):
            return value.replace(str(old_instance), str(instance))
        if isinstance(value, dict):
            return {key: copy(item) for key, item in value.items()}
        if isinstance(value, list):
            return [copy(item) for item in value]
        return value

    result = copy(source)
    for role in ("inference", "judge", "router", "training"):
        result["runtime"][f"cuda_visible_devices_{role}"] = str(gpu)
    return result


def training_config(source, old_instance, instance, gpu, *, expected_model_path=BASE_MODEL, cost_ref=0.20,
                    method="reinforce_pp", min_rounds=None, init_checkpoint=None):
    training = source["router"]["training"]
    if (source["inference"]["training_enabled"]
            or not source["router"]["training_enabled"]
            or Path(source["router"]["model_path"]).resolve() != Path(expected_model_path).resolve()
            or method not in {"reinforce_pp", "grpo"}
            or training["method"] != method
            or not training["task_level_online"]
            or training["task_level_reward_mode"] not in {"hindsight", "terminal"}):
        raise ValueError("training requires the audited router and matching online reward method")
    result = relocate_config(source, old_instance, instance, gpu)
    settings = result["router"]["training"]
    settings["min_rounds_to_train"] = min_rounds if min_rounds is not None else (5 if method == "grpo" else 10)
    if init_checkpoint is not None:
        result["router"]["model_path"] = str(init_checkpoint)
        settings["policy_model_path"] = str(init_checkpoint)
    settings["task_level_cost_weight"] = 0.5
    settings["task_level_cost_ref"] = cost_ref
    # Apply the current attempt budget to fresh and recovered jobs alike;
    # archived run configurations are historical and must remain unchanged.
    settings.setdefault("hindsight_judge", {}).update(
        max_output_tokens=64000, timeout_seconds=300.0, max_attempts=3,
    )
    return result


def shift_ports(source, offset):
    """Move fresh or recovered configurations to one requested port namespace."""
    delta = offset - (source["proxy"]["port"] - 37711)
    for section in ("inference", "judge", "router", "proxy"):
        source[section]["port"] += delta
        if "nccl_port" in source[section]:
            source[section]["nccl_port"] += delta
    for key in ("nccl_port_inference", "nccl_port_judge"):
        source["runtime"][key] += delta


def load_dataset_ids(env, dataset):
    output = subprocess.check_output([
        str(Path(env["AW_VENV"]) / "bin/python"), "-c",
        "import json, sys; from appworld import load_task_ids; "
        "print(json.dumps(load_task_ids(sys.argv[1])))", dataset,
    ], cwd=env["APPWORLD_ROOT"], text=True, timeout=60)
    return json.loads(output)


def training_task_ids(path, train, challenge):
    requested = json.loads(path.read_text())
    allowed = set(train) | set(challenge)
    if (not isinstance(requested, list) or len(requested) != len(train)
            or any(not isinstance(task, str) for task in requested)
            or len(set(requested)) != len(train) or not set(requested) <= allowed):
        raise ValueError("Training task list must contain 90 unique train or test_challenge task IDs")
    selected = set(requested)
    scenarios = {task.rsplit("_", 1)[0] for task in requested}
    if any(task.rsplit("_", 1)[0] in scenarios and task not in selected for task in allowed):
        raise ValueError("Training task list must retain all variants of each selected scenario")
    return requested


def isolated_environment(env, run, instance, offset):
    """Separate homes, traces, ports and pid files for concurrent jobs."""
    # vLLM appends a UUID socket name to TMPDIR; sockaddr_un allows only 107
    # bytes for the whole path. Experiment directories are too long for it.
    temporary = JOB_TMP_ROOT / ("aw-" + hashlib.sha256(str(run).encode()).hexdigest()[:12])
    if len(os.fsencode(str(temporary))) + 1 + 36 > 107:
        raise ValueError("Job temporary directory exceeds the vLLM Unix socket path limit")
    temporary.mkdir(parents=True, exist_ok=True, mode=0o700)
    changes = {
        "EDGETRL_INSTANCE": str(instance),
        "E2E_STATE_DIR": str(run.relative_to(REPO) / "services"),
        "JIUWENSWARM_HOME": str(run / "jw-home"),
        "JIUWENSWARM_DATA_DIR": str(run / "jw-home/.jiuwenswarm"),
        "JW_WORKSPACE_ROOT": str(run / "workspaces"),
        "AW_EDGETRL_TRACE_ROOT": str(run / "traces"),
        # Freeze the selected prompt profile in job.env as well as inheriting
        # it now, so later commands use the same profile for this job.
        "AW_AGENT_PROFILE": env.get("AW_AGENT_PROFILE", "tina"),
        "AW_MAX_COMPLETION_TOKENS": env.get("AW_MAX_COMPLETION_TOKENS", "10000"),
        "AW_OFFICIAL_TASK_GRADES": "1",
        "TMPDIR": str(temporary),
        "JW_API_BASE": f"http://127.0.0.1:{37711 + offset}/v1",
        "AW_MCP_PORT": str(8790 + offset),
    }
    if env.get("AW_APPWORLD_PROMPT_ADDENDUM_FILE"):
        changes["AW_APPWORLD_PROMPT_ADDENDUM_FILE"] = env["AW_APPWORLD_PROMPT_ADDENDUM_FILE"]
    for role, port in {"AGENT_SERVER": 28092, "WEB": 29000,
                       "GATEWAY": 29001, "FRONTEND": 5181}.items():
        changes[f"JW_{role}_PORT"] = str(port + offset)
        changes[f"JIUWENSWARM_{role}_PORT"] = str(port + offset)
    changes["JW_GATEWAY_URL"] = f"ws://127.0.0.1:{29001 + offset}/tui"
    for folder in ("services", "tmp", "traces", "workspaces"):
        (run / folder).mkdir(parents=True, exist_ok=True)
    env_file = run / "job.env"
    env_file.write_text("source " + shlex.quote(str(REPO / "configs/aw_edgetrl.env")) + "\n"
                        + "\n".join(f"export {key}={shlex.quote(value)}"
                                    for key, value in changes.items()) + "\n")
    return {**env, **changes, "AW_EDGETRL_ENV_FILE": str(env_file)}


def results_summary(path, expected_ids, rollouts_per_task=1):
    text = path.read_text() if path.exists() else ""
    lines = text.splitlines()
    # The driver may be in the middle of appending its latest result.
    if text and not text.endswith("\n"):
        lines = lines[:-1]
    rows = [json.loads(line) for line in lines if line.strip()]
    ids = [(row["task_id"], row.get("rollout_index", 0)) for row in rows]
    expected = {(task_id, index) for task_id in expected_ids for index in range(rollouts_per_task)}
    return {"graded": len(rows), "passed": sum(official_task_success(row) for row in rows),
            "expected": len(expected),
            "complete": len(ids) == len(set(ids)) == len(expected) and set(ids) == expected,
            "invalid_traces": sum(not row.get("edgetrl", {}).get("ok", False) for row in rows),
            "recovered_task_failures": sum(bool(row.get("recovery_completed")) for row in rows),
            "unhandled_invalid_traces": sum(not row.get("edgetrl", {}).get("ok", False)
                                             and not row.get("recovery_completed") for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--mode", choices=("baseline", "evaluation", "fixed", "local", "reinforce_pp", "grpo"), default="baseline")
    parser.add_argument("--dataset", choices=("train", "dev", "test_normal", "test_challenge"),
                        help="AppWorld split (default: train for training, test_normal for evaluation)")
    parser.add_argument("--fixed-tier", choices=("SIMPLE", "MEDIUM", "COMPLEX", "RESEARCH", "REASONING"), help="fixed-model evaluation tier")
    parser.add_argument("--local-model", type=Path, help="explicit local downstream model for --mode local")
    parser.add_argument("--api-key-file", type=Path, help="load this job's OpenRouter key instead of the default key")
    parser.add_argument("--eval-checkpoint", type=Path, help="explicit router checkpoint for trained-policy evaluation")
    parser.add_argument("--policy-label", help="required policy label for trained-policy evaluation")
    parser.add_argument("--resume-run", type=Path, help="recover the completed candidate from a failed REINFORCE++ run")
    parser.add_argument("--resume-baseline-run", "--resume-evaluation-run", dest="resume_baseline_run",
                        type=Path, help="run only unattempted tasks from a stopped baseline or policy evaluation")
    parser.add_argument("--continuation-plan", type=Path,
                        help="audited remaining tasks and, for training, a published checkpoint")
    parser.add_argument("--gpu", type=int, help="wait for this specific GPU")
    parser.add_argument("--start-now", action="store_true", help="skip stability delay for an explicitly selected GPU")
    parser.add_argument("--share-gpu", action="store_true", help="allow one extra job on an explicit GPU with router memory plus headroom (8 GiB for training, 2 GiB for evaluation)")
    parser.add_argument("--shared-eval-slot", type=int, choices=(1, 2), default=1,
                        help="reserve a separate shared slot for a second concurrent evaluation")
    parser.add_argument("--concurrent-shared-training", action="store_true",
                        help="use a separate shared training slot with 16 GiB of optimizer headroom")
    parser.add_argument("--shared-training-slot", type=int, choices=(1, 2, 3), default=1,
                        help="select a separate GPU reservation for concurrent training")
    parser.add_argument("--allow-invalid-eval-traces", action="store_true",
                        help="continue evaluation while recording passive observer errors; forbidden for training")
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--stable-seconds", type=float, default=60)
    parser.add_argument("--cost-ref", type=float, default=0.20, help="training cost reference in USD")
    parser.add_argument("--min-rounds", type=int,
                        help="complete task groups per GRPO update or episodes per REINFORCE++ update")
    parser.add_argument("--training-init-checkpoint", type=Path,
                        help="merged router weights for a fresh training run with empty optimizer state")
    parser.add_argument("--task-order-file", type=Path,
                        help="JSON list ordering every task in the training split")
    parser.add_argument("--training-task-file", type=Path,
                        help="JSON list replacing whole training scenarios with test_challenge scenarios")
    parser.add_argument("--prepare-only", action="store_true",
                        help="write the effective job config and task list without starting services")
    parser.add_argument("--train-task-limit", type=int,
                        help="train on the first N tasks in the selected order")
    parser.add_argument("--job-name", help="separate lock and status pointer for a concurrent experiment")
    parser.add_argument("--port-offset", type=int, help="isolated service port offset (training default: 100)")
    args = parser.parse_args()
    is_training = args.mode in {"reinforce_pp", "grpo"}
    if args.allow_invalid_eval_traces and is_training:
        parser.error("--allow-invalid-eval-traces cannot be used for training")
    if args.mode == "fixed":
        if args.fixed_tier is None:
            parser.error("fixed evaluation requires --fixed-tier")
        if args.gpu is not None or args.share_gpu or args.start_now:
            parser.error("fixed evaluation uses cloud APIs and does not require GPU options")
    elif args.fixed_tier is not None:
        parser.error("--fixed-tier requires --mode fixed")
    if args.mode == "local":
        if args.local_model is None or args.gpu is None or args.share_gpu or args.api_key_file:
            parser.error("local evaluation requires --local-model and --gpu, without --share-gpu or --api-key-file")
        args.local_model = args.local_model.resolve()
        validate_weights(args.local_model)
    elif args.local_model is not None:
        parser.error("--local-model requires --mode local")
    if args.mode == "evaluation":
        if args.eval_checkpoint is None or not args.policy_label or not args.policy_label.strip():
            parser.error("evaluation requires --eval-checkpoint and --policy-label")
        args.eval_checkpoint = args.eval_checkpoint.resolve()
        validate_weights(args.eval_checkpoint)
    elif args.eval_checkpoint is not None or args.policy_label is not None:
        parser.error("--eval-checkpoint and --policy-label require --mode evaluation")
    rollouts_per_task = 4 if args.mode == "grpo" else 1
    update_window = args.min_rounds if args.min_rounds is not None else (5 if args.mode == "grpo" else 10)
    if args.share_gpu and args.gpu is None:
        parser.error("--share-gpu requires an explicit --gpu")
    if args.concurrent_shared_training and not (is_training and args.share_gpu):
        parser.error("--concurrent-shared-training requires training mode and --share-gpu")
    if args.shared_training_slot != 1 and not args.concurrent_shared_training:
        parser.error("--shared-training-slot requires --concurrent-shared-training")
    if args.shared_eval_slot != 1 and (is_training or not args.share_gpu):
        parser.error("--shared-eval-slot requires a shared evaluation")
    dataset = args.dataset or ("train" if is_training else "test_normal")
    if is_training and dataset != "train":
        parser.error("training runs require --dataset train")
    expected_count = {"train": 90, "dev": 57, "test_normal": 168, "test_challenge": 417}[dataset]
    dataset_count = expected_count
    if args.train_task_limit is not None:
        if (not is_training or args.resume_run or args.continuation_plan
                or not 1 <= args.train_task_limit <= dataset_count):
            parser.error("--train-task-limit requires a fresh training run and a limit within the split")
        expected_count = args.train_task_limit
    if args.min_rounds is not None and (not is_training or not 1 <= update_window <= expected_count):
        parser.error("--min-rounds requires training mode and a positive count within the split size")
    if args.training_init_checkpoint is not None:
        if not is_training or args.resume_run or args.continuation_plan:
            parser.error("--training-init-checkpoint requires a fresh training run")
        args.training_init_checkpoint = args.training_init_checkpoint.resolve()
        validate_weights(args.training_init_checkpoint)
    if args.task_order_file is not None and not is_training:
        parser.error("--task-order-file requires training mode")
    if args.training_task_file is not None and (not is_training or args.task_order_file is not None):
        parser.error("--training-task-file requires training mode and replaces --task-order-file")
    offset = args.port_offset if args.port_offset is not None else (800 if args.mode == "fixed" else 700 if args.mode == "evaluation" else 600 if args.mode == "grpo" else 100 if is_training else 0)
    if offset < 0 or max(*PORTS, 37735) + offset > 65535:
        parser.error("port offset must keep every service port within 1..65535")
    if not math.isfinite(args.cost_ref) or args.cost_ref <= 0:
        parser.error("cost reference must be positive and finite")
    if not is_training and args.cost_ref != 0.20:
        parser.error("--cost-ref applies to training runs")
    if args.job_name and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.job_name):
        parser.error("job name must contain only letters, digits, hyphens, or underscores")
    ports_required = tuple(port + offset for port in PORTS)
    agent_ports = tuple(port + offset for port in (8790, 28092, 29000, 29001, 5181))
    if args.poll_seconds <= 0 or args.stable_seconds < 60:
        parser.error("poll interval must be positive and the stable window at least 60 seconds")
    if args.start_now:
        if args.gpu is None:
            parser.error("--start-now requires --gpu")
        args.stable_seconds = 0
    if args.resume_run and args.mode != "reinforce_pp":
        parser.error("--resume-run requires --mode reinforce_pp")
    if args.resume_baseline_run and args.mode not in {"baseline", "evaluation"}:
        parser.error("evaluation recovery requires --mode baseline or evaluation")
    if args.continuation_plan and (not (is_training or args.mode == "evaluation")
                                   or args.resume_run or args.resume_baseline_run):
        parser.error("--continuation-plan requires policy evaluation or training without other recovery options")
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    state_dir = REPO / ".e2e/aw-edgetrl"
    # Named jobs may run concurrently; GPU and port locks protect their services.
    job_name = args.job_name or ("local-evaluation-job" if args.mode == "local" else f"fixed-{args.fixed_tier.lower()}-job" if args.mode == "fixed" else "evaluation-job" if args.mode == "evaluation" else "grpo-job" if args.mode == "grpo" else "reinforce-pp-job" if is_training else "baseline-job")
    lock = (state_dir / f"{job_name}.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another queued/running {args.mode} owns {job_name}.lock")
    port_lock = (state_dir / f"ports-{offset}.lock").open("a+")
    try:
        fcntl.flock(port_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Port namespace {offset} is reserved; choose a different --port-offset")
    if (run / "status.json").exists():
        raise SystemExit("Run directory already has a status file; choose a fresh directory")
    state = {"phase": "queued", "pid": os.getpid(), "queued_at": utc_now(),
             "dataset": dataset, "training": is_training, "router_model": BASE_MODEL,
             "agent_profile": os.environ.get("AW_AGENT_PROFILE", "tina"),
             "max_completion_tokens": (int(os.environ.get("AW_MAX_COMPLETION_TOKENS", "10000"))
                                       if os.environ.get("AW_AGENT_PROFILE") == "appworld_native" else None),
             "run_dir": str(run), "job_name": job_name, "port_offset": offset, "gpu_requirement": {
                 "min_free_mib": 36 * 1024, "max_utilization": 10,
                 "compute_processes": 0, "stable_seconds": args.stable_seconds,
                 "gpu2_exception": {"used_mib_below": 2048, "allow_compute_processes": True,
                                    "ignore_utilization": True}}}
    state["allow_invalid_eval_traces"] = args.allow_invalid_eval_traces
    state["openrouter_ignored_providers"] = [
        slug.strip() for slug in os.environ.get("EDGETRL_OPENROUTER_IGNORED_PROVIDERS", "").split(",")
        if slug.strip()
    ]
    if is_training:
        state["training_settings"] = {"method": args.mode, "min_rounds_to_train": update_window,
                                      "rollouts_per_task": rollouts_per_task,
                                      "task_level_cost_weight": 0.5, "task_level_cost_ref": args.cost_ref,
                                      "expected_updates": expected_count // update_window}
        if args.training_init_checkpoint is not None:
            state["router_model"] = str(args.training_init_checkpoint)
            state["training_settings"]["initial_checkpoint"] = str(args.training_init_checkpoint)
    if args.mode == "evaluation":
        state.update(mode="evaluation", policy_label=args.policy_label,
                     router_model=str(args.eval_checkpoint))
    if args.api_key_file is not None:
        args.api_key_file = args.api_key_file.resolve()
        state["api_key_file"] = str(args.api_key_file)

    def publish(phase, **updates):
        state.update(phase=phase, updated_at=utc_now(), **updates)
        write_json(run / "status.json", state)

    def interrupted(signum, frame):
        # Do not use OSError/InterruptedError: the monitor retries OSError.
        raise RuntimeError(f"baseline watcher received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    env = os.environ.copy()
    if prompt_file := env.get("AW_APPWORLD_PROMPT_ADDENDUM_FILE"):
        if env.get("AW_AGENT_PROFILE") != "appworld_native":
            raise ValueError("AppWorld prompt addendum requires the appworld_native profile")
        prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError("AppWorld prompt addendum is empty")
        snapshot = run / "agent_prompt_addendum.txt"
        snapshot.write_text(prompt + "\n", encoding="utf-8")
        env["AW_APPWORLD_PROMPT_ADDENDUM_FILE"] = str(snapshot)
        state["agent_prompt_addendum_file"] = str(snapshot)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("EDGETRL_SERVICE_STARTUP_ATTEMPTS", "120")
    yaml = YAML()
    recovery = recovery_plan(args.resume_run) if args.resume_run else None
    baseline_recovery = baseline_recovery_plan(args.resume_baseline_run) if args.resume_baseline_run else None
    continuation = json.loads(args.continuation_plan.read_text()) if args.continuation_plan else None
    if continuation and is_training:
        checkpoint = Path(continuation["checkpoint"]).resolve()
        validate_weights(checkpoint)
        version = continuation["policy_version"]
        if type(version) is not int or version < 0:
            raise ValueError("continuation needs a nonnegative policy version")
        recovery = dict(continuation, checkpoint=str(checkpoint))
    old_instance = (Path(recovery["previous_run"]) / "backend" if recovery and not continuation
                    else Path(baseline_recovery["previous_run"]) / "backend" if baseline_recovery
                    else Path(env["EDGETRL_INSTANCE"]))
    source_file = f"config.{args.mode}.yaml" if is_training and (not recovery or continuation) else "config.yaml"
    source = yaml.load((old_instance / "conf" / source_file).read_text())
    if is_training:
        judge_settings = source["router"]["training"].get("hindsight_judge", {})
        if prompt_file := judge_settings.get("system_prompt_file"):
            prompt = Path(prompt_file).read_text(encoding="utf-8").strip()
            if not prompt:
                raise ValueError("Hindsight judge system prompt file is empty")
            snapshot = run / "hindsight_judge_prompt.txt"
            snapshot.write_text(prompt + "\n", encoding="utf-8")
            judge_settings["system_prompt_file"] = str(snapshot)
            state["hindsight_judge_prompt_file"] = str(snapshot)
    shared_fraction = float(source["router"]["gpu_memory_utilization"]) if args.share_gpu else None
    shared_headroom_mib = 8192 if is_training else 2048
    if args.concurrent_shared_training:
        shared_headroom_mib = 2 * 8192
    if shared_fraction is not None and not 0 < shared_fraction < 1:
        raise ValueError("shared job requires a router memory fraction between zero and one")
    gpu_eligible = partial(eligible, shared_memory_fraction=shared_fraction,
                           shared_headroom_mib=shared_headroom_mib)
    if args.share_gpu:
        state["gpu_requirement"] = {"shared_gpu": True, "router_memory_fraction": shared_fraction,
                                    "headroom_mib": shared_headroom_mib, "stable_seconds": args.stable_seconds}
        if args.concurrent_shared_training:
            state["gpu_requirement"]["concurrent_shared_training"] = True
            state["gpu_requirement"]["shared_training_slot"] = args.shared_training_slot
        if args.shared_eval_slot != 1:
            state["gpu_requirement"]["shared_eval_slot"] = args.shared_eval_slot
    if is_training:
        state["training_settings"].update(
            task_level_reward_mode=source["router"]["training"]["task_level_reward_mode"],
            gamma=source["router"]["training"].get("reinforce_pp", {}).get("gamma"),
            exploration_epsilon=float(source["router"].get("training_exploration_epsilon", 0.05)),
        )
    if source["router"].get("inference_backend") == "vllm":
        # The driver issues one router request at a time. Avoid compiling and
        # warming an 8K-token, many-sequence graph on shared GPUs at startup
        # and after every training publication.
        source["router"].setdefault("vllm", {}).update(
            enforce_eager=True, max_num_seqs=1, max_num_batched_tokens=2048,
        )
    shift_ports(source, offset)
    make_config = (partial(training_config, expected_model_path=(
        recovery.get("source_checkpoint", BASE_MODEL) if recovery else BASE_MODEL), cost_ref=args.cost_ref,
        method=args.mode, min_rounds=update_window, init_checkpoint=args.training_init_checkpoint)
        if is_training else baseline_config)
    if args.mode == "evaluation":
        make_config = partial(evaluation_config, checkpoint=args.eval_checkpoint)
    if args.mode == "fixed":
        make_config = partial(fixed_model_config, tier=args.fixed_tier)
        state.update(mode="fixed", fixed_tier=args.fixed_tier,
                     fixed_model=source["router"]["cloud_models"][args.fixed_tier], router_model=None,
                     policy_label=f"Fixed {args.fixed_tier} | {source['router']['cloud_models'][args.fixed_tier]}",
                     gpu_requirement={"required": False})
    if args.mode == "local":
        make_config = partial(local_model_config, model=args.local_model)
        state.update(mode="local", fixed_model=str(args.local_model), router_model=None,
                     policy_label=f"ALL-LOCAL {args.local_model.name}")
    # Validate now, then freeze the full baseline settings while queued.
    make_config(source, old_instance, run / "backend", 0)
    with (run / "source-config.yaml").open("w") as handle:
        yaml.dump(source, handle)
    expected_ids = load_dataset_ids(env, dataset)
    if len(expected_ids) != dataset_count or len(set(expected_ids)) != dataset_count:
        raise ValueError(f"expected {dataset_count} unique tasks in {dataset}")
    if args.training_task_file is not None:
        task_file = args.training_task_file.resolve()
        expected_ids = training_task_ids(task_file, expected_ids, load_dataset_ids(env, "test_challenge"))
        state["training_task_file"] = str(task_file)
    if args.task_order_file is not None:
        ordered = json.loads(args.task_order_file.read_text())
        if (not isinstance(ordered, list) or not all(isinstance(task_id, str) for task_id in ordered)
                or len(ordered) != len(expected_ids) or set(ordered) != set(expected_ids)):
            raise ValueError(f"task order must list every {dataset} task exactly once")
        expected_ids = ordered
    if args.train_task_limit is not None:
        expected_ids = expected_ids[:expected_count]
    if continuation:
        original_ids = continuation["original_task_ids"]
        completed_ids = continuation["completed_task_ids"]
        completed_set = set(completed_ids)
        remaining = [task_id for task_id in expected_ids if task_id not in completed_set]
        if (expected_ids != original_ids or len(completed_set) != len(completed_ids)
                or not completed_set <= set(expected_ids) or not remaining
                or remaining != continuation["remaining_task_ids"]):
            raise ValueError("continuation tasks must partition the frozen dataset in order")
        write_json(run / "continuation.json", continuation)
        if not is_training:
            expected_ids = remaining
            expected_count = len(remaining)
    if baseline_recovery:
        if expected_ids != baseline_recovery["original_task_ids"]:
            raise ValueError("AppWorld task list changed since the original baseline")
        expected_ids = baseline_recovery["remaining_task_ids"]
        expected_count = len(expected_ids)
        state["baseline_recovery"] = baseline_recovery
        write_json(run / "baseline_recovery.json", baseline_recovery)
    if recovery:
        original_ids = recovery["original_task_ids"]
        if expected_ids != original_ids:
            raise ValueError("AppWorld task list changed since the original training run")
        expected_ids = recovery["remaining_task_ids"]
        expected_count = len(expected_ids)
        state["recovery"] = recovery
        state["router_model"] = recovery["checkpoint"]
        state["training_settings"]["expected_updates"] = expected_count // update_window
        write_json(run / "recovery.json", recovery)
    write_json(run / "task_ids.json", expected_ids)
    state["expected_tasks"] = len(expected_ids)
    state["expected_episodes"] = len(expected_ids) * rollouts_per_task
    if args.prepare_only:
        instance = run / "backend"
        config_file = instance / "conf/config.yaml"
        config_file.parent.mkdir(parents=True, exist_ok=True)
        with config_file.open("w") as handle:
            yaml.dump(make_config(source, old_instance, instance, ""), handle)
        isolated_environment(env, run, instance, offset)
        publish("prepared")
        print(f"Prepared {expected_count} {dataset} tasks: {run}", flush=True)
        return
    summarize = partial(results_summary, expected_ids=expected_ids, rollouts_per_task=rollouts_per_task)
    (run / "watcher.pid").write_text(str(os.getpid()) + "\n")
    publish("waiting_for_gpu")
    write_json(state_dir / f"{job_name}.json", {
        "pid": os.getpid(), "run_dir": str(run), "status_file": str(run / "status.json"),
    })
    print(f"Queued {args.mode}: {expected_count} {dataset} tasks: {run}", flush=True)
    first_seen = {}
    driver = None
    agent_attempted = backend_attempted = False
    backend_cmd = ["bash", str(Path(env["EDGETRL_REPO"]) / "scripts/edgetrl_cli.sh")]
    succeeded = False
    gpu_lock = None
    try:
        while True:
            try:
                if args.mode == "fixed":
                    ports = occupied_ports(ports_required)
                    publish("waiting_for_ports", occupied_ports=ports)
                    if not ports:
                        selected = {"index": None, "required": False}
                        break
                    time.sleep(args.poll_seconds)
                    continue
                snapshot = gpu_snapshot()
                if args.gpu is not None:
                    snapshot = [gpu for gpu in snapshot if gpu["index"] == args.gpu]
                now = time.monotonic()
                stable_candidate(snapshot, first_seen, now, args.stable_seconds, eligibility=gpu_eligible)
                ready = sorted((gpu for gpu in snapshot if gpu_eligible(gpu)
                                and now - first_seen.get(gpu["uuid"], now) >= args.stable_seconds),
                               key=lambda gpu: (-gpu["free_mib"], gpu["index"]))
                ports = occupied_ports(ports_required)
                publish("waiting_for_ports" if ports else "waiting_for_gpu",
                        gpu_snapshot=snapshot, occupied_ports=ports, last_monitor_error=None,
                        poll_count=state.get("poll_count", 0) + 1,
                        eligible_gpus=[gpu["index"] for gpu in snapshot if gpu_eligible(gpu)])
                if state["poll_count"] == 1 or state["poll_count"] % 2 == 0:
                    gpu2 = next((gpu for gpu in snapshot if gpu["index"] == 2), None)
                    print(f"Poll {state['poll_count']}: eligible GPUs={state['eligible_gpus']}; "
                          f"GPU 2 used={gpu2['used_mib'] if gpu2 else 'unavailable'} MiB "
                          f"(shared baseline={args.share_gpu}); occupied ports={ports}", flush=True)
                selected = None
                for candidate in ready if not ports else []:
                    reserved = reserve_gpu(state_dir, candidate, shared_memory_fraction=shared_fraction,
                                           shared_headroom_mib=shared_headroom_mib,
                                           concurrent_shared_training=args.concurrent_shared_training,
                                           shared_eval_slot=args.shared_eval_slot,
                                           shared_training_slot=args.shared_training_slot)
                    if reserved is not None:
                        gpu_lock, selected = reserved
                        break
                if selected is not None:
                    break
            except (subprocess.SubprocessError, OSError, ValueError, StopIteration) as exc:
                first_seen.clear()
                publish("waiting_for_gpu", last_monitor_error=f"{type(exc).__name__}: {exc}")
            time.sleep(args.poll_seconds)

        if args.mode == "local":
            env.pop("CLOUD_API_KEY", None)
        else:
            preferred = env.get("AW_OPENROUTER_PRIMARY_KEY_FILE")
            key_file = args.api_key_file or Path(preferred or Path.home() / ".openrouter_key")
            if args.api_key_file is not None or preferred or not env.get("CLOUD_API_KEY"):
                env["CLOUD_API_KEY"] = key_file.read_text().strip()
                state["api_key_file"] = str(key_file)
            fallback = env.get("AW_OPENROUTER_FALLBACK_KEY_FILE")
            if preferred and fallback and key_file.resolve() == Path(preferred).resolve():
                env["EDGETRL_OPENROUTER_FALLBACK_KEY_FILE"] = fallback
                state["openrouter_fallback_key_file"] = fallback
            if not env["CLOUD_API_KEY"]:
                raise RuntimeError("OpenRouter key is empty")
        instance = run / "backend"
        for folder in ("conf", "runtime", "logs", "rubrics", "skills", "venvs"):
            (instance / folder).mkdir(parents=True, exist_ok=True)
        if (instance / "conf/dynamic_config.json").exists():
            raise RuntimeError("fresh baseline instance unexpectedly has a dynamic checkpoint override")
        config = make_config(source, old_instance, instance, selected["index"])
        if recovery:
            # Keep the source artifact intact. The versioned link restores the
            # native trainer's policy version without replaying optimized batches.
            recovered = run / "recovered" / f"merged-v{recovery['policy_version']}"
            recovered.parent.mkdir(parents=True, exist_ok=True)
            recovered.symlink_to(recovery["checkpoint"], target_is_directory=True)
            config["router"]["model_path"] = str(recovered)
            config["router"]["training"]["policy_model_path"] = str(recovered)
        with (instance / "conf/config.yaml").open("w") as handle:
            yaml.dump(config, handle)
        env = isolated_environment(env, run, instance, offset)
        publish("starting_backend", selected_gpu=selected, started_at=utc_now())
        print((f"Cloud-only {args.fixed_tier} evaluation; no GPU server" if args.mode == "fixed"
               else f"GPU {selected['index']} meets admission requirements; starting {args.mode}"), flush=True)
        with (run / "prepare.log").open("w") as handle:
            subprocess.run(["bash", str(WRAPPER), "prepare"], env=env, stdout=handle,
                           stderr=subprocess.STDOUT, check=True, timeout=120)
        if args.mode == "local":
            # The local proxy consumes max_tokens; cloud evaluations consume
            # max_completion_tokens. Keep their actual output ceilings equal.
            agent_config = run / "jw-home/.jiuwenswarm/config/config.yaml"
            settings = yaml.load(agent_config.read_text())
            for model in settings["models"]["defaults"]:
                model.setdefault("model_config_obj", {}).update(
                    max_tokens=int(env.get("AW_MAX_COMPLETION_TOKENS", "10000")), temperature=0.6)
            with agent_config.open("w") as handle:
                yaml.dump(settings, handle)
        if occupied_ports(ports_required):
            raise RuntimeError("dedicated ports were claimed before backend launch; no existing service stopped")
        backend_attempted = True
        with (run / "backend-launch.log").open("w") as handle:
            subprocess.run(backend_cmd + ["start"], env=env, stdout=handle,
                           stderr=subprocess.STDOUT, check=True, timeout=900)
        status_url = f"http://127.0.0.1:{37711 + offset}/status"
        with urlopen(status_url, timeout=15) as response:
            status = json.load(response)
        if bool(status["router_training"]["enabled"]) != is_training:
            raise RuntimeError("backend router training flag differs from requested mode")
        write_json(run / "initial_backend_status.json", status)
        if status.get("tina_bandit") is not None:
            if status["tina_bandit"]["memory"]["closed"] != 0:
                raise RuntimeError("Tina bandit must start with empty memory")
            checks = []
            for index in range(10):
                request = Request(
                    f"http://127.0.0.1:{37713 + offset}/route",
                    data=json.dumps({"text": f"Classify this service validation request {index}.",
                                     "temperature": 0.8, "epsilon": 0.05}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urlopen(request, timeout=60) as response:
                    check = json.load(response)
                validate_serving_response(check)
                checks.append(check)
            write_json(run / "router_preflight.json", checks)
        if recovery:
            request = Request(
                f"http://127.0.0.1:{37713 + offset}/route",
                data=json.dumps({"text": "Route this service validation request.",
                                 "temperature": 0.8, "epsilon": 0.0}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(request, timeout=60) as response:
                validation = json.load(response)
            validate_serving_response(validation)
            write_json(run / "recovery_publication.json", {
                "published_at": utc_now(), "policy_version": recovery["policy_version"],
                "checkpoint": recovery["checkpoint"], "serving_validation": validation})
            publish("recovered_checkpoint_published", published_policy_version=recovery["policy_version"])
        if occupied_ports(agent_ports):
            raise RuntimeError("agent/MCP ports claimed by another service; existing agent left untouched")
        for name, repo in (("driver", REPO), ("edgetrl", Path(env["EDGETRL_REPO"]))):
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            state[f"{name}_commit"] = head
            patch = subprocess.check_output(["git", "diff", "--binary"], cwd=repo)
            (run / f"{name}-working-tree.patch").write_bytes(patch)

        command = ["bash", str(WRAPPER), "run", "--dataset", dataset,
                   "--task-ids", ",".join(expected_ids), "--run-dir", str(run / "episode"),
                   "--run-label", run.name, "--edgetrl", "--rollouts-per-task", str(rollouts_per_task),
                   "--edgetrl-url", f"http://127.0.0.1:{37711 + offset}"]
        if is_training:
            command.append("--edgetrl-report")
        if args.allow_invalid_eval_traces:
            command.append("--allow-invalid-eval-traces")
        else:
            command.extend(["--recover-task-errors", "--resume-results"])
        # GRPO group IDs must survive CPU driver restarts; saved rollout pairs
        # prevent a failed rollout from being attempted again under this nonce.
        env.setdefault("JW_RUN_NONCE", f"{time.time_ns():x}")
        write_json(run / "driver-command.json", command)
        with (run / "driver.log").open("w") as handle:
            while True:
                driver = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                          start_new_session=True)
                deadline = time.monotonic() + 30
                while not occupied_ports((8790 + offset,)):
                    if driver.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("driver failed to start its MCP bridge")
                    time.sleep(.2)
                agent_attempted = True
                subprocess.run(["bash", str(WRAPPER), "start-agent"], env=env, stdout=handle,
                               stderr=subprocess.STDOUT, check=True, timeout=240)
                publish("running", agent_started_at=utc_now())
                while driver.poll() is None:
                    publish("running", progress=summarize(run / "episode/results.jsonl"))
                    time.sleep(15)
                driver_exit = driver.returncode
                if driver_exit != TASK_RECOVERY_EXIT:
                    break
                results = run / "episode/results.jsonl"
                rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
                failed = rows[-1]
                if (not failed.get("recovery_required")
                        or failed.get("recovery_completed")):
                    raise RuntimeError("driver recovery exit has no new recovery record")
                publish("recovering_task", failed_task=failed["task_id"], failure_reason=failed["failure_reason"])
                recover_task_failure(failed, env, driver.pid, agent_ports,
                    backend_url=f"http://127.0.0.1:{37711 + offset}", training=is_training)
                agent_attempted = False
                temporary = results.with_suffix(".jsonl.tmp")
                temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
                temporary.replace(results)
                with (run / "task_recovery.jsonl").open("a") as audit:
                    audit.write(json.dumps({"at": utc_now(), "task_id": failed["task_id"],
                        "rollout_index": failed.get("rollout_index", 0), "reason": failed["failure_reason"],
                        "processes_stopped": True, "proxy_drained": True}) + "\n")
                if summarize(results)["complete"]:
                    driver_exit = 0
                    break
        summary = summarize(run / "episode/results.jsonl")
        write_json(run / "summary.json", summary)
        if (driver_exit != 0 or not summary["complete"]
                or (summary["unhandled_invalid_traces"] and not args.allow_invalid_eval_traces)):
            raise RuntimeError(f"{args.mode} incomplete/invalid: driver exit {driver_exit}; {summary}")
        if is_training:
            # A judge-exhausted episode settles as discarded and never enters
            # the optimizer. Do not wait for an update that cannot be formed.
            rows = [json.loads(line) for line in (run / "episode/results.jsonl").read_text().splitlines()
                    if line.strip()]
            discarded = sum(bool(row.get("edgetrl", {}).get("discarded")) for row in rows)
            discarded_units = (len({row["task_id"] for row in rows if row.get("edgetrl", {}).get("discarded")})
                               if args.mode == "grpo" else discarded)
            window = config["router"]["training"]["min_rounds_to_train"]
            expected_updates = (expected_count - discarded_units) // window
            summary.update(discarded_episodes=discarded,
                           discarded_groups=discarded_units if args.mode == "grpo" else 0,
                           unoptimized_valid_tail=((expected_count - discarded_units) % window) * rollouts_per_task)
            state["training_settings"].update(expected_updates=expected_updates,
                discarded_episodes=discarded, unoptimized_valid_tail=summary["unoptimized_valid_tail"])
            write_json(run / "summary.json", summary)
            deadline = time.monotonic() + 3600
            while True:
                with urlopen(status_url, timeout=15) as response:
                    final_status = json.load(response)
                write_json(run / "latest_backend_status.json", final_status)
                training = final_status["router_training"]
                publish("finishing_training", progress=summary, router_training=training)
                if (training["iterations_completed"] >= expected_updates
                        and not training["training_active"]):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("timed out waiting for final router update publication")
                time.sleep(15)
            if summary["unoptimized_valid_tail"]:
                request = Request(status_url.replace("/status", "/admin/dump_router_batch"),
                                  data=b"{}", headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=30) as response:
                    tail = json.load(response)
                if tail["episodes"] != summary["unoptimized_valid_tail"]:
                    raise RuntimeError("saved router tail differs from admitted episode count")
                write_json(run / "unoptimized-tail.json", tail)
        if status.get("tina_bandit") is not None:
            deadline = time.monotonic() + 300
            while True:
                with urlopen(status_url, timeout=15) as response:
                    final_status = json.load(response)
                write_json(run / "latest_backend_status.json", final_status)
                if final_status["tina_bandit"]["inflight"] == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("Tina bandit feedback did not drain within 300 seconds")
                time.sleep(5)
        succeeded = True
        publish("finishing", progress=summary)
        print(f"{args.mode} finished: {summary['passed']}/{summary['graded']} passed", flush=True)
    except Exception as exc:
        publish("failed", error=f"{type(exc).__name__}: {exc}")
        print(f"{args.mode} failed: {state['error']}", flush=True)
    finally:
        if driver is not None and driver.poll() is None:
            driver.terminate()
            try:
                driver.wait(timeout=15)
            except subprocess.TimeoutExpired:
                driver.kill()
                driver.wait()
        cleanup_errors = []
        with (run / "cleanup.log").open("w") as handle:
            actions = []
            if agent_attempted:
                actions.append(["bash", str(WRAPPER), "stop-agent"])
            if backend_attempted:
                actions.append(backend_cmd + ["stop"])
            for command in actions:
                try:
                    result = subprocess.run(command, env=env, stdout=handle,
                                            stderr=subprocess.STDOUT, timeout=180)
                    if result.returncode:
                        cleanup_errors.append(f"cleanup command exited {result.returncode}")
                except Exception as exc:
                    cleanup_errors.append(str(exc))
        # Keep a final partial summary available even when the driver failed.
        saved_summary = run / "summary.json"
        summary = json.loads(saved_summary.read_text()) if saved_summary.exists() else {}
        summary.update(summarize(run / "episode/results.jsonl"))
        write_json(run / "summary.json", summary)
        if baseline_recovery:
            combined = {
                "graded": len(baseline_recovery["completed_task_ids"]) + summary["graded"],
                "passed": baseline_recovery["previous_passed"] + summary["passed"],
                "expected": len(baseline_recovery["original_task_ids"]),
                "complete": summary["complete"],
                "invalid_traces": baseline_recovery["previous_invalid_traces"] + summary["invalid_traces"],
                "source_runs": [baseline_recovery["previous_run"], str(run)],
                "note": "AppWorld grades retained; observer validity reported separately.",
            }
            write_json(run / "combined-summary.json", combined)
        publish("completed" if succeeded else "failed", finished_at=utc_now(),
                progress=summary, cleanup_errors=cleanup_errors)
        if gpu_lock is not None:
            gpu_lock.close()
        port_lock.close()
        lock.close()
    return 0 if succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
