#!/usr/bin/env python3
"""One real AppWorld episode and one GPU router update, then stop services.

Run through appworld_edgetrl.sh so the dedicated agent environment is loaded.
Uses terminal-score rewards to avoid a separate hindsight-model request.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import urlopen

from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/appworld_edgetrl.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--task-id", default="287e338_1")
    args = parser.parse_args()
    for port in (37710, 37711, 37713, 8790, 28092, 29001):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Dedicated port {port} is occupied; existing service left untouched")
    env = os.environ.copy()
    # Avoid large OpenMP pools on this shared host and allow cold kernel setup.
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("EDGETRL_SERVICE_STARTUP_ATTEMPTS", "120")
    if not env.get("CLOUD_API_KEY"):
        key_file = Path.home() / ".openrouter_key"
        if not key_file.is_file() or not key_file.read_text().strip():
            raise SystemExit("Set CLOUD_API_KEY or supply the existing ~/.openrouter_key file")
        env["CLOUD_API_KEY"] = key_file.read_text().strip()

    stamp = time.strftime("%Y%m%d-%H%M%S")
    run = REPO / ".e2e/aw-edgetrl" / f"gpu-smoke-{stamp}"
    run.mkdir(parents=True)
    instance = run / "backend"
    for folder in ("conf", "runtime", "logs", "rubrics", "skills", "venvs"):
        (instance / folder).mkdir(parents=True)
    old_instance = Path(env["EDGETRL_INSTANCE"])
    yaml = YAML()
    config = yaml.load((old_instance / "conf/config.reinforce_pp.yaml").read_text())

    def relocate(value):
        if isinstance(value, str):
            return value.replace(str(old_instance), str(instance))
        if isinstance(value, dict):
            for key in value:
                value[key] = relocate(value[key])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = relocate(item)
        return value

    relocate(config)
    for name in ("inference", "judge", "router", "training"):
        config["runtime"][f"cuda_visible_devices_{name}"] = args.gpu
    # Every agent tier remains on its original cloud model. This local server
    # is an unused lifecycle placeholder; the coordinator still stops/reloads
    # it normally. A small checkpoint makes the GPU smoke cheaper to start.
    config["inference"]["model_path"] = config["router"]["model_path"]
    config["inference"]["model_name"] = "appworld-smoke-placeholder"
    config["inference"]["max_model_len"] = 4096
    config["inference"]["gpu_memory_utilization"] = 0.15
    training = config["router"]["training"]
    training["policy_id"] = "appworld-jiuwenswarm-gpu-smoke"
    training["task_level_reward_mode"] = "terminal"
    training["min_rounds_to_train"] = 1
    training["reinforce_pp"]["num_epochs"] = 1
    training["reinforce_pp"]["forward_microbatch_size"] = 2
    with (instance / "conf/config.yaml").open("w") as handle:
        yaml.dump(config, handle)
    env["EDGETRL_INSTANCE"] = str(instance)
    backend = Path(env["EDGETRL_REPO"])
    backend_cmd = ["bash", str(backend / "scripts/edgetrl_cli.sh")]
    driver = None
    report = {"run_dir": str(run), "gpu": args.gpu, "task_id": args.task_id,
              "method": "reinforce_pp", "reward": "terminal", "epochs": 1,
              "success": False}
    print("GPU smoke artifacts:", run, flush=True)
    try:
        with (run / "backend-launch.log").open("w") as handle:
            subprocess.run(backend_cmd + ["start"], env=env, stdout=handle,
                           stderr=subprocess.STDOUT, check=True, timeout=480)
        print("GPU backend ready; starting one real AppWorld task", flush=True)
        with (run / "driver.log").open("w") as handle:
            driver = subprocess.Popen([
                "bash", str(WRAPPER), "run", "--task-ids", args.task_id,
                "--run-dir", str(run / "episode"), "--run-label", run.name,
                "--edgetrl", "--edgetrl-report",
                "--rollouts-per-task", "1", "--max-steps", "12",
                "--task-timeout-s", "240", "--max-continuations", "1",
                "--edgetrl-settlement-timeout-s", "120",
            ], env=env, stdout=handle, stderr=subprocess.STDOUT)
            for _ in range(100):
                with socket.socket() as sock:
                    if sock.connect_ex(("127.0.0.1", 8790)) == 0:
                        break
                time.sleep(.2)
            subprocess.run(["bash", str(WRAPPER), "start-agent"], env=env,
                           stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=120)
            code = driver.wait(timeout=420)
            if code:
                raise RuntimeError(f"AppWorld driver returned {code}; see driver.log")
        result_path = run / "episode/results.jsonl"
        report["episode"] = json.loads(result_path.read_text().splitlines()[-1])
        if report["episode"]["stop_reason"] != "completed":
            raise RuntimeError("Episode did not finish; refusing to call this a successful training smoke")
        print("Episode graded and reported; waiting for checkpoint publication", flush=True)
        deadline = time.monotonic() + 360
        while time.monotonic() < deadline:
            with urlopen("http://127.0.0.1:37711/status", timeout=10) as response:
                status = json.load(response)
            report["status"] = status
            (run / "status.json").write_text(json.dumps(status, indent=2))
            if status["router_training"]["iterations_completed"] >= 1:
                report["success"] = True
                break
            # A failed worker must end the smoke rather than retry indefinitely.
            log_path = instance / "logs/proxy_server.log"
            if log_path.exists() and "update failed; batch returned to memory" in log_path.read_text(errors="replace"):
                raise RuntimeError("GPU update failed; see backend/logs/proxy_server.log")
            time.sleep(2)
        if not report["success"]:
            raise RuntimeError("Timed out waiting for the single GPU update")
        print("PASS: one GPU update published and reloaded", flush=True)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(report["error"], flush=True)
    finally:
        if driver is not None and driver.poll() is None:
            driver.terminate()
            driver.wait(timeout=15)
        with (run / "cleanup.log").open("w") as handle:
            subprocess.run(["bash", str(WRAPPER), "stop-agent"], env=env,
                           stdout=handle, stderr=subprocess.STDOUT, timeout=60)
            subprocess.run(backend_cmd + ["stop"], env=env,
                           stdout=handle, stderr=subprocess.STDOUT, timeout=120)
        (run / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
