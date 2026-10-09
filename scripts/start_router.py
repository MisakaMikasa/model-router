#!/usr/bin/env python3
"""Start the model router gateway (and, by default, the mock backend).

    python scripts/start_router.py            # background; logs in .e2e/logs/
    python scripts/start_router.py --status
    python scripts/start_router.py --stop
    python scripts/start_router.py --foreground   # gateway in this terminal (Ctrl+C stops it)

Reads configs/e2e.env: ROUTER_PROFILE, ROUTER_HOST, ROUTER_PORT,
ROUTER_DECISION_LOG, START_MOCK_BACKEND, MOCK_BACKEND_*, ROUTER_VENV. Any of
them can be overridden from the environment. The gateway process itself is
examples/jiuwenswarm/router_gateway.py, running in the router venv.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _e2e_common as c  # noqa: E402

GATEWAY = c.REPO / "examples" / "jiuwenswarm" / "router_gateway.py"
MOCK = c.REPO / "examples" / "jiuwenswarm" / "mock_backend.py"


def router_url(config: c.Config) -> str:
    host = config.get("ROUTER_HOST", "127.0.0.1") or "127.0.0.1"
    client_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return "http://{0}:{1}".format(client_host, config.get_int("ROUTER_PORT", 8765))


def service_env(config: c.Config) -> Dict[str, str]:
    """The environment the gateway sees: e2e.env values plus resolved paths."""
    env = dict(os.environ)
    for key, value in config.exported().items():
        env.setdefault(key, value)
    env["ROUTER_DECISION_LOG"] = str(config.path_of("ROUTER_DECISION_LOG", ".e2e/router_decisions.jsonl"))
    env["ROUTER_HOST"] = config.get("ROUTER_HOST", "127.0.0.1") or "127.0.0.1"
    env["ROUTER_PORT"] = str(config.get_int("ROUTER_PORT", 8765))
    env["PYTHONUNBUFFERED"] = "1"
    return env


def router_python(config: c.Config) -> Path:
    venv = config.path_of("ROUTER_VENV", ".venv")
    python = c.venv_python(venv)
    if not python.exists():
        raise c.E2EError("router venv not found at {0}; run `python scripts/setup.py` first".format(venv))
    return python


def start_mock(config: c.Config, python: Path, env: Dict[str, str]) -> None:
    host = config.get("MOCK_BACKEND_HOST", "127.0.0.1") or "127.0.0.1"
    port = config.get_int("MOCK_BACKEND_PORT", 8766)
    url = "http://{0}:{1}".format("127.0.0.1" if host == "0.0.0.0" else host, port)
    record = c.read_pid(config, "mock_backend")
    if record and c.pid_alive(int(record["pid"])):
        if record.get("url") != url:
            raise c.E2EError("a mock backend is already managed at {0} (pid {1}); stop it first (python scripts/start_router.py --stop)".format(record.get("url"), record["pid"]))
        c.info("mock backend already running (pid {0}) at {1}".format(record["pid"], url))
        return
    if not c.port_free(host, port):
        try:
            health = c.http_json(url + "/health", timeout=3).json
        except c.E2EError:
            health = None
        if isinstance(health, dict) and health.get("name"):
            c.info("something already answers on {0} as mock backend '{1}'; reusing it".format(url, health["name"]))
            return
        raise c.E2EError("port {0} is in use by another process; change MOCK_BACKEND_PORT (and MOCK_BACKEND_URL) in configs/e2e.env".format(port))
    log_file = c.logs_dir(config) / "mock_backend.log"
    proc = c.spawn_detached([str(python), str(MOCK), "--host", host, "--port", str(port)], log_file, cwd=c.REPO, env=env)
    c.write_pid(config, "mock_backend", proc.pid, {"url": url, "log": str(log_file)})
    c.wait_for_health(url + "/health", timeout=30, proc=proc, log_file=log_file)
    c.info("mock backend ready at {0}/v1 (pid {1})".format(url, proc.pid))


def start_gateway(config: c.Config, python: Path, env: Dict[str, str], foreground: bool) -> None:
    profile = config.path_of("ROUTER_PROFILE", "configs/e2e_mock.toml")
    if not profile.is_file():
        raise c.E2EError("ROUTER_PROFILE {0} does not exist".format(profile))
    host = env["ROUTER_HOST"]
    port = int(env["ROUTER_PORT"])
    url = router_url(config)
    record = c.read_pid(config, "router_gateway")
    if record and c.pid_alive(int(record["pid"])):
        if record.get("url") != url or record.get("profile") != str(profile):
            raise c.E2EError("a router gateway is already managed at {0} with profile {1} (pid {2}); "
                             "stop it first (python scripts/start_router.py --stop) before changing ROUTER_PORT/ROUTER_PROFILE".format(
                                 record.get("url"), record.get("profile"), record["pid"]))
        c.info("router gateway already running (pid {0}) at {1}".format(record["pid"], url))
        return
    if not c.port_free(host, port):
        raise c.E2EError("port {0} is in use; stop the other process or change ROUTER_PORT in configs/e2e.env".format(port))

    cmd = [str(python), str(GATEWAY), "--profile", str(profile), "--host", host, "--port", str(port)]
    if foreground:
        c.info("$ " + " ".join(cmd))
        try:
            sys.exit(subprocess.call(cmd, cwd=str(c.REPO), env=env))
        except KeyboardInterrupt:
            sys.exit(130)
    log_file = c.logs_dir(config) / "router_gateway.log"
    proc = c.spawn_detached(cmd, log_file, cwd=c.REPO, env=env)
    c.write_pid(config, "router_gateway", proc.pid, {"url": url, "log": str(log_file), "profile": str(profile)})
    health = c.wait_for_health(url + "/health", timeout=120, proc=proc, log_file=log_file)
    c.info("router gateway ready at {0}/v1 (pid {1}) algorithm={2} targets={3}".format(
        url, proc.pid, health.get("algorithm"), ",".join(health.get("targets", []))))
    missing = [name for name, b in (health.get("backends") or {}).items() if b.get("api_key_env") and not b.get("api_key_present")]
    if missing:
        c.warn("backends with an api_key_env that is not set: {0}".format(", ".join(missing)))


def status(config: c.Config) -> int:
    url = router_url(config)
    code = 0
    for name in ("mock_backend", "router_gateway"):
        record = c.read_pid(config, name)
        if record and c.pid_alive(int(record["pid"])):
            c.info("{0}: running (pid {1}) {2}".format(name, record["pid"], record.get("url", "")))
        else:
            c.info("{0}: not running".format(name))
    try:
        health = c.http_json(url + "/health", timeout=3).json
        c.ok("router gateway healthy at {0}: algorithm={1} requests={2}".format(url, health.get("algorithm"), health.get("requests")))
    except c.E2EError as exc:
        c.fail(str(exc))
        code = 1
    return code


def stop(config: c.Config) -> int:
    for name in ("router_gateway", "mock_backend"):
        if not c.stop_service(config, name):
            c.info("{0}: not running".format(name))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stop", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--foreground", action="store_true", help="run the gateway in this terminal")
    parser.add_argument("--no-mock", action="store_true", help="do not start the mock backend even if START_MOCK_BACKEND=1")
    args = parser.parse_args(argv)

    config = c.Config()
    try:
        if args.status:
            return status(config)
        if args.stop:
            return stop(config)
        python = router_python(config)
        env = service_env(config)
        c.step("Router services")
        if config.get_bool("START_MOCK_BACKEND", True) and not args.no_mock:
            start_mock(config, python, env)
        start_gateway(config, python, env, args.foreground)
        c.ok("router is up: {0}/v1  (decision log: {1})".format(router_url(config), env["ROUTER_DECISION_LOG"]))
        return 0
    except c.E2EError as exc:
        c.die(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
