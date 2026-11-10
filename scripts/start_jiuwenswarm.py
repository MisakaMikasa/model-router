#!/usr/bin/env python3
"""Start JiuwenSwarm pointed at the router gateway.

    python scripts/start_jiuwenswarm.py            # background; logs in .e2e/logs/jiuwenswarm.log
    python scripts/start_jiuwenswarm.py --status
    python scripts/start_jiuwenswarm.py --stop

What it does:
  1. ``jiuwenswarm-init`` into the isolated ``JIUWENSWARM_HOME`` (once);
  2. writes the model settings into ``<home>/.jiuwenswarm/config/.env``:
     ``API_BASE`` = the router gateway, ``MODEL_NAME`` = ``JW_MODEL_NAME``,
     ``MODEL_PROVIDER=OpenAI``, and the four service ports;
  3. checks those ports are free, then runs ``jiuwenswarm-start app``
     (AgentServer + Gateway; no web UI) and waits for the Gateway WebSocket.

AppWorld launches use a repository-owned Gateway transport adapter for
request-correlated, post-cleanup completion events. Installed JiuwenSwarm
source and agent behavior are preserved.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _e2e_common as c  # noqa: E402

APP = c.REPO / "examples" / "jiuwenswarm" / "app.py"

# Everything the E2E instance needs in JiuwenSwarm's .env, keyed by .env name.
# Values are computed in env_settings(); this is the documented list.
MANAGED_KEYS = ("API_BASE", "API_KEY", "MODEL_NAME", "MODEL_PROVIDER",
                "AGENT_SERVER_PORT", "WEB_PORT", "GATEWAY_PORT", "FRONTEND_PORT",
                "BROWSER_RUNTIME_MCP_ENABLED", "JIUWENSWARM_ENABLE_ORIGIN_CHECK")


def app_venv(config: c.Config) -> Path:
    venv = config.path_of("APP_VENV", ".venv-jiuwenswarm")
    if not c.venv_python(venv).exists():
        raise c.E2EError("JiuwenSwarm venv not found at {0}; run `python scripts/setup.py` first".format(venv))
    return venv


def home_dir(config: c.Config) -> Path:
    return config.path_of("JIUWENSWARM_HOME", ".e2e/jw-home")


def env_file(config: c.Config) -> Path:
    return home_dir(config) / ".jiuwenswarm" / "config" / ".env"


def ports(config: c.Config) -> Dict[str, int]:
    return {
        "AGENT_SERVER_PORT": config.get_int("JW_AGENT_SERVER_PORT", 22092),
        "WEB_PORT": config.get_int("JW_WEB_PORT", 23000),
        "GATEWAY_PORT": config.get_int("JW_GATEWAY_PORT", 23001),
        "FRONTEND_PORT": config.get_int("JW_FRONTEND_PORT", 5177),
    }


def gateway_ws_url(config: c.Config) -> str:
    return config.get("JW_GATEWAY_URL") or "ws://127.0.0.1:{0}/tui".format(ports(config)["GATEWAY_PORT"])


def router_api_base(config: c.Config) -> str:
    explicit = config.get("JW_API_BASE")
    if explicit:
        return explicit
    host = config.get("ROUTER_HOST", "127.0.0.1") or "127.0.0.1"
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return "http://{0}:{1}/v1".format(host, config.get_int("ROUTER_PORT", 8765))


def env_settings(config: c.Config) -> Dict[str, str]:
    settings = {
        "API_BASE": '"{0}"'.format(router_api_base(config)),
        # The router gateway does not check this key; it uses its own per-backend keys.
        "API_KEY": '"{0}"'.format(config.get("JW_API_KEY", "router-e2e")),
        "MODEL_NAME": '"{0}"'.format(config.get("JW_MODEL_NAME", "router")),
        "MODEL_PROVIDER": "OpenAI",
        # The browser MCP runtime needs Node/npx and is irrelevant here.
        "BROWSER_RUNTIME_MCP_ENABLED": "0",
        "JIUWENSWARM_ENABLE_ORIGIN_CHECK": "0",
    }
    settings.update({k: str(v) for k, v in ports(config).items()})
    return settings


def patch_env_file(path: Path, settings: Dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    for key, value in settings.items():
        pattern = re.compile(r"^\s*{0}\s*=.*$".format(re.escape(key)), re.M)
        line = "{0}={1}".format(key, value)
        if pattern.search(text):
            text = pattern.sub(line, text, count=1)
        else:
            text = text.rstrip("\n") + "\n" + line + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def process_env(config: c.Config) -> Dict[str, str]:
    env = dict(os.environ)
    env["JIUWENSWARM_HOME"] = str(home_dir(config))
    for key, value in ports(config).items():
        env[key] = str(value)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # openjiuwen's file tools keep sqlite locks under TMPDIR; on a shared host
    # the system temp dir may belong to another user, so give it a private one.
    tmp = c.state_dir(config) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.setdefault("TMPDIR", str(tmp))
    return env


def ensure_workspace(config: c.Config) -> Path:
    """Initialise the isolated JiuwenSwarm home and write the router settings into its .env."""
    venv = app_venv(config)
    home = home_dir(config)
    home.mkdir(parents=True, exist_ok=True)
    target = env_file(config)
    if not target.is_file():
        c.info("initialising JiuwenSwarm workspace under {0}".format(home))
        c.run([str(c.venv_bin(venv, "jiuwenswarm-init"))], cwd=home, env=process_env(config), capture=True, timeout=300)
        if not target.is_file():
            raise c.E2EError("jiuwenswarm-init did not create {0}".format(target))
    patch_env_file(target, env_settings(config))
    c.info("JiuwenSwarm .env: {0}".format(target))
    c.info("  API_BASE={0}  MODEL_NAME={1}  ports={2}".format(
        router_api_base(config), config.get("JW_MODEL_NAME", "router"), ports(config)))
    return target


def start(config: c.Config) -> int:
    venv = app_venv(config)
    c.step("JiuwenSwarm")
    ensure_workspace(config)
    record = c.read_pid(config, "jiuwenswarm")
    if record and c.pid_alive(int(record["pid"])):
        c.info("JiuwenSwarm already running (pid {0})".format(record["pid"]))
    else:
        for name, port in ports(config).items():
            if name == "FRONTEND_PORT":
                continue  # `app` mode does not start the web UI
            if not c.port_free("127.0.0.1", port):
                raise c.E2EError("port {0} ({1}) is in use. Another JiuwenSwarm instance? Stop it, or change JW_*_PORT in configs/e2e.env".format(port, name))
        log_file = c.logs_dir(config) / "jiuwenswarm.log"
        if config.get("AW_MCP_PORT"):
            # Preserve JiuwenSwarm's app supervision; add request-correlated,
            # post-cleanup boundaries only to the AppWorld Gateway process.
            cmd = [str(c.venv_python(venv)), str(c.REPO / "examples/appworld/gateway_runtime.py")]
        else:
            cmd = [str(c.venv_bin(venv, "jiuwenswarm-start")), "app"]
        proc = c.spawn_detached(cmd, log_file, cwd=home_dir(config), env=process_env(config))
        c.write_pid(config, "jiuwenswarm", proc.pid, {"gateway_url": gateway_ws_url(config), "log": str(log_file), "home": str(home_dir(config))})
        c.info("waiting for the Gateway on {0} (first start takes ~30–60 s) …".format(gateway_ws_url(config)))
        deadline = time.time() + 180
        gw_port = ports(config)["GATEWAY_PORT"]
        while time.time() < deadline:
            if proc.poll() is not None:
                raise c.E2EError("jiuwenswarm-start exited with code {0}; see {1}\n{2}".format(proc.returncode, log_file, c.tail(log_file, 20)))
            if c.tcp_open("127.0.0.1", gw_port):
                break
            time.sleep(1)
        else:
            raise c.E2EError("JiuwenSwarm Gateway did not open port {0} within 180 s; see {1}\n{2}".format(gw_port, log_file, c.tail(log_file, 20)))
    return ping(config)


def ping(config: c.Config) -> int:
    venv = app_venv(config)
    result = c.run([str(c.venv_python(venv)), str(APP), "--gateway-url", gateway_ws_url(config), "--ping"],
                   cwd=c.REPO, env=process_env(config), check=False, capture=True, timeout=60)
    if result.returncode == 0:
        c.ok("JiuwenSwarm Gateway answers at {0}".format(gateway_ws_url(config)))
        return 0
    c.fail("JiuwenSwarm Gateway did not answer: {0}".format((result.stdout or result.stderr).strip()))
    return 1


def status(config: c.Config) -> int:
    record = c.read_pid(config, "jiuwenswarm")
    if record and c.pid_alive(int(record["pid"])):
        c.info("jiuwenswarm: running (pid {0}) home={1}".format(record["pid"], record.get("home")))
    else:
        c.info("jiuwenswarm: not running (no live pid file)")
    for name, port in ports(config).items():
        if name != "FRONTEND_PORT":
            c.info("  {0}={1}: {2}".format(name, port, "open" if c.tcp_open("127.0.0.1", port) else "closed"))
    try:
        return ping(config)
    except c.E2EError as exc:
        c.fail(str(exc))
        return 1


def stop(config: c.Config) -> int:
    if not c.stop_service(config, "jiuwenswarm"):
        c.info("jiuwenswarm: not running")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--stop", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--init-only", action="store_true", help="only (re)write the workspace configuration")
    args = parser.parse_args(argv)
    config = c.Config()
    try:
        if args.status:
            return status(config)
        if args.stop:
            return stop(config)
        if args.init_only:
            ensure_workspace(config)
            return 0
        return start(config)
    except c.E2EError as exc:
        c.die(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
