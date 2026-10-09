"""Shared helpers for the E2E scripts. Standard library only; Python 3.8+.

Configuration comes from ``configs/e2e.env`` (created from ``e2e.env.example``
by ``setup.py``), overridden by real environment variables. Relative paths in
it are resolved against the repository root, so the same file works from any
working directory and on any platform.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, NoReturn, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
CONFIG_EXAMPLE = REPO / "configs" / "e2e.env.example"
CONFIG_FILE = REPO / "configs" / "e2e.env"
IS_WINDOWS = os.name == "nt"

_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


class E2EError(RuntimeError):
    """A failure with a message meant for the person running the script."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _ENV_LINE.match(line)
        if not match:
            continue
        key, value = match.group(1), match.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


class Config:
    """``configs/e2e.env`` merged under the real environment."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or CONFIG_FILE
        self.file_values = parse_env_file(self.path)
        if not self.file_values and CONFIG_EXAMPLE.is_file():
            self.file_values = parse_env_file(CONFIG_EXAMPLE)

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        value = os.environ.get(key)
        if value is None or value == "":
            value = self.file_values.get(key)
        return default if value is None or value == "" else value

    def require(self, key: str) -> str:
        value = self.get(key)
        if value is None:
            raise E2EError("{0} is not set; add it to {1} or the environment".format(key, self.path))
        return value

    def get_int(self, key: str, default: int) -> int:
        raw = self.get(key)
        try:
            return int(raw) if raw is not None else default
        except ValueError:
            raise E2EError("{0} must be an integer, got {1!r}".format(key, raw))

    def get_bool(self, key: str, default: bool) -> bool:
        raw = self.get(key)
        if raw is None:
            return default
        return raw.strip().lower() in ("1", "true", "yes", "on")

    def path_of(self, key: str, default: str) -> Path:
        return resolve(self.get(key, default) or default)

    def exported(self) -> Dict[str, str]:
        """Everything from the file that the environment does not already define."""
        merged = dict(self.file_values)
        merged.update({k: v for k, v in os.environ.items() if k in merged})
        return merged


def resolve(path_like: str) -> Path:
    path = Path(os.path.expanduser(path_like))
    return path if path.is_absolute() else (REPO / path).resolve()


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def venv_bin(venv: Path, name: str) -> Path:
    return venv / ("Scripts/{0}.exe".format(name) if IS_WINDOWS else "bin/{0}".format(name))


def state_dir(config: Config) -> Path:
    directory = config.path_of("E2E_STATE_DIR", ".e2e")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def logs_dir(config: Config) -> Path:
    directory = state_dir(config) / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def pids_dir(config: Config) -> Path:
    directory = state_dir(config) / "pids"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty() and (not IS_WINDOWS or bool(os.environ.get("WT_SESSION")))


_COLOR = _supports_color()


def _paint(text: str, code: str) -> str:
    return "\033[{0}m{1}\033[0m".format(code, text) if _COLOR else text


def step(message: str) -> None:
    print(_paint("==> ", "1;34") + message, flush=True)


def info(message: str) -> None:
    print("    " + message, flush=True)


def ok(message: str) -> None:
    print(_paint("[PASS] ", "1;32") + message, flush=True)


def warn(message: str) -> None:
    print(_paint("[WARN] ", "1;33") + message, flush=True)


def fail(message: str) -> None:
    print(_paint("[FAIL] ", "1;31") + message, flush=True)


def die(message: str, code: int = 1) -> NoReturn:
    print(_paint("error: ", "1;31") + message, file=sys.stderr, flush=True)
    sys.exit(code)


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------


def run(cmd: Sequence[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None,
        check: bool = True, capture: bool = False, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    info("$ " + " ".join(_quote(c) for c in cmd))
    try:
        return subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, env=env, check=check,
                              capture_output=capture, text=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise E2EError("command failed ({0}): {1}{2}".format(exc.returncode, " ".join(cmd), "\n" + detail if detail else ""))
    except FileNotFoundError:
        raise E2EError("command not found: {0}".format(cmd[0]))


def _quote(arg: str) -> str:
    return '"{0}"'.format(arg) if " " in arg else arg


def spawn_detached(cmd: Sequence[str], log_file: Path, cwd: Optional[Path] = None,
                   env: Optional[Dict[str, str]] = None) -> subprocess.Popen:
    """Start a long-running service that outlives this script, logging to ``log_file``."""
    handle = open(log_file, "ab")
    kwargs: Dict[str, Any] = {
        "cwd": str(cwd) if cwd else None, "env": env, "stdin": subprocess.DEVNULL,
        "stdout": handle, "stderr": subprocess.STDOUT,
    }
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
    else:
        kwargs["start_new_session"] = True
    info("$ " + " ".join(_quote(c) for c in cmd) + "  > " + str(log_file))
    return subprocess.Popen(list(cmd), **kwargs)


def write_pid(config: Config, name: str, pid: int, extra: Optional[Dict[str, Any]] = None) -> Path:
    path = pids_dir(config) / (name + ".json")
    payload = {"pid": pid, "started": time.time()}
    payload.update(extra or {})
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def read_pid(config: Config, name: str) -> Optional[Dict[str, Any]]:
    path = pids_dir(config) / (name + ".json")
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def clear_pid(config: Config, name: str) -> None:
    path = pids_dir(config) / (name + ".json")
    if path.exists():
        path.unlink()


def pid_alive(pid: int) -> bool:
    if IS_WINDOWS:
        out = subprocess.run(["tasklist", "/FI", "PID eq {0}".format(pid), "/NH"], capture_output=True, text=True)
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop_pid(pid: int, timeout: float = 15.0) -> bool:
    """Terminate a service started by ``spawn_detached`` and its children."""
    if not pid_alive(pid):
        return True
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGTERM)  # the whole session started by spawn_detached
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        _reap(pid)
        if not pid_alive(pid):
            return True
        time.sleep(0.3)
    if not IS_WINDOWS:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        time.sleep(0.5)
        _reap(pid)
    return not pid_alive(pid)


def _reap(pid: int) -> None:
    """Collect the exit status if ``pid`` is our own child, so it does not linger as a zombie."""
    if IS_WINDOWS:
        return
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        pass  # not our child; init reaps it


def stop_service(config: Config, name: str) -> bool:
    record = read_pid(config, name)
    if not record:
        return False
    pid = int(record["pid"])
    alive = pid_alive(pid)
    if alive:
        stopped = stop_pid(pid)
        info("{0}: pid {1} {2}".format(name, pid, "stopped" if stopped else "did not exit"))
    clear_pid(config, name)
    return alive


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------


def port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def tcp_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_json(url: str, method: str = "GET", body: Optional[Dict[str, Any]] = None,
              headers: Optional[Dict[str, str]] = None, timeout: float = 30.0) -> "HttpResult":
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return HttpResult(response.status, dict(response.headers.items()), raw)
    except urllib.error.HTTPError as exc:
        return HttpResult(exc.code, dict(exc.headers.items()), exc.read())
    except (urllib.error.URLError, OSError) as exc:
        raise E2EError("cannot reach {0}: {1}".format(url, getattr(exc, "reason", exc)))


class HttpResult:
    def __init__(self, status: int, headers: Dict[str, str], raw: bytes) -> None:
        self.status = status
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.raw = raw

    @property
    def json(self) -> Any:
        try:
            return json.loads(self.raw.decode("utf-8")) if self.raw else None
        except ValueError:
            return None

    @property
    def text(self) -> str:
        return self.raw.decode("utf-8", errors="replace")


def wait_for(predicate, timeout: float, interval: float = 0.5, what: str = "service") -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if predicate():
                return True
        except Exception:  # noqa: BLE001 — probing
            pass
        time.sleep(interval)
    return False


def wait_for_health(url: str, timeout: float, proc: Optional[subprocess.Popen] = None, log_file: Optional[Path] = None) -> Dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise E2EError("process exited with code {0} before becoming healthy{1}".format(
                proc.returncode, "; see " + str(log_file) if log_file else ""))
        try:
            result = http_json(url, timeout=3)
            if result.status == 200 and isinstance(result.json, dict):
                return result.json
        except E2EError:
            pass
        time.sleep(0.5)
    raise E2EError("{0} did not become healthy within {1:.0f}s{2}".format(
        url, timeout, "; see " + str(log_file) if log_file else ""))


def tail(path: Path, lines: int = 30) -> str:
    if not path.is_file():
        return ""
    content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(content[-lines:])


def which(name: str) -> Optional[str]:
    return shutil.which(name)


def python_version(python: Path) -> Optional[tuple]:
    try:
        out = subprocess.run([str(python), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    parts = out.stdout.split()
    return (int(parts[0]), int(parts[1])) if len(parts) == 2 else None
