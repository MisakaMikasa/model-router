"""OpenAI-compatible HTTP front for the openjiuwen model router.

The router kernel only decides; it never carries traffic (README: "the host
calls the selected model itself, then reports back"). JiuwenSwarm, like most
agent frameworks, only knows how to talk to an OpenAI-compatible endpoint. This
gateway is the host that joins the two:

    JiuwenSwarm ──POST /v1/chat/completions──▶ gateway
                                                │ router.route()     (openjiuwen kernel, in-process)
                                                │ forward to the backend mapped to the selected model
                                                │ router.report()    (latency / outcome feedback)
    JiuwenSwarm ◀── response + X-Router-* headers ──┘

It is a thin host, not a change to the router: every decision comes from
``openjiuwen.Router`` (``x_router.build_router`` when the profile has an
``[x-router]`` table, ``Router.from_config`` otherwise), and the only routing
state is the router's own.

Profile
-------
One TOML file holds both the router's profile (which the kernel reads) and a
``[gateway]`` table (which only this file reads; the kernel ignores unknown
tables). Every id in ``[targets] models`` must have a backend::

    [gateway]
    host = "127.0.0.1"
    port = 8765
    decision_log = "${E2E_STATE_DIR:-.e2e}/router_decisions.jsonl"

    [gateway.backends.local]
    base_url = "${LOCAL_BACKEND_URL:-http://127.0.0.1:8766/v1}"
    model = "mock-local"
    api_key_env = "LOCAL_BACKEND_API_KEY"     # name of the variable, never the key

``${VAR}`` and ``${VAR:-default}`` in ``[gateway]`` string values are expanded
from the environment at start-up, so one profile serves every machine.

Endpoints
---------
    GET  /health                      router assembled, algorithm, targets, backends
    GET  /v1/models                   the routable target ids
    POST /v1/chat/completions         route, forward (streaming or not), report
    GET  /router/decisions?limit=N    most recent decisions, newest last
    GET  /router/stats                counters per selected model / backend status

Every proxied response carries ``X-Router-Route-Id``, ``X-Router-Selected-Model``,
``X-Router-Backend``, ``X-Router-Backend-Model``, ``X-Router-Reasoning`` and
``X-Router-Algorithm``; the same record is appended to the decision log. That
is what lets a test prove the router was in the path rather than bypassed.

Standard library only. Run from the router's virtual environment::

    python examples/jiuwenswarm/router_gateway.py --profile configs/e2e_mock.toml
"""

from __future__ import annotations

import argparse
import collections
import http.client
import json
import logging
import os
import random
import re
import signal
import ssl
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Tuple
from urllib.parse import parse_qs, urlparse

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

__all__ = ["GatewayConfig", "Backend", "Captured", "RouterGateway", "load_profile", "main"]

log = logging.getLogger("router-gateway")

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_TIMEOUT_SECS = 600
HISTORY = 500
DEFAULT_SESSION = "jiuwenswarm"
DEFAULT_AGENT = "jiuwenswarm"
SETTLE_WORKERS = 4       # judge calls in flight (an API judge; a local one would want 1)
SETTLE_QUEUE = 256

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

# Upstream statuses that are about the backend's state, not the request:
# treated like 5xx (exclude the target, retry another).
_RETRY_STATUSES = {408, 429}

# Hop-by-hop headers are never forwarded in either direction (RFC 7230 §6.1).
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "content-length", "host",
    # not hop-by-hop, but http.server adds its own and duplicates confuse clients
    "server", "date",
}


# ---------------------------------------------------------------------------
# Profile
# ---------------------------------------------------------------------------


def _read_toml(path: Path) -> Dict[str, Any]:
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:  # Python < 3.11
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            raise SystemExit("reading TOML on Python < 3.11 needs `pip install tomli`")
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def expand_env(value: Any) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` in strings, recursively through tables and lists."""
    if isinstance(value, str):
        def repl(match: "re.Match[str]") -> str:
            name, default = match.group(1), match.group(2)
            found = os.environ.get(name)
            if found is None or found == "":
                if default is None:
                    raise KeyError("environment variable {0} is not set and has no default".format(name))
                return default
            return found
        return _ENV_REF.sub(repl, value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


class Backend:
    """Where one routable target id is actually served."""

    def __init__(self, name: str, table: Mapping[str, Any]) -> None:
        self.name = name
        base_url = str(table.get("base_url") or "").rstrip("/")
        if not base_url:
            raise ValueError("[gateway.backends.{0}] needs base_url".format(name))
        self.base_url = base_url
        self.model = str(table.get("model") or name)
        self.api_key_env = table.get("api_key_env")
        self.timeout_secs = float(table.get("timeout_secs", DEFAULT_TIMEOUT_SECS))
        self.headers = {str(k): str(v) for k, v in (table.get("headers") or {}).items()}
        self.verify_tls = bool(table.get("verify_tls", True))
        # A tier that would be served on-device in production but is simulated
        # through a paid API here: its bill is logged as cost_billed, while the
        # cost reported to the bandit (and summed as "real cost") is 0.0.
        self.pretend_local = bool(table.get("pretend_local", False))
        # Ask the backend to put `cost` in `usage` (OpenRouter honours this);
        # off by default because strict servers reject unknown fields.
        self.usage_include = bool(table.get("usage_include", False))
        # Request fields added when forwarding to this backend (e.g. an
        # OpenRouter `provider` preference); the client's own fields win.
        self.extra_body = dict(table.get("extra_body") or {})
        # Request fields removed before forwarding to this backend: some
        # models take no sampling temperature (OpenAI reasoning models on
        # OpenRouter), and with provider.require_parameters a field the model
        # does not support leaves no endpoint at all.
        self.drop_fields = [str(f) for f in (table.get("drop_fields") or [])]
        # Ceiling for the client's max_tokens on this backend: a simulated
        # local model has a fixed window, and a client asking for more output
        # than fits next to its prompt gets an error instead of an answer.
        cap = table.get("max_tokens_cap")
        self.max_tokens_cap = int(cap) if cap is not None else None
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("[gateway.backends.{0}] base_url must be http(s)://host[:port]/path, got {1!r}".format(name, base_url))
        self._parsed = parsed

    @property
    def api_key(self) -> Optional[str]:
        if not self.api_key_env:
            return None
        return os.environ.get(str(self.api_key_env)) or None

    def describe(self) -> Dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "api_key_present": self.api_key is not None,
            "pretend_local": self.pretend_local,
            "max_tokens_cap": self.max_tokens_cap,
            "extra_body": self.extra_body,
            "drop_fields": self.drop_fields,
        }

    def open(self) -> http.client.HTTPConnection:
        parsed = self._parsed
        if parsed.scheme == "https":
            context = ssl.create_default_context()
            if not self.verify_tls:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
            return http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=self.timeout_secs, context=context)
        return http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=self.timeout_secs)

    def path(self, suffix: str) -> str:
        return (self._parsed.path.rstrip("/") or "") + suffix


class GatewayConfig:
    def __init__(self, profile: Mapping[str, Any], profile_path: Optional[Path] = None) -> None:
        self.profile = dict(profile)
        self.profile_path = profile_path
        table = expand_env(dict(profile.get("gateway") or {}))
        self.host = str(table.get("host") or os.environ.get("ROUTER_HOST") or DEFAULT_HOST)
        self.port = int(os.environ.get("ROUTER_PORT") or table.get("port") or DEFAULT_PORT)
        self.forward_client_auth = bool(table.get("forward_client_auth", False))
        self.max_attempts = int(table.get("max_attempts", 0))  # 0 = one per target
        # ε-exploration for the bandit: with this probability a request is
        # served on a tier adjacent to the classifier's, so the store gathers
        # evidence about tiers the classifier never picks. 0 disables it.
        self.explore_epsilon = float(os.environ.get("ROUTER_EXPLORE_EPSILON") or table.get("explore_epsilon", 0.0) or 0.0)
        if not 0.0 <= self.explore_epsilon <= 1.0:
            raise ValueError("[gateway] explore_epsilon must be within [0, 1]")
        seed = os.environ.get("ROUTER_EXPLORE_SEED") or table.get("explore_seed")
        self.explore_seed = int(seed) if seed not in (None, "") else None
        # Which neighbour tiers exploration may pick: "both" (default), "down"
        # (only the cheaper one, when sampling expensive tiers is not worth the
        # bill) or "up".
        self.explore_direction = str(os.environ.get("ROUTER_EXPLORE_DIRECTION") or table.get("explore_direction") or "both").lower()
        if self.explore_direction not in ("both", "down", "up"):
            raise ValueError("[gateway] explore_direction must be both, down or up")
        # Highest tier exploration may step up to. Sampling the top tier can
        # cost more than everything it could teach (a reasoning model is
        # tens of times the price of the tier below it).
        max_tier = os.environ.get("ROUTER_EXPLORE_MAX_TIER") or table.get("explore_max_tier")
        self.explore_max_tier = str(max_tier).strip().upper() if max_tier else None
        if self.explore_max_tier is not None and self.explore_max_tier not in ("SIMPLE", "MEDIUM", "COMPLEX", "RESEARCH", "REASONING"):
            raise ValueError("[gateway] explore_max_tier must be a tier name, got {0!r}".format(max_tier))
        # A regex with one group, matched against the request text, that names
        # the task a call belongs to (e.g. the benchmark workspace in the system
        # prompt). The match is logged as task_id and used as the session id.
        pattern = table.get("task_id_pattern")
        self.task_id_pattern = re.compile(str(pattern)) if pattern else None
        # Tool definitions to strip from every request before routing and
        # forwarding: names, and name prefixes. Agent frameworks register
        # tools a benchmark never uses (and some, like ask_user, that stall an
        # unattended run); their schemas can be most of the prompt.
        self.drop_tools = {str(t) for t in (table.get("drop_tools") or [])}
        self.drop_tool_prefixes = tuple(str(t) for t in (table.get("drop_tool_prefixes") or []))
        # Allowlist alternative: when set, every tool not named here is
        # dropped (a benchmark whose only interface is one MCP tool).
        self.keep_tools = {str(t) for t in (table.get("keep_tools") or [])}
        # A path from the environment is relative to the working directory; one
        # written in the profile is relative to the profile, so the file stays
        # meaningful wherever the gateway is started from.
        env_log = os.environ.get("ROUTER_DECISION_LOG")
        if env_log:
            self.decision_log: Optional[Path] = Path(env_log).expanduser().resolve()
        elif table.get("decision_log"):
            base = profile_path.parent if profile_path else Path.cwd()
            self.decision_log = (base / Path(str(table["decision_log"])).expanduser()).resolve()
        else:
            self.decision_log = None

        targets = list((profile.get("targets") or {}).get("models") or [])
        if not targets:
            raise ValueError("profile has no [targets] models")
        self.targets = [str(t) for t in targets]

        backends_table = table.get("backends") or {}
        self.backends = {name: Backend(name, spec) for name, spec in backends_table.items()}
        missing = [t for t in self.targets if t not in self.backends]
        if missing:
            raise ValueError(
                "every routable target needs a [gateway.backends.<id>] table; missing: {0}".format(", ".join(missing))
            )

    def describe(self) -> Dict[str, Any]:
        return {
            "profile": str(self.profile_path) if self.profile_path else None,
            "host": self.host,
            "port": self.port,
            "targets": self.targets,
            "backends": {name: backend.describe() for name, backend in self.backends.items()},
            "decision_log": str(self.decision_log) if self.decision_log else None,
            "explore_epsilon": self.explore_epsilon,
            "explore_direction": self.explore_direction,
            "explore_max_tier": self.explore_max_tier,
            "task_id_pattern": self.task_id_pattern.pattern if self.task_id_pattern else None,
            "drop_tools": sorted(self.drop_tools),
            "drop_tool_prefixes": list(self.drop_tool_prefixes),
            "keep_tools": sorted(self.keep_tools),
        }

    def filter_tools(self, body: Dict[str, Any]) -> int:
        """Drop the configured tools from ``body`` in place; returns the removed tools' names."""
        tools = body.get("tools")
        if not isinstance(tools, list) or not (self.drop_tools or self.drop_tool_prefixes or self.keep_tools):
            return []
        kept = []
        removed_names = []
        for tool in tools:
            name = ""
            if isinstance(tool, dict):
                function = tool.get("function")
                name = str((function if isinstance(function, dict) else tool).get("name") or "")
            if self.keep_tools and name not in self.keep_tools:
                removed_names.append(name)
                continue
            if name in self.drop_tools or (name and name.startswith(self.drop_tool_prefixes)):
                removed_names.append(name)
                continue
            kept.append(tool)
        if removed_names:
            body["tools"] = kept
        return removed_names


def load_profile(path: Path) -> Tuple[Dict[str, Any], GatewayConfig]:
    profile = _read_toml(path)
    return profile, GatewayConfig(profile, path)


# ---------------------------------------------------------------------------
# Router host
# ---------------------------------------------------------------------------


class RouterGateway:
    """Owns the router instance and the decision history; shared by all handler threads."""

    def __init__(self, profile: Mapping[str, Any], config: GatewayConfig, judge: Any = None) -> None:
        self.config = config
        # With a bandit or a judge in the profile the x-router service owns the
        # router: it builds the retrieval hint on route() and the store behind
        # it. Otherwise the bare router is enough. ``judge`` replaces the one
        # the profile names (tests inject a stub).
        self.service = self._assemble_service(profile, judge)
        self.router = self.service.router if self.service is not None else self._assemble(profile)
        self.params = self.service.params if self.service is not None else None
        self.judge = self.service.judge if self.service is not None else None
        self.algorithm = self.router.algorithm_name()
        self._lock = threading.Lock()          # route/report are serialised
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=HISTORY)
        self._counts: Dict[str, Any] = {
            "requests": 0, "routed": 0, "upstream_ok": 0, "upstream_failed": 0,
            "retries": 0, "no_target": 0, "explored": 0, "by_selected_model": {}, "by_served_model": {},
        }
        self._settle: Dict[str, int] = {"submitted": 0, "settled": 0, "judge_failed": 0, "dropped_full": 0}
        self._settle_inflight = 0
        self._executor = ThreadPoolExecutor(max_workers=SETTLE_WORKERS, thread_name_prefix="gateway-settle") if self.judge is not None else None
        self._random = random.Random(config.explore_seed)
        self.started_at = time.time()
        if config.decision_log is not None:
            config.decision_log.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _assemble(profile: Mapping[str, Any]) -> Any:
        from openjiuwen import Router  # noqa: WPS433 — needs the native extension

        if "x-router" in profile:
            from openjiuwen import x_router
            return x_router.build_router(dict(profile))
        return Router.from_config(dict(profile))

    @staticmethod
    def _assemble_service(profile: Mapping[str, Any], judge: Any = None) -> Any:
        section = profile.get("x-router")
        if not isinstance(section, Mapping):
            return None
        if section.get("bandit") is None and section.get("judge_model") is None and judge is None:
            return None
        from openjiuwen import x_router
        return x_router.build_service(dict(profile), judge=judge)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        if self.service is not None:
            self.service.close()

    # -- tiers -------------------------------------------------------------

    def tier_of(self, selection: Any) -> Optional[str]:
        """The tier the selection routed to, or None for a non-x-router algorithm."""
        try:
            from openjiuwen.x_router import parse_reasoning
            return parse_reasoning(selection.reasoning).get("tier")
        except (ValueError, AttributeError):
            return None

    def explore(self, selection: Any, targets: List[str]) -> Tuple[Optional[str], Optional[str]]:
        """Pick an adjacent tier to serve instead, or (None, None) to keep the selection.

        Only tiers whose model is a routable, non-excluded target other than
        the selected one are candidates; when none qualifies the selection
        stands, so exploration never turns into a degrade.
        """
        if self.params is None or self.config.explore_epsilon <= 0.0:
            return None, None
        tier = self.tier_of(selection)
        if tier is None or self._random.random() >= self.config.explore_epsilon:
            return None, None
        from openjiuwen.x_router import ComplexityLevel
        level = ComplexityLevel.parse(tier)
        steps = {"both": (-1, 1), "down": (-1,), "up": (1,)}[self.config.explore_direction]
        ceiling = ComplexityLevel.parse(self.config.explore_max_tier) if self.config.explore_max_tier else None
        candidates = []
        for value in (int(level) + step for step in steps):
            try:
                neighbour = ComplexityLevel(value)
            except ValueError:
                continue
            if ceiling is not None and neighbour > ceiling:
                continue
            capability = self.params.local_capability
            if capability is not None and neighbour <= capability:
                model = self.params.local_model
            else:
                model = self.params.model_for(neighbour)
            if model in targets and model != selection.selected_model_id:
                candidates.append((neighbour.name, model))
        if not candidates:
            return None, None
        return self._random.choice(candidates)

    # -- request shaping -------------------------------------------------

    @staticmethod
    def route_request(messages: List[Dict[str, Any]], session_id: str, agent_id: str, exclusions: List[str]) -> Dict[str, Any]:
        # x_router.build_request flattens list-shaped content, which the kernel
        # rejects; it is pure and works for any algorithm.
        from openjiuwen.x_router import build_request
        return build_request(messages, session_id=session_id, agent_id=agent_id, exclusions=exclusions)

    def route(self, messages: List[Dict[str, Any]], session_id: str, agent_id: str, exclusions: List[str]) -> Any:
        with self._lock:
            if self.service is not None:
                return self.service.route(messages, session_id=session_id, agent_id=agent_id, exclusions=exclusions)
            request = self.route_request(messages, session_id, agent_id, exclusions)
            return self.router.route_sync(request)

    def report(self, selection: Any, outcome: str, latency_ms: int, session_id: str, agent_id: str,
               served_model: Optional[str] = None) -> None:
        """Call feedback. ``served_model`` names the target actually called when it differs (exploration)."""
        feedback = {
            "session_id": session_id,
            "agent_id": agent_id,
            "selected_model_id": served_model or selection.selected_model_id,
            "route_id": selection.route_id,
            "call": {"outcome": outcome, "latency_ms": int(latency_ms)},
        }
        with self._lock:
            try:
                self.router.report_sync(feedback)
            except Exception as exc:  # noqa: BLE001 — feedback is a hint, never fatal
                log.warning("report failed for route %s: %s", selection.route_id, exc)

    def score(self, selection: Any, tier_served: Optional[str], messages: List[Dict[str, Any]], captured: "Captured",
              tools: Any, cost_usd: Optional[float], session_id: str, agent_id: str) -> bool:
        """Schedule the bandit's second report: judge the turn, file its quality under ``tier_served``.

        This is ``XRouterService.report``'s scoring half, reimplemented so the
        observation lands on the tier that was actually served rather than the
        one the selection named — the difference is what exploration is for.
        """
        if self._executor is None or tier_served is None or captured.response_text is None:
            return False
        with self._lock:
            if self._settle_inflight >= SETTLE_QUEUE:
                self._settle["dropped_full"] += 1
                return False
            self._settle_inflight += 1
            self._settle["submitted"] += 1
        try:
            self._executor.submit(self._run_score, selection, tier_served, list(messages), captured.response_text,
                                  list(captured.tool_calls), list(tools or ()), cost_usd, session_id, agent_id)
        except RuntimeError:
            with self._lock:
                self._settle_inflight -= 1
                self._settle["dropped_full"] += 1
            return False
        return True

    def _run_score(self, selection: Any, tier_served: str, messages: List[Dict[str, Any]], response_text: str,
                   tool_calls: List[Any], tools: List[Any], cost_usd: Optional[float], session_id: str, agent_id: str) -> None:
        from openjiuwen.x_router import build_bandit_feedback
        from openjiuwen.x_router.judge import build_judge_request, parse_judge_score
        try:
            request = build_judge_request(messages, response_text, tool_calls, tools)
            quality = parse_judge_score(self.judge.score(request))
            feedback = build_bandit_feedback(selection, {tier_served: (quality, cost_usd)},
                                             session_id=session_id, agent_id=agent_id)
            with self._lock:
                self.router.report_sync(feedback)
                self._settle["settled"] += 1
        except Exception as exc:  # noqa: BLE001 — a worker must never die silently
            with self._lock:
                self._settle["judge_failed"] += 1
                failures = self._settle["judge_failed"]
            if failures in (1, 10, 100, 1000):
                log.warning("scoring failed (%d so far) for route %s: %s", failures, selection.route_id, exc)
        finally:
            with self._lock:
                self._settle_inflight -= 1

    # -- bookkeeping -----------------------------------------------------

    def record(self, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._history.append(entry)
            counts = self._counts
            counts["requests"] += 1
            if entry.get("selected_model_id"):
                counts["routed"] += 1
                by_model = counts["by_selected_model"]
                by_model[entry["selected_model_id"]] = by_model.get(entry["selected_model_id"], 0) + 1
            if entry.get("served_model_id"):
                by_served = counts["by_served_model"]
                by_served[entry["served_model_id"]] = by_served.get(entry["served_model_id"], 0) + 1
            if entry.get("explored"):
                counts["explored"] += 1
            if entry.get("upstream_status") and 200 <= int(entry["upstream_status"]) < 300:
                counts["upstream_ok"] += 1
            else:
                counts["upstream_failed"] += 1
            counts["retries"] += max(0, int(entry.get("attempt", 1)) - 1)
            if entry.get("error") == "no_target":
                counts["no_target"] += 1
        if self.config.decision_log is not None:
            logged = {k: v for k, v in entry.items() if not k.startswith("_")}
            try:
                with open(self.config.decision_log, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(logged, ensure_ascii=False) + "\n")
            except OSError as exc:
                log.warning("cannot append decision log %s: %s", self.config.decision_log, exc)

    def decisions(self, limit: int, session_id: Optional[str] = None, contains: Optional[str] = None) -> List[Dict[str, Any]]:
        """Recent decisions, oldest first. ``contains`` matches the request's user text (kept in memory only)."""
        with self._lock:
            items = list(self._history)
        if session_id:
            items = [item for item in items if item.get("session_id") == session_id]
        if contains:
            items = [item for item in items if contains in item.get("_search_text", "")]
        items = items[-limit:] if limit > 0 else items
        return [{k: v for k, v in item.items() if not k.startswith("_")} for item in items]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            counts = json.loads(json.dumps(self._counts))
            settle = dict(self._settle)
            settle["pending"] = self._settle_inflight
        counts.update({
            "algorithm": self.algorithm,
            "uptime_secs": round(time.time() - self.started_at, 1),
            "targets": self.config.targets,
            "explore_epsilon": self.config.explore_epsilon,
            "explore_direction": self.config.explore_direction,
            "explore_max_tier": self.config.explore_max_tier,
            "settle": settle if self.judge is not None else None,
            "store": getattr(self.service.store, "stats", None) if self.service is not None and self.service.store is not None else None,
        })
        return counts

    def health(self) -> Dict[str, Any]:
        info = self.config.describe()
        info.update({"status": "ok", "algorithm": self.algorithm, "requests": self._counts["requests"]})
        return info


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------


class _UpstreamError(Exception):
    """The backend could not be reached or answered 5xx; the target may be excluded and retried."""

    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: Tuple[str, int], gateway: RouterGateway) -> None:
        super().__init__(address, _Handler)
        self.gateway = gateway


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: GatewayServer

    def log_message(self, fmt: str, *args: Any) -> None:
        log.debug("%s %s", self.address_string(), fmt % args)

    # -- helpers ---------------------------------------------------------

    def _send_json(self, status: int, payload: Any, headers: Optional[Mapping[str, str]] = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str, kind: str = "router_gateway_error", headers: Optional[Mapping[str, str]] = None) -> None:
        # OpenAI error envelope, so client SDKs surface the message verbatim.
        self._send_json(status, {"error": {"message": message, "type": kind, "code": status}}, headers)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length > 0 else b""

    # -- GET -------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        gateway = self.server.gateway
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/health":
            self._send_json(200, gateway.health())
        elif parsed.path in ("/v1/models", "/models"):
            data = [{"id": t, "object": "model", "owned_by": "openjiuwen-router",
                     "backend": gateway.config.backends[t].describe()} for t in gateway.config.targets]
            self._send_json(200, {"object": "list", "data": data})
        elif parsed.path == "/router/decisions":
            limit = int((query.get("limit") or ["50"])[0])
            session = (query.get("session_id") or [None])[0]
            contains = (query.get("contains") or [None])[0]
            self._send_json(200, {"decisions": gateway.decisions(limit, session, contains)})
        elif parsed.path == "/router/stats":
            self._send_json(200, gateway.stats())
        else:
            self._error(404, "no such path: {0}".format(parsed.path), "not_found")

    # -- POST ------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in ("/v1/chat/completions", "/chat/completions"):
            self._error(404, "no such path: {0}".format(parsed.path), "not_found")
            return
        raw = self._read_body()
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError as exc:
            self._error(400, "request body is not JSON: {0}".format(exc), "invalid_request_error")
            return
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            self._error(400, "request needs a `messages` list", "invalid_request_error")
            return
        self._chat_completion(body)

    def _chat_completion(self, body: Dict[str, Any]) -> None:
        gateway = self.server.gateway
        config = gateway.config
        messages = body["messages"]
        dropped_names = config.filter_tools(body)
        tools_dropped = len(dropped_names)
        task_id = _task_id(messages, config.task_id_pattern)
        session_id = self.headers.get("X-Session-Id") or task_id or str(body.get("user") or DEFAULT_SESSION)
        agent_id = self.headers.get("X-Agent-Id") or DEFAULT_AGENT
        requested_model = str(body.get("model") or "")
        stream = bool(body.get("stream"))
        preview = _last_user_text(messages)[:200]
        search_text = "\n".join(_user_texts(messages))[-SEARCH_TEXT_LIMIT:]

        exclusions: List[str] = []
        attempts = config.max_attempts or len(config.targets)
        started = time.time()
        for attempt in range(1, attempts + 1):
            try:
                selection = gateway.route(messages, session_id, agent_id, exclusions)
            except Exception as exc:  # RouterError::NoTarget or a request the kernel rejects
                entry = self._entry(session_id, agent_id, requested_model, stream, preview, attempt, _search_text=search_text,
                                    task_id=task_id,
                                    error="no_target" if "NoTarget" in type(exc).__name__ or "no target" in str(exc).lower() else "route_error",
                                    detail=str(exc))
                gateway.record(entry)
                log.error("route failed session=%s attempt=%d: %s", session_id, attempt, exc)
                self._error(503, "router could not select a target: {0}".format(exc), "router_no_target")
                return

            # Exploration may swap the served target for an adjacent tier's;
            # the selection (and its route_id) is untouched, so feedback and
            # the store still match it to the query.
            tier = gateway.tier_of(selection)
            available = [t for t in config.targets if t not in exclusions]
            explored_tier, explored_model = gateway.explore(selection, available)
            served_model = explored_model or selection.selected_model_id
            tier_served = explored_tier or tier
            backend = config.backends[served_model]
            reasoning = _reasoning_fields(selection)
            entry = self._entry(session_id, agent_id, requested_model, stream, preview, attempt, _search_text=search_text,
                                task_id=task_id,
                                route_id=selection.route_id, selected_model_id=selection.selected_model_id,
                                served_model_id=served_model, reasoning=selection.reasoning,
                                tier=tier, tier_served=tier_served, explored=explored_model is not None,
                                tier_llm=reasoning.get("tier_llm"), bandit=reasoning.get("bandit"),
                                neighbors=reasoning.get("neighbors"), source=reasoning.get("source"), rule=reasoning.get("rule"),
                                backend=backend.name, backend_model=backend.model, backend_url=backend.base_url,
                                pretend_local=backend.pretend_local, exclusions=list(exclusions),
                                tools=len(body.get("tools") or []), tools_dropped=tools_dropped,
                                tools_dropped_names=dropped_names)
            headers = {
                "X-Router-Route-Id": str(selection.route_id or ""),
                "X-Router-Selected-Model": selection.selected_model_id,
                "X-Router-Served-Model": served_model,
                "X-Router-Backend": backend.name,
                "X-Router-Backend-Model": backend.model,
                "X-Router-Reasoning": _header_safe(selection.reasoning),
                "X-Router-Algorithm": gateway.algorithm,
                "X-Router-Attempt": str(attempt),
            }
            if explored_model is not None:
                headers["X-Router-Explored-Tier"] = str(explored_tier)
            call_started = time.time()
            captured = Captured()
            try:
                status = self._forward(backend, body, stream, headers, captured)
            except _UpstreamError as exc:
                latency = int((time.time() - call_started) * 1000)
                gateway.report(selection, "unavailable", latency, session_id, agent_id, served_model=served_model)
                entry.update({"upstream_status": exc.status, "latency_ms": latency, "error": "upstream", "detail": str(exc)})
                gateway.record(entry)
                log.warning("route_id=%s selected=%s served=%s backend=%s failed (%s); excluding and retrying",
                            selection.route_id, selection.selected_model_id, served_model, backend.name, exc)
                exclusions.append(served_model)
                if len(exclusions) >= len(config.targets) or attempt == attempts:
                    self._error(502, "all backends failed; last error from {0}: {1}".format(backend.name, exc),
                                "upstream_error", headers)
                    return
                continue

            latency = int((time.time() - call_started) * 1000)
            ok = 200 <= status < 300
            gateway.report(selection, "ok" if ok else "rejected", latency, session_id, agent_id, served_model=served_model)
            cost_billed = captured.cost
            # A pretend-local tier is free in production; its bill stays in cost_billed.
            cost = 0.0 if backend.pretend_local else cost_billed
            scored = False
            if ok:
                scored = gateway.score(selection, tier_served, messages, captured, body.get("tools"), cost, session_id, agent_id)
            entry.update({"upstream_status": status, "latency_ms": latency, "total_ms": int((time.time() - started) * 1000),
                          "usage": captured.usage, "cost_billed": cost_billed, "cost": cost,
                          "finish_reason": captured.finish_reason, "tool_call_count": len(captured.tool_calls),
                          "response_chars": len(captured.response_text or ""), "scored": scored,
                          "detail": captured.error_detail})
            gateway.record(entry)
            log.info("route_id=%s task=%s selected=%s served=%s%s backend=%s/%s status=%d latency_ms=%d cost=%s reasoning=%r",
                     selection.route_id, task_id, selection.selected_model_id, served_model,
                     " (explore)" if explored_model else "", backend.name, backend.model,
                     status, latency, cost_billed, selection.reasoning)
            return

    @staticmethod
    def _entry(session_id: str, agent_id: str, requested_model: str, stream: bool, preview: str, attempt: int, **extra: Any) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "ts": time.time(),
            "session_id": session_id,
            "agent_id": agent_id,
            "requested_model": requested_model,
            "stream": stream,
            "prompt_preview": preview,
            "attempt": attempt,
        }
        entry.update(extra)
        return entry  # keys starting with "_" stay in memory and out of the log

    # -- upstream --------------------------------------------------------

    def _forward(self, backend: Backend, body: Dict[str, Any], stream: bool, router_headers: Mapping[str, str],
                 captured: Optional["Captured"] = None) -> int:
        """Send the request to ``backend`` and relay the answer. Returns the upstream status.

        Raises ``_UpstreamError`` when the backend is unreachable or answers
        5xx *before any byte reached the client*, so the caller can exclude the
        target and try another one. Once relaying has started the response is
        committed and errors are logged, not retried.

        ``captured``, when given, is filled from the bytes relayed: the
        assistant text, tool calls and usage of the turn, for scoring. The
        bytes themselves go through untouched.
        """
        payload = dict(backend.extra_body)
        payload.update(body)
        payload["model"] = backend.model
        for field in backend.drop_fields:
            payload.pop(field, None)
        if backend.usage_include and "usage" not in payload:
            payload["usage"] = {"include": True}
        if backend.max_tokens_cap is not None:
            requested = payload.get("max_tokens")
            if not isinstance(requested, int) or requested > backend.max_tokens_cap:
                payload["max_tokens"] = backend.max_tokens_cap
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        _dump_request(backend, payload)

        headers = {"Content-Type": "application/json", "Content-Length": str(len(data)), "Accept": "text/event-stream" if stream else "application/json"}
        headers.update(backend.headers)
        key = backend.api_key
        if key:
            headers["Authorization"] = "Bearer {0}".format(key)
        elif self.server.gateway.config.forward_client_auth and self.headers.get("Authorization"):
            headers["Authorization"] = self.headers["Authorization"]

        conn = backend.open()
        try:
            try:
                conn.request("POST", backend.path("/chat/completions"), body=data, headers=headers)
                response = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise _UpstreamError("{0}: {1}".format(type(exc).__name__, exc))

            status = response.status
            if status >= 500 or status in _RETRY_STATUSES:
                # 5xx, and the 4xx that mean "not now" rather than "not this
                # request" (rate limit, timeout): the target is excluded for
                # this key and another one tried.
                detail = response.read(2048).decode("utf-8", errors="replace")
                raise _UpstreamError("HTTP {0}: {1}".format(status, detail.strip()[:300]), status)
            if status >= 400 and captured is not None:
                # Relayed as is, but the reason is worth having in the log.
                payload_bytes = response.read()
                captured.error_detail = payload_bytes.decode("utf-8", errors="replace").strip()[:300]
                self.send_response(status)
                for key_name, value in response.getheaders():
                    if key_name.lower() not in _HOP_BY_HOP:
                        self.send_header(key_name, value)
                for key_name, value in router_headers.items():
                    self.send_header(key_name, value)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
                return status

            self.send_response(status)
            for key_name, value in response.getheaders():
                if key_name.lower() in _HOP_BY_HOP:
                    continue
                self.send_header(key_name, value)
            for key_name, value in router_headers.items():
                self.send_header(key_name, value)

            content_type = (response.getheader("Content-Type") or "").lower()
            chunked = "chunked" in (response.getheader("Transfer-Encoding") or "").lower()
            if "text/event-stream" in content_type or chunked or response.getheader("Content-Length") is None:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # A chunked answer is either SSE (parsed event by event) or a
                # JSON completion without Content-Length (kept whole).
                is_sse = "text/event-stream" in content_type
                sse = _SseCapture(captured) if captured is not None and is_sse else None
                whole: List[bytes] = []
                try:
                    while True:
                        chunk = response.read1(65536) if hasattr(response, "read1") else response.read(65536)
                        if not chunk:
                            break
                        self._write_chunk(chunk)
                        if sse is not None:
                            sse.feed(chunk)
                        elif captured is not None:
                            whole.append(chunk)
                    self._write_chunk(b"")
                except (OSError, http.client.HTTPException) as exc:
                    log.warning("stream from %s interrupted: %s", backend.name, exc)
                if sse is not None:
                    sse.finish()
                elif captured is not None and status < 300 and whole:
                    captured.absorb_completion(b"".join(whole))
                return status

            payload_bytes = response.read()
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)
            if captured is not None and status < 300:
                captured.absorb_completion(payload_bytes)
            return status
        finally:
            conn.close()

    def _write_chunk(self, data: bytes) -> None:
        self.wfile.write("{0:x}\r\n".format(len(data)).encode("ascii") + data + b"\r\n")
        self.wfile.flush()


# ---------------------------------------------------------------------------
# Response capture (for scoring)
# ---------------------------------------------------------------------------


class Captured:
    """What one chat completion produced, gathered from the relayed bytes.

    ``response_text`` is None until a completion (or the final stream event)
    has been absorbed, so a turn whose body never parsed is not scored as an
    empty answer. ``cost`` is ``usage.cost`` when the backend reports it
    (OpenRouter does), else None — "unknown", which the bandit treats
    differently from 0.0.
    """

    def __init__(self) -> None:
        self.response_text: Optional[str] = None
        self.tool_calls: List[Dict[str, Any]] = []
        self.usage: Optional[Dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        self.error_detail: Optional[str] = None
        self._text: List[str] = []
        self._tool_calls: Dict[int, Dict[str, Any]] = {}

    @property
    def cost(self) -> Optional[float]:
        if not self.usage:
            return None
        value = self.usage.get("cost")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    def absorb_completion(self, payload: bytes) -> None:
        try:
            data = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if not isinstance(data, dict):
            return
        choices = data.get("choices") or []
        message = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
        self.response_text = _text_of(message.get("content")) or ""
        self.tool_calls = [c for c in (message.get("tool_calls") or []) if isinstance(c, dict)]
        self.finish_reason = choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None
        self._absorb_usage(data.get("usage"))

    def absorb_event(self, data: Dict[str, Any]) -> None:
        """One streamed chunk (already JSON-decoded)."""
        self._absorb_usage(data.get("usage"))
        for choice in data.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            text = _text_of(delta.get("content"))
            if text:
                self._text.append(text)
            for call in delta.get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                index = call.get("index", 0)
                slot = self._tool_calls.setdefault(int(index), {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                if call.get("id"):
                    slot["id"] = call["id"]
                function = call.get("function") or {}
                if function.get("name"):
                    slot["function"]["name"] += str(function["name"])
                if function.get("arguments"):
                    slot["function"]["arguments"] += str(function["arguments"])

    def finish_stream(self) -> None:
        self.response_text = "".join(self._text)
        self.tool_calls = [self._tool_calls[i] for i in sorted(self._tool_calls)]

    def _absorb_usage(self, usage: Any) -> None:
        if isinstance(usage, dict) and usage:
            self.usage = usage


class _SseCapture:
    """Splits a relayed SSE byte stream into events and feeds them to a Captured."""

    def __init__(self, captured: Captured) -> None:
        self.captured = captured
        self._buffer = b""

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            self._line(line.rstrip(b"\r"))

    def finish(self) -> None:
        if self._buffer:
            self._line(self._buffer.rstrip(b"\r"))
            self._buffer = b""
        self.captured.finish_stream()

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            data = json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return
        if isinstance(data, dict):
            self.captured.absorb_event(data)


# Agent frameworks append runtime context as extra user turns; the preview
# should show the prompt a person typed, so those are skipped.
_SCAFFOLD_PREFIXES = ("<system-reminder>", "<prompt-attachment", "<runtime")
SEARCH_TEXT_LIMIT = 8000


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _user_texts(messages: List[Dict[str, Any]]) -> List[str]:
    return [_text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]


def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    """The most recent user turn that is not framework scaffolding."""
    fallback = ""
    for text in reversed(_user_texts(messages)):
        if text.lstrip().startswith(_SCAFFOLD_PREFIXES):
            fallback = fallback or text
            continue
        return text
    return fallback


_DUMP_LOCK = threading.Lock()


def _dump_request(backend: "Backend", payload: Mapping[str, Any]) -> None:
    """Append the shape of a forwarded request to ``$ROUTER_DUMP_REQUESTS`` (no message text).

    For checking what actually reaches a backend after extra_body,
    drop_fields and the client's own fields are merged: which fields are
    present, the sampling/reasoning values and the tool names.
    """
    path = os.environ.get("ROUTER_DUMP_REQUESTS")
    if not path:
        return
    tools = []
    for tool in payload.get("tools") or []:
        if isinstance(tool, dict):
            function = tool.get("function")
            tools.append(str((function if isinstance(function, dict) else tool).get("name") or ""))
    record = {
        "ts": time.time(),
        "backend": backend.name,
        "model": payload.get("model"),
        "fields": sorted(payload),
        "messages": len(payload.get("messages") or []),
        "tools": tools,
    }
    for key in ("temperature", "top_p", "max_tokens", "max_completion_tokens", "reasoning",
                "reasoning_effort", "provider", "stream", "stream_options", "tool_choice"):
        if key in payload:
            record[key] = payload[key]
    with _DUMP_LOCK, open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _task_id(messages: List[Dict[str, Any]], pattern: Optional["re.Pattern[str]"]) -> Optional[str]:
    """The task a request belongs to, from the first match of ``pattern`` in any message text."""
    if pattern is None:
        return None
    for message in messages:
        if not isinstance(message, dict):
            continue
        match = pattern.search(_text_of(message.get("content")))
        if match:
            return match.group(1) if match.groups() else match.group(0)
    return None


def _reasoning_fields(selection: Any) -> Dict[str, str]:
    try:
        from openjiuwen.x_router import parse_reasoning
        return parse_reasoning(selection.reasoning)
    except (ValueError, AttributeError, ImportError):
        return {}


def _header_safe(value: str) -> str:
    return re.sub(r"[\r\n]+", " ", str(value))[:1000]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_server(profile_path: Path, host: Optional[str] = None, port: Optional[int] = None) -> GatewayServer:
    profile, config = load_profile(profile_path)
    if host:
        config.host = host
    if port:
        config.port = port
    gateway = RouterGateway(profile, config)
    return GatewayServer((config.host, config.port), gateway)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible gateway in front of the openjiuwen router.")
    parser.add_argument("--profile", default=os.environ.get("ROUTER_PROFILE", str(REPO / "configs" / "e2e_mock.toml")),
                        help="router profile (TOML) with a [gateway] table")
    parser.add_argument("--host", default=None, help="bind address (overrides profile / ROUTER_HOST)")
    parser.add_argument("--port", type=int, default=None, help="bind port (overrides profile / ROUTER_PORT)")
    parser.add_argument("--log-level", default=os.environ.get("ROUTER_LOG_LEVEL", "INFO"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    profile_path = Path(args.profile).expanduser().resolve()
    if not profile_path.is_file():
        print("router-gateway: profile not found: {0}".format(profile_path), file=sys.stderr)
        return 2

    try:
        server = build_server(profile_path, args.host, args.port)
    except ImportError as exc:
        print("router-gateway: {0}\n  the native extension is missing — run `maturin develop` in the router venv".format(exc), file=sys.stderr)
        return 2
    except (ValueError, KeyError) as exc:
        print("router-gateway: invalid profile {0}: {1}".format(profile_path, exc), file=sys.stderr)
        return 2
    except OSError as exc:
        print("router-gateway: cannot bind: {0}".format(exc), file=sys.stderr)
        return 2

    gateway = server.gateway
    print("router-gateway listening on http://{0}:{1}/v1  algorithm={2}  targets={3}".format(
        gateway.config.host, gateway.config.port, gateway.algorithm, ",".join(gateway.config.targets)), flush=True)
    for name, backend in gateway.config.backends.items():
        print("  target {0:<20} -> {1}  model={2}  key={3}".format(
            name, backend.base_url, backend.model,
            "env:{0} ({1})".format(backend.api_key_env, "set" if backend.api_key else "MISSING") if backend.api_key_env else "none"), flush=True)
    if gateway.config.decision_log:
        print("  decision log: {0}".format(gateway.config.decision_log), flush=True)
    # SIGTERM (what the start/stop scripts send) shuts down like Ctrl-C does,
    # so in-flight judge scores are filed before the process ends.
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        gateway.close()
        print("router-gateway stopped; final stats: {0}".format(json.dumps(gateway.stats())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
