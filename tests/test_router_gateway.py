"""The OpenAI-compatible gateway around the router (examples/jiuwenswarm).

Starts the mock backend and the gateway in-process on free ports, then checks
the contract the E2E flow relies on: routing headers, streaming pass-through,
list-shaped content, failover to another target when a backend is down, and
the decision endpoints. Needs the native extension (`maturin develop`).
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import socket
import sys
import threading
from pathlib import Path

import pytest  # type: ignore[import-not-found]

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "examples" / "jiuwenswarm"))

import mock_backend  # noqa: E402
import router_gateway  # noqa: E402

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("openjiuwen._openjiuwen") is None,
    reason="run `maturin develop` to build the native extension",
)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def profile(mock_url: str, dead_url: str = None, log_path: Path = None) -> dict:
    local_url = dead_url or mock_url
    table = {
        "algorithm": "x-router-gateway-test",
        "state": {"backend": "memory", "ttl_secs": 60, "max_entries": 64},
        "targets": {"models": ["local", "cloud-fast", "cloud-deep", "cloud-reasoning"]},
        "x-router": {
            "local_capability_level": "MEDIUM",
            "local_model": "local",
            "tier_models": {"COMPLEX": "cloud-fast", "RESEARCH": "cloud-deep", "REASONING": "cloud-reasoning"},
            "classifier_model": {"enabled": False},
        },
        "gateway": {
            "backends": {
                "local": {"base_url": local_url, "model": "m-local"},
                "cloud-fast": {"base_url": mock_url, "model": "m-fast"},
                "cloud-deep": {"base_url": mock_url, "model": "m-deep"},
                "cloud-reasoning": {"base_url": mock_url, "model": "m-reasoning"},
            }
        },
    }
    if log_path:
        table["gateway"]["decision_log"] = str(log_path)
    return table


@pytest.fixture(scope="module")
def backend():
    server = mock_backend.serve("127.0.0.1", free_port(), name="t-mock")
    yield "http://127.0.0.1:{0}/v1".format(server.server_address[1])
    server.shutdown()


def start_gateway(table: dict) -> router_gateway.GatewayServer:
    config = router_gateway.GatewayConfig(table)
    config.port = free_port()
    server = router_gateway.GatewayServer((config.host, config.port), router_gateway.RouterGateway(table, config))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope="module")
def gateway(backend, tmp_path_factory):
    log_path = tmp_path_factory.mktemp("gw") / "decisions.jsonl"
    server = start_gateway(profile(backend, log_path=log_path))
    server.log_path = log_path  # type: ignore[attr-defined]
    yield server
    server.shutdown()


def call(server, body: dict, headers: dict = None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=30)
    conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json", **(headers or {})})
    response = conn.getresponse()
    raw = response.read()
    conn.close()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, raw


def get(server, path: str):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    conn.request("GET", path)
    response = conn.getresponse()
    payload = json.loads(response.read())
    conn.close()
    return response.status, payload


def test_health_lists_targets_and_backends(gateway):
    status, health = get(gateway, "/health")
    assert status == 200 and health["status"] == "ok"
    assert health["algorithm"] == "x-router-gateway-test"
    assert set(health["backends"]) == {"local", "cloud-fast", "cloud-deep", "cloud-reasoning"}


def test_simple_prompt_routes_local_with_headers(gateway):
    status, headers, raw = call(gateway, {"model": "anything", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert headers["x-router-selected-model"] == "local"
    assert headers["x-router-backend-model"] == "m-local"
    assert headers["x-router-route-id"]
    assert "rule=within_local_capability" in headers["x-router-reasoning"]
    body = json.loads(raw)
    assert body["choices"][0]["message"]["content"].startswith("[t-mock/m-local] hi")
    assert body["model"] == "m-local"  # the requested model name is replaced by the backend's


def test_reasoning_prompt_escalates_and_streams(gateway):
    body = {
        "model": "router", "stream": True, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Prove by induction that the sum of the first n odd numbers is n^2."}]}],
    }
    status, headers, raw = call(gateway, body)
    assert status == 200
    assert headers["x-router-selected-model"] == "cloud-reasoning"
    assert "text/event-stream" in headers["content-type"]
    lines = [line for line in raw.decode().splitlines() if line.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    assert text.startswith("[t-mock/m-reasoning]")
    assert any("usage" in c for c in chunks)


def test_decisions_endpoint_filters_by_nonce(gateway):
    nonce = "nonce-endpoint-test"
    call(gateway, {"messages": [{"role": "user", "content": "say " + nonce}]}, headers={"X-Session-Id": "s-42"})
    status, payload = get(gateway, "/router/decisions?contains=" + nonce)
    assert status == 200
    decisions = payload["decisions"]
    assert len(decisions) == 1
    entry = decisions[0]
    assert entry["session_id"] == "s-42"
    assert entry["selected_model_id"] == "local"
    assert entry["upstream_status"] == 200
    assert not any(k.startswith("_") for k in entry)
    logged = [json.loads(line) for line in gateway.log_path.read_text().splitlines()]
    assert any(e.get("route_id") == entry["route_id"] for e in logged)


def test_bad_request_is_an_openai_error(gateway):
    status, headers, raw = call(gateway, {"model": "x"})
    assert status == 400
    assert json.loads(raw)["error"]["type"] == "invalid_request_error"


def test_dead_backend_is_excluded_and_retried(backend):
    dead = "http://127.0.0.1:{0}/v1".format(free_port())
    server = start_gateway(profile(backend, dead_url=dead))
    try:
        status, headers, raw = call(server, {"messages": [{"role": "user", "content": "hi"}]})
        assert status == 200
        assert headers["x-router-attempt"] == "2"
        assert headers["x-router-selected-model"] != "local"
        _, stats = get(server, "/router/stats")
        assert stats["retries"] == 1 and stats["upstream_failed"] == 1
        # The failure was reported; the state now excludes `local` for this key.
        status, headers, _ = call(server, {"messages": [{"role": "user", "content": "hi"}]})
        assert headers["x-router-attempt"] == "1"
        assert headers["x-router-selected-model"] != "local"
    finally:
        server.shutdown()


def test_missing_backend_table_is_rejected(backend):
    table = profile(backend)
    del table["gateway"]["backends"]["cloud-deep"]
    with pytest.raises(ValueError, match="cloud-deep"):
        router_gateway.GatewayConfig(table)


def test_env_expansion(monkeypatch):
    monkeypatch.setenv("GW_TEST_URL", "http://example.invalid/v1")
    monkeypatch.delenv("GW_TEST_MISSING", raising=False)
    assert router_gateway.expand_env("${GW_TEST_URL}") == "http://example.invalid/v1"
    assert router_gateway.expand_env("${GW_TEST_MISSING:-fallback}") == "fallback"
    with pytest.raises(KeyError):
        router_gateway.expand_env("${GW_TEST_MISSING}")


# ---------------------------------------------------------------------------
# Bandit mode: judge + store behind the gateway, exploration, response capture
# ---------------------------------------------------------------------------

PROMPTS = [
    "hi",
    "Rename the variable `count` to `total` in this snippet: count = 0",
    "Give me a step-by-step plan to migrate this monolith to services, with a trade-off analysis of each cut.",
    "Compare Raft and Paxos for a five-node cluster, citing trade-offs from the literature.",
    "Prove by induction that the sum of the first n odd numbers is n^2.",
    "Summarise this paragraph in one sentence: The quick brown fox jumps over the lazy dog.",
]


class StubJudge:
    """Answers the rubric with a fixed score; counts what it was asked."""

    def __init__(self):
        self.requests = []

    def score(self, request):
        self.requests.append(request)
        return '{"task_progress": 0.6, "correctness": 0.4, "grounding": 0.2}'


def bandit_profile(mock_url: str, enabled: bool, epsilon: float = 0.0, log_path: Path = None) -> dict:
    table = profile(mock_url, log_path=log_path)
    table["algorithm"] = "x-router-gateway-bandit-test"
    table["state"] = {"backend": "x-router-bandit"}
    table["x-router"]["bandit"] = {
        "enabled": enabled, "min_neighbors": 5, "margin": 0.3, "lambda_c": 0.2, "cost_ref_usd": 0.005,
        "store": {"top_k": 10, "min_similarity": 0.5, "max_entries": 200},
    }
    table["gateway"]["explore_epsilon"] = epsilon
    table["gateway"]["explore_seed"] = 7
    table["gateway"]["task_id_pattern"] = r"pb-workspaces/[^/\s]+/(task_[A-Za-z0-9_-]+)"
    table["gateway"]["backends"]["local"]["pretend_local"] = True
    return table


def start_bandit_gateway(table: dict, judge) -> router_gateway.GatewayServer:
    config = router_gateway.GatewayConfig(table)
    config.port = free_port()
    server = router_gateway.GatewayServer((config.host, config.port), router_gateway.RouterGateway(table, config, judge=judge))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def read_log(path: Path, lines: int, timeout: float = 5.0) -> list:
    """The decision log is appended after the response is sent; poll for it."""
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            if len(entries) >= lines:
                return entries
        time.sleep(0.02)
    raise AssertionError("decision log did not reach {0} lines".format(lines))


def wait_settled(server, expected: int, timeout: float = 10.0) -> dict:
    import time
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, stats = get(server, "/router/stats")
        settle = stats["settle"]
        if settle["settled"] + settle["judge_failed"] >= expected and settle["pending"] == 0:
            return stats
        time.sleep(0.05)
    raise AssertionError("scoring did not settle: {0}".format(stats))


def test_collect_only_bandit_routes_like_static(backend):
    pytest.importorskip("numpy")
    static = start_gateway(profile(backend))
    judge = StubJudge()
    bandit = start_bandit_gateway(bandit_profile(backend, enabled=False), judge)
    try:
        static_models, bandit_models = [], []
        for prompt in PROMPTS:
            body = {"messages": [{"role": "user", "content": prompt}]}
            _, headers, _ = call(static, body)
            static_models.append(headers["x-router-selected-model"])
            _, headers, _ = call(bandit, body)
            bandit_models.append(headers["x-router-selected-model"])
            assert headers["x-router-served-model"] == headers["x-router-selected-model"]
        assert bandit_models == static_models
        stats = wait_settled(bandit, len(PROMPTS))
        assert stats["settle"]["settled"] == len(PROMPTS) and stats["settle"]["judge_failed"] == 0
        assert stats["store"]["closed"] == len(PROMPTS) and stats["store"]["unknown"] == 0
        assert stats["explored"] == 0
        assert len(judge.requests) == len(PROMPTS)
    finally:
        static.shutdown()
        bandit.shutdown()
        bandit.gateway.close()


def test_explore_serves_adjacent_tier_and_scores_it(backend, tmp_path):
    pytest.importorskip("numpy")
    from openjiuwen.x_router import ComplexityLevel
    log_path = tmp_path / "decisions.jsonl"
    judge = StubJudge()
    server = start_bandit_gateway(bandit_profile(backend, enabled=True, epsilon=1.0, log_path=log_path), judge)
    try:
        # COMPLEX has two neighbours with distinct models (MEDIUM -> local, RESEARCH -> cloud-deep).
        status, headers, _ = call(server, {"messages": [{"role": "user", "content": PROMPTS[2]}]})
        assert status == 200
        assert headers["x-router-selected-model"] == "cloud-fast"
        served = headers["x-router-served-model"]
        assert served in ("local", "cloud-deep") and served != "cloud-fast"
        explored_tier = headers["x-router-explored-tier"]
        assert abs(int(ComplexityLevel.parse(explored_tier)) - int(ComplexityLevel.COMPLEX)) == 1
        wait_settled(server, 1)
        entry = read_log(log_path, 1)[-1]
        assert entry["explored"] is True and entry["tier"] == "COMPLEX" and entry["tier_served"] == explored_tier
        assert entry["served_model_id"] == served and entry["backend"] == served
        # The observation was filed under the tier actually served, not the classifier's.
        store = server.gateway.service.store
        assert len(store._records) == 1
        assert list(store._records[0].observations) == [explored_tier]
        # SIMPLE's only neighbour with a different model is none (MEDIUM is local too): no exploration.
        status, headers, _ = call(server, {"messages": [{"role": "user", "content": "hi"}]})
        assert headers["x-router-served-model"] == "local" and "x-router-explored-tier" not in headers
    finally:
        server.shutdown()
        server.gateway.close()


def test_pretend_local_zeroes_reported_cost_but_keeps_bill(backend, tmp_path):
    pytest.importorskip("numpy")
    log_path = tmp_path / "decisions.jsonl"
    server = start_bandit_gateway(bandit_profile(backend, enabled=False, log_path=log_path), StubJudge())
    try:
        call(server, {"messages": [{"role": "user", "content": "hi"}]})                       # local, pretend_local
        call(server, {"messages": [{"role": "user", "content": PROMPTS[4]}], "stream": True,
                      "stream_options": {"include_usage": True}})                            # cloud-reasoning, streamed
        wait_settled(server, 2)
        local, cloud = read_log(log_path, 2)
        assert local["pretend_local"] is True and local["cost"] == 0.0 and local["cost_billed"] > 0
        assert cloud["pretend_local"] is False and cloud["cost"] == cloud["cost_billed"] > 0
        for entry in (local, cloud):
            assert entry["usage"]["total_tokens"] > 0 and entry["response_chars"] > 0 and entry["scored"] is True
        store = server.gateway.service.store
        costs = {list(r.observations)[0]: list(r.observations.values())[0]["cost_usd"] for r in store._records}
        assert costs["SIMPLE"] == 0.0 and costs["REASONING"] > 0
    finally:
        server.shutdown()
        server.gateway.close()


def test_task_id_from_system_prompt_becomes_session(backend, tmp_path):
    pytest.importorskip("numpy")
    log_path = tmp_path / "decisions.jsonl"
    server = start_bandit_gateway(bandit_profile(backend, enabled=False, log_path=log_path), StubJudge())
    try:
        body = {"messages": [
            {"role": "system", "content": "Working directory: /home/u/rt/pb-workspaces/run-1/task_calendar\nBe helpful."},
            {"role": "user", "content": "hi"},
        ]}
        call(server, body)
        entry = read_log(log_path, 1)[-1]
        assert entry["task_id"] == "task_calendar" and entry["session_id"] == "task_calendar"
        call(server, {"messages": [{"role": "user", "content": "hi"}]})
        entry = read_log(log_path, 2)[-1]
        assert entry["task_id"] is None and entry["session_id"] == router_gateway.DEFAULT_SESSION
    finally:
        server.shutdown()
        server.gateway.close()


def test_sse_capture_reassembles_tool_calls_and_usage():
    captured = router_gateway.Captured()
    sse = router_gateway._SseCapture(captured)
    events = [
        {"choices": [{"delta": {"content": "Let me "}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "check."}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"a.txt\"}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.00042}},
    ]
    raw = "".join("data: {0}\n\n".format(json.dumps(e)) for e in events) + "data: [DONE]\n\n"
    # Feed in awkward pieces so line splitting across chunks is exercised.
    data = raw.encode()
    for i in range(0, len(data), 7):
        sse.feed(data[i:i + 7])
    sse.finish()
    assert captured.response_text == "Let me check."
    assert captured.tool_calls == [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]
    assert captured.finish_reason == "tool_calls"
    assert captured.cost == 0.00042 and captured.usage["total_tokens"] == 15

    plain = router_gateway.Captured()
    plain.absorb_completion(json.dumps({"choices": [{"message": {"content": [{"type": "text", "text": "ok"}]}, "finish_reason": "stop"}],
                                        "usage": {"total_tokens": 3}}).encode())
    assert plain.response_text == "ok" and plain.cost is None and plain.finish_reason == "stop"


def test_drop_tools_strips_before_forwarding(backend, tmp_path):
    log_path = tmp_path / "decisions.jsonl"
    table = profile(backend, log_path=log_path)
    table["gateway"]["drop_tools"] = ["ask_user"]
    table["gateway"]["drop_tool_prefixes"] = ["cron"]
    server = start_gateway(table)
    try:
        tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("read_file", "ask_user", "cron_add", "cron_list")]
        nonce = "nonce-drop-tools"
        status, headers, raw = call(server, {"messages": [{"role": "user", "content": nonce}], "tools": tools})
        assert status == 200
        mock_port = int(backend.rsplit(":", 1)[1].split("/")[0])
        conn = http.client.HTTPConnection("127.0.0.1", mock_port, timeout=10)
        conn.request("GET", "/requests")
        seen = [r for r in json.loads(conn.getresponse().read())["requests"] if nonce in r["preview"]]
        conn.close()
        assert seen and seen[-1]["tools"] == 1  # only read_file reached the backend
        entry = read_log(log_path, 1)[-1]
        assert entry["tools"] == 1 and entry["tools_dropped"] == 3
    finally:
        server.shutdown()


def test_backend_extra_body_and_max_tokens_cap(backend):
    table = profile(backend)
    table["gateway"]["backends"]["local"].update({"extra_body": {"provider": {"order": ["X"]}, "model": "ignored"}, "max_tokens_cap": 100})
    server = start_gateway(table)
    try:
        mock_port = int(backend.rsplit(":", 1)[1].split("/")[0])
        for asked, expect in ((5000, 100), (50, 50), (None, 100)):
            nonce = "nonce-cap-{0}".format(asked)
            body = {"messages": [{"role": "user", "content": nonce}]}
            if asked is not None:
                body["max_tokens"] = asked
            status, headers, _ = call(server, body)
            assert status == 200 and headers["x-router-served-model"] == "local"
        conn = http.client.HTTPConnection("127.0.0.1", mock_port, timeout=10)
        conn.request("GET", "/requests")
        seen = {r["preview"]: r for r in json.loads(conn.getresponse().read())["requests"] if "nonce-cap" in r["preview"]}
        conn.close()
        assert seen["nonce-cap-5000"]["max_tokens"] == 100
        assert seen["nonce-cap-50"]["max_tokens"] == 50
        assert seen["nonce-cap-None"]["max_tokens"] == 100
        assert seen["nonce-cap-50"]["provider"] == {"order": ["X"]}
        assert seen["nonce-cap-50"]["model"] == "m-local"  # extra_body never overrides the backend's model
    finally:
        server.shutdown()


def test_keep_tools_allowlist_drops_everything_else(backend, tmp_path):
    log_path = tmp_path / "decisions.jsonl"
    table = profile(backend, log_path=log_path)
    table["gateway"]["keep_tools"] = ["mcp_appworld_execute_python"]
    server = start_gateway(table)
    try:
        names = ("read_file", "bash", "mcp_appworld_execute_python", "todo_write")
        tools = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]
        nonce = "nonce-keep-tools"
        status, _, _ = call(server, {"messages": [{"role": "user", "content": nonce}], "tools": tools})
        assert status == 200
        mock_port = int(backend.rsplit(":", 1)[1].split("/")[0])
        conn = http.client.HTTPConnection("127.0.0.1", mock_port, timeout=10)
        conn.request("GET", "/requests")
        seen = [r for r in json.loads(conn.getresponse().read())["requests"] if nonce in r["preview"]]
        conn.close()
        assert seen and seen[-1]["tools"] == 1
        entry = read_log(log_path, 1)[-1]
        assert entry["tools"] == 1 and entry["tools_dropped"] == 3
    finally:
        server.shutdown()


def test_backend_drop_fields_removes_request_fields(backend):
    table = profile(backend)
    table["gateway"]["backends"]["local"]["drop_fields"] = ["temperature"]
    server = start_gateway(table)
    try:
        mock_port = int(backend.rsplit(":", 1)[1].split("/")[0])
        body = {"messages": [{"role": "user", "content": "nonce-drop-temp"}], "temperature": 0.7}
        status, headers, _ = call(server, body)
        assert status == 200 and headers["x-router-served-model"] == "local"
        conn = http.client.HTTPConnection("127.0.0.1", mock_port, timeout=10)
        conn.request("GET", "/requests")
        seen = [r for r in json.loads(conn.getresponse().read())["requests"] if r["preview"] == "nonce-drop-temp"]
        conn.close()
        assert seen and seen[-1]["temperature"] is None
    finally:
        server.shutdown()


def test_rate_limited_backend_is_excluded_and_retried(backend, tmp_path):
    """A 429 from the served target is a backend condition: exclude it, route again."""
    import http.server
    import socketserver

    class _RateLimited(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b'{"error":{"message":"rate-limited upstream","code":429}}'
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    limited = socketserver.ThreadingTCPServer(("127.0.0.1", free_port()), _RateLimited)
    threading.Thread(target=limited.serve_forever, daemon=True).start()
    log_path = tmp_path / "decisions.jsonl"
    table = profile(backend, dead_url="http://127.0.0.1:{0}/v1".format(limited.server_address[1]), log_path=log_path)
    server = start_gateway(table)
    try:
        status, headers, _ = call(server, {"messages": [{"role": "user", "content": "hi"}]})
        assert status == 200
        assert headers["x-router-attempt"] == "2" and headers["x-router-served-model"] != "local"
        entries = read_log(log_path, 2)
        assert entries[0]["upstream_status"] == 429 and entries[0]["error"] == "upstream"
        assert "rate-limited" in entries[0]["detail"]
    finally:
        server.shutdown()
        limited.shutdown()


@pytest.mark.parametrize("direction, allowed", [("down", {"local"}), ("up", {"cloud-deep"}), ("both", {"local", "cloud-deep"})])
def test_explore_direction_limits_the_neighbour_tiers(backend, direction, allowed):
    """COMPLEX's neighbours are MEDIUM (-> local) and RESEARCH (-> cloud-deep); the direction picks which may be explored."""
    pytest.importorskip("numpy")
    table = bandit_profile(backend, enabled=False, epsilon=1.0)
    table["gateway"]["explore_direction"] = direction
    server = start_bandit_gateway(table, StubJudge())
    try:
        served = set()
        for _ in range(8):
            _, headers, _ = call(server, {"messages": [{"role": "user", "content": PROMPTS[2]}]})
            assert headers["x-router-selected-model"] == "cloud-fast"
            served.add(headers["x-router-served-model"])
        assert served <= allowed and served  # explored every time, only within the allowed direction
        _, health = get(server, "/health")
        assert health["explore_direction"] == direction
    finally:
        server.shutdown()
        server.gateway.close()


def test_explore_max_tier_caps_upward_exploration(backend):
    """With the ceiling at RESEARCH, a RESEARCH prompt (neighbours COMPLEX / REASONING) only ever explores down."""
    pytest.importorskip("numpy")
    table = bandit_profile(backend, enabled=False, epsilon=1.0)
    table["gateway"]["explore_max_tier"] = "RESEARCH"
    server = start_bandit_gateway(table, StubJudge())
    try:
        served = set()
        for _ in range(8):
            _, headers, _ = call(server, {"messages": [{"role": "user", "content": "Survey the literature on quantum entanglement and decoherence in superconducting qubits."}]})
            assert headers["x-router-selected-model"] == "cloud-deep"
            served.add(headers["x-router-served-model"])
        assert served == {"cloud-fast"}
        _, health = get(server, "/health")
        assert health["explore_max_tier"] == "RESEARCH"
    finally:
        server.shutdown()
        server.gateway.close()
