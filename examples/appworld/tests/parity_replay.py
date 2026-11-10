"""CPU-only integration replay: real AppWorld, MCP, JiuwenSwarm, fake model.

Run using the AppWorld environment from the clean AppWorld root. The dedicated
services must be stopped. No cloud requests or GPU backend are used.
"""
from __future__ import annotations

import difflib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import unquote

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO / ".e2e/aw-edgetrl" / ("parity-replay-" + time.strftime("%Y%m%d-%H%M%S"))
WRAPPER = REPO / "scripts/appworld_edgetrl.sh"
sys.path.insert(0, str(REPO / "examples/appworld"))
from edgetrl_training.trace import write_json


class Handler(BaseHTTPRequestHandler):
    requests: list = []
    ids: dict = {}

    def log_message(self, *args):
        pass

    def do_GET(self):
        sid = unquote(self.path.rsplit("/", 1)[-1])
        payload = {"session_id": sid, "model_call_ids": self.ids.get(sid, []),
                   "pending": True, "finalized": False}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        call_id = self.headers.get("X-EdgeTRL-Call-Id")
        sid = self.headers.get("X-Session-Id")
        if call_id and self.headers.get("X-Turn-Type") == "main":
            self.ids.setdefault(sid, []).append(call_id)
        count = len(self.requests)
        tools = []
        content = None
        if count == 1:
            codes = ['print("parity first")', 'print("parity second")']
        elif count == 2:
            codes = ['apis.supervisor.complete_task(status="fail")']
        else:
            codes, content = [], "Finished."
        for index, code in enumerate(codes):
            tools.append({"id": f"call-{count}-{index}", "type": "function",
                          "function": {"name": "mcp_appworld_execute_python", "arguments": json.dumps({"code": code})}})
        message = {"role": "assistant", "content": content}
        if tools:
            message["tool_calls"] = tools
        finish = "tool_calls" if tools else "stop"
        self.send_response(200)
        if body.get("stream"):
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = dict(message)
            if tools:
                delta["tool_calls"] = [{"index": i, **tool} for i, tool in enumerate(tools)]
            for update, reason in ((delta, None), ({}, finish)):
                chunk = {"id": f"replay-{count}", "object": "chat.completion.chunk", "created": 1,
                         "model": "router", "choices": [{"index": 0, "delta": update, "finish_reason": reason}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"id": f"replay-{count}", "object": "chat.completion", "created": 1,
                "model": "router", "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode())


def normalize(value, label):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
    # Workspace/run tags are deliberately unique for fresh agent sessions.
    text = text.replace(f"parity-{label}", "parity-RUN")
    # JiuwenSwarm injects its wall-clock timestamp and a session-derived memory
    # directory. These vary between fresh sessions independently of observers.
    text = re.sub(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}", "RUNTIME_TIMESTAMP", text)
    return re.sub(r"(coding_memory/[A-Za-z0-9_]+-)[0-9a-f]{12}", r"\1SESSION_HASH", text)


def main():
    from appworld import load_task_ids
    for port in (37711, 8790, 29001):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} occupied; stop dedicated services before replay")
    ROOT.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 37711), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    records = {}
    bodies = {}
    try:
        for label, flags in (("off", []), ("on", ["--edgetrl"])):
            Handler.requests = []
            Handler.ids = {}
            target = ROOT / f"parity-{label}"
            if target.exists():
                raise RuntimeError(f"Replay output exists: {target}; choose a fresh artifact directory")
            with (ROOT / f"{label}.log").open("w") as log:
                process = subprocess.Popen(["bash", str(WRAPPER), "run", "--task-ids", load_task_ids("train")[0],
                    "--run-dir", str(target), "--run-label", f"parity-{label}", *flags], stdout=log, stderr=subprocess.STDOUT)
                try:
                    for _ in range(100):
                        with socket.socket() as sock:
                            if sock.connect_ex(("127.0.0.1", 8790)) == 0:
                                break
                        time.sleep(.2)
                    subprocess.run(["bash", str(WRAPPER), "start-agent"], check=True, timeout=120)
                    status = process.wait(timeout=180)
                    if status:
                        raise RuntimeError(f"Driver returned {status}; inspect {ROOT / (label + '.log')}")
                finally:
                    subprocess.run(["bash", str(WRAPPER), "stop-agent"], timeout=60)
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
            records[label] = json.loads((target / "results.jsonl").read_text().splitlines()[-1])
            bodies[label] = Handler.requests.copy()
            write_json(ROOT / f"{label}-requests.json", bodies[label])
        equal_bodies = normalize(bodies["off"], "off") == normalize(bodies["on"], "on")
        fields = ("success", "completed", "stop_reason", "steps", "continuations", "tool_calls", "final_text")
        equal_results = all(records["off"][key] == records["on"][key] for key in fields)
        report = {"same_requests": equal_bodies, "same_results": equal_results,
                  "model_requests": {key: len(value) for key, value in bodies.items()},
                  "results": records}
        write_json(ROOT / "report.json", report)
        if not equal_bodies:
            (ROOT / "request-diff.txt").write_text("\n".join(difflib.unified_diff(
                normalize(bodies["off"], "off").splitlines(), normalize(bodies["on"], "on").splitlines())))
        if not equal_bodies or not equal_results or not records["on"]["edgetrl"]["ok"]:
            raise SystemExit(f"Parity failed; inspect {ROOT}")
        print("Parity passed:", ROOT / "report.json")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
