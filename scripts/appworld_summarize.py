#!/usr/bin/env python3
"""Score / cost / tier tables for AppWorld runs (scripts/appworld_exp.sh).

    python scripts/appworld_summarize.py .e2e/aw/S-test_normal-rep1-<ts> [more run dirs ...]

Reads ``results.jsonl`` (the driver's per-task grades) and
``router_decisions.jsonl`` (the gateway's per-call log). Three costs:

- billed: what OpenRouter charged, including the simulated-local SIMPLE tier;
- real: billed with the SIMPLE tier at 0 (it runs on-device in production);
- benchmarked: tokens priced at the EdgeTRL pool-2 frozen table
  (deployment_model_prices, SIMPLE at 0), the basis of the EdgeTRL AppWorld
  reports, so the numbers compare across the two stacks.

Several run dirs print one comparison table followed by each run's details.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

TIERS = ["SIMPLE", "MEDIUM", "COMPLEX", "RESEARCH", "REASONING"]
# EdgeTRL pool-2 deployment_model_prices (USD per million tokens), 2026-10-04.
FROZEN_PRICES = {
    "qwen/qwen3.8-27b": (0.0, 0.0),
    "openai/gpt-6-luna": (0.1, 0.5),
    "deepseek/deepseek-v4.1-flash": (0.3, 1.2),
    "z-ai/glm-5.3": (1.4, 4.4),
    "openai/gpt-6.1-sol": (2.0, 10.0),
}


def _num(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def benchmarked(decision: Dict[str, Any]) -> float:
    usage = decision.get("usage") or {}
    price_in, price_out = FROZEN_PRICES.get(str(decision.get("backend_model") or ""), (0.0, 0.0))
    return (_num(usage.get("prompt_tokens")) * price_in + _num(usage.get("completion_tokens")) * price_out) / 1e6


def summarise(run_dir: Path) -> Dict[str, Any]:
    results = _jsonl(run_dir / "results.jsonl")
    decisions = _jsonl(run_dir / "router_decisions.jsonl")
    meta = {}
    meta_path = run_dir / "run_meta.txt"
    if meta_path.exists():
        for token in meta_path.read_text().split():
            if "=" in token:
                key, _, value = token.partition("=")
                meta[key] = value
    served = [d for d in decisions if d.get("served_model_id")]
    by_task = defaultdict(list)
    for d in served:
        by_task[d.get("task_id") or "?"].append(d)

    passed = [r for r in results if r.get("success")]
    by_difficulty: Dict[Any, List[bool]] = defaultdict(list)
    scenarios: Dict[str, List[bool]] = defaultdict(list)
    for r in results:
        by_difficulty[r.get("difficulty")].append(bool(r.get("success")))
        scenarios[r["task_id"].split("_")[0]].append(bool(r.get("success")))

    tier_rows = {}
    for tier in TIERS:
        calls = [d for d in served if d.get("tier_served") == tier]
        tier_rows[tier] = {
            "calls": len(calls),
            "billed": sum(_num(d.get("cost_billed")) for d in calls),
            "real": sum(_num(d.get("cost")) for d in calls),
            "benchmarked": sum(benchmarked(d) for d in calls),
            "models": Counter(d.get("backend_model") for d in calls),
        }
    tasks_rows = []
    for r in results:
        calls = by_task.get(r["task_id"], [])
        tasks_rows.append({
            "task_id": r["task_id"], "difficulty": r.get("difficulty"), "success": r.get("success"),
            "stop": r.get("stop_reason"), "steps": r.get("steps"), "calls": len(calls),
            "wall_s": r.get("wall_s"), "billed": sum(_num(d.get("cost_billed")) for d in calls),
            "benchmarked": sum(benchmarked(d) for d in calls),
            "tiers": " ".join((d.get("tier_served") or "?")[:2] for d in calls),
            "other_tools": {k: v for k, v in (r.get("tool_calls") or {}).items() if not k.endswith("execute_python")},
        })
    return {
        "run_dir": str(run_dir), "meta": meta, "tasks": len(results), "passed": len(passed),
        "by_difficulty": {k: (sum(v), len(v)) for k, v in sorted(by_difficulty.items(), key=lambda kv: str(kv[0]))},
        "scenarios": (sum(1 for v in scenarios.values() if all(v)), len(scenarios)),
        "stop_reasons": Counter(r.get("stop_reason") for r in results),
        "driver_errors": sum(1 for r in results if r.get("error")),
        "calls": len(served), "calls_attributed": sum(1 for d in served if d.get("task_id")),
        "upstream_errors": sum(1 for d in decisions if d.get("error")),
        "explored": sum(1 for d in served if d.get("explored")),
        "overrides": sum(1 for d in served if d.get("bandit") == "override"),
        "billed": sum(_num(d.get("cost_billed")) for d in served),
        "real": sum(_num(d.get("cost")) for d in served),
        "benchmarked": sum(benchmarked(d) for d in served),
        "finish": Counter(d.get("finish_reason") for d in served),
        "tiers": tier_rows, "task_rows": tasks_rows,
    }


def pct(n: int, d: int) -> str:
    return "{0}/{1} ({2:.1f}%)".format(n, d, 100.0 * n / d) if d else "0/0"


def render(s: Dict[str, Any]) -> str:
    out = ["## {0}".format(Path(s["run_dir"]).name), ""]
    out.append("mode={0} profile={1} dataset={2} commit={3}".format(
        s["meta"].get("mode"), s["meta"].get("profile"), s["meta"].get("dataset"), s["meta"].get("router_commit", "")[:7]))
    out += ["", "| | |", "|---|---:|",
            "| Tasks passed | **{0}** |".format(pct(s["passed"], s["tasks"])),
            "| Scenarios fully passed | {0} |".format(pct(*s["scenarios"]))]
    for difficulty, (n, d) in s["by_difficulty"].items():
        out.append("| Difficulty {0} | {1} |".format(difficulty, pct(n, d)))
    tasks = max(s["tasks"], 1)
    out += ["", "| Cost | Total | Per task | Per success |", "|---|---:|---:|---:|"]
    for label, key in (("Benchmarked (pool-2 frozen prices)", "benchmarked"), ("Billed (OpenRouter)", "billed"), ("Real (SIMPLE = 0)", "real")):
        per_success = s[key] / s["passed"] if s["passed"] else 0.0
        out.append("| {0} | ${1:.4f} | ${2:.5f} | ${3:.5f} |".format(label, s[key], s[key] / tasks, per_success))
    out += ["", "{0} model calls ({1:.2f} per task), {2} attributed to a task; {3} explored, {4} bandit overrides, {5} upstream errors.".format(
        s["calls"], s["calls"] / tasks, s["calls_attributed"], s["explored"], s["overrides"], s["upstream_errors"])]
    out += ["", "| Tier | Calls | Share | Benchmarked | Billed | Models |", "|---|---:|---:|---:|---:|---|"]
    for tier in TIERS:
        row = s["tiers"][tier]
        share = 100.0 * row["calls"] / s["calls"] if s["calls"] else 0.0
        models = ", ".join("{0} {1}".format(m, c) for m, c in row["models"].most_common())
        out.append("| {0} | {1} | {2:.1f}% | ${3:.4f} | ${4:.4f} | {5} |".format(tier, row["calls"], share, row["benchmarked"], row["billed"], models))
    out += ["", "Stop reasons: " + ", ".join("{0} {1}".format(k, v) for k, v in s["stop_reasons"].most_common()),
            "Finish reasons: " + ", ".join("{0} {1}".format(k, v) for k, v in s["finish"].most_common()),
            "Driver errors: {0}".format(s["driver_errors"])]
    out += ["", "| Task | Diff | Pass | Stop | Steps | Calls | Wall s | Benchmarked | Tiers |", "|---|---:|:---:|---|---:|---:|---:|---:|---|"]
    for r in s["task_rows"]:
        out.append("| {0} | {1} | {2} | {3} | {4} | {5} | {6} | ${7:.4f} | {8} |".format(
            r["task_id"], r["difficulty"], "✓" if r["success"] else "✗", r["stop"], r["steps"], r["calls"],
            r["wall_s"], r["benchmarked"], r["tiers"]))
    return "\n".join(out) + "\n"


def main(argv: List[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    runs = [summarise(Path(a)) for a in argv]
    if len(runs) > 1:
        print("| Run | Passed | Benchmarked | Billed | Real | Calls/task |")
        print("|---|---:|---:|---:|---:|---:|")
        for s in runs:
            tasks = max(s["tasks"], 1)
            print("| {0} | {1} | ${2:.2f} | ${3:.2f} | ${4:.2f} | {5:.1f} |".format(
                Path(s["run_dir"]).name, pct(s["passed"], s["tasks"]), s["benchmarked"], s["billed"], s["real"], s["calls"] / tasks))
        print()
    for s in runs:
        print(render(s))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
