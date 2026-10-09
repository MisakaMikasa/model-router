"""Adapt an isolated JiuwenSwarm home's config.yaml for AppWorld.

    python examples/appworld/patch_jw_config.py <JIUWENSWARM_HOME> --mcp-url http://127.0.0.1:8790/mcp

Run with the JiuwenSwarm virtual environment (it has ruamel.yaml), after
``jiuwenswarm-init`` and before the instance starts. Changes, all idempotent:

- registers the driver's MCP server (examples/appworld/bridge.py) as ``appworld``;
- sets the agent's iteration budget (AppWorld's 50 steps plus the final reply);
- turns the task loop off: AppWorld ends a task with supervisor.complete_task,
  and the loop's completion re-prompts would only add model calls;
- turns progressive tool disclosure off, so the MCP tool is offered directly;
- disables the general/browser subagents: the apps exist only behind
  execute_python, so delegating can only lose the task.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ruamel.yaml import YAML


def patch(config: dict, mcp_url: str, max_iterations: int) -> list:
    changes = []
    # Progressive tool disclosure (JiuwenSwarm 0.2.5+, on by default) exposes
    # only "direct" tools plus tool_search; MCP tools would have to be found
    # by search first. AppWorld's one tool must be offered directly.
    if config.get("progressive_tool_enabled") is not False:
        config["progressive_tool_enabled"] = False
        changes.append("progressive_tool_enabled=false")
    react = config.setdefault("react", {})
    for key, value in (("max_iterations", max_iterations), ("enable_task_loop", False)):
        if react.get(key) != value:
            react[key] = value
            changes.append("react.{0}={1}".format(key, value))
    subagents = react.setdefault("subagents", {})
    for name in ("general_agent", "browser_agent", "code_agent", "research_agent", "statusline-setup"):
        entry = subagents.setdefault(name, {})
        if entry.get("enabled") is not False:
            entry["enabled"] = False
            changes.append("react.subagents.{0}.enabled=false".format(name))
    mcp = config.setdefault("mcp", {})
    servers = mcp.get("servers") or []
    servers = [s for s in servers if not (isinstance(s, dict) and s.get("name") == "appworld")]
    servers.append({"name": "appworld", "enabled": True, "transport": "streamable-http", "url": mcp_url, "timeout_s": 300})
    mcp["servers"] = servers
    changes.append("mcp.servers.appworld={0}".format(mcp_url))
    return changes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("home")
    parser.add_argument("--mcp-url", required=True)
    parser.add_argument("--max-iterations", type=int, default=60)
    args = parser.parse_args()
    path = Path(args.home) / ".jiuwenswarm" / "config" / "config.yaml"
    if not path.is_file():
        print("config.yaml not found at {0}; run jiuwenswarm-init first".format(path), file=sys.stderr)
        return 1
    yaml = YAML()
    yaml.preserve_quotes = True
    config = yaml.load(path.read_text(encoding="utf-8"))
    changes = patch(config, args.mcp_url, args.max_iterations)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.dump(config, handle)
    print("patched {0}: {1}".format(path, ", ".join(changes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
