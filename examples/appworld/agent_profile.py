"""Render AppWorld's official ReAct examples for JiuwenSwarm's native tool API.

This module deliberately has no JiuwenSwarm dependency: the AppWorld driver
writes a per-conversation profile which the isolated agent reads before invoke.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

TOOL_NAME = "mcp_appworld_execute_python"
SYSTEM_PROMPT = (
    "You are an AppWorld assistant solving the supervisor's task using a persistent "
    "Python REPL. Follow the AppWorld instructions and worked example below. "
    "To execute code, call mcp_appworld_execute_python with one small Python chunk "
    "in its code argument. Use native tool calls, not Markdown code blocks as your "
    "answer. Read the tool output before choosing the next action. "
    "The worked example is historical demonstration only: its task completion, "
    "credentials and variables do not apply to the actual task. "
    "Finish the actual task by executing apis.supervisor.complete_task."
)


def appworld_system_prompt() -> str:
    path = os.environ.get("AW_APPWORLD_PROMPT_ADDENDUM_FILE")
    if not path:
        return SYSTEM_PROMPT
    addendum = Path(path).read_text(encoding="utf-8").strip()
    if not addendum:
        raise ValueError("AppWorld prompt addendum is empty")
    return f"{SYSTEM_PROMPT}\n\n{addendum}"


def profile_path(root: str | Path, conversation_id: str) -> Path:
    key = hashlib.sha256(conversation_id.encode()).hexdigest()
    return Path(root) / key / "agent_profile.json"


def render_profile(task, appworld_root: str | Path) -> dict:
    from jinja2 import Template

    source = Path(appworld_root) / "experiments/prompts/react_code_agent/instructions.txt"
    template = source.read_text(encoding="utf-8")
    rendered = Template(template).render(
        main_user=task.supervisor,
        instruction=task.instruction,
        app_descriptions=json.dumps([
            {"name": name, "description": description}
            for name, description in task.app_descriptions.items()
        ], indent=1),
    )
    parts = re.split(r"(?m)^(USER|ASSISTANT):\s*\n", rendered)
    if parts[0].strip() or len(parts) < 5:
        raise ValueError("Unexpected official AppWorld prompt format")
    messages = []
    pending_call = None
    example_count = 0
    for role, content in zip(parts[1::2], parts[2::2]):
        content = content.strip()
        if role == "ASSISTANT":
            blocks = list(re.finditer(r"```python\s*\n(.*?)```", content, re.S))
            if len(blocks) != 1 or pending_call is not None:
                raise ValueError("Each AppWorld example must contain one paired Python action")
            block = blocks[0]
            example_count += 1
            pending_call = f"aw_example_{example_count:02d}"
            messages.append({
                "role": "assistant",
                "content": (content[:block.start()] + content[block.end():]).strip(),
                "tool_calls": [{"id": pending_call, "type": "function", "function": {
                    "name": TOOL_NAME,
                    "arguments": json.dumps({"code": block.group(1).strip()}),
                }}],
            })
        elif pending_call is not None:
            if not content.startswith("Output:"):
                raise ValueError("Expected AppWorld example execution output")
            output = content.removeprefix("Output:").strip()
            if output.startswith("```\n") and output.endswith("```"):
                output = output[4:-3].strip()
            messages.append({"role": "tool", "tool_call_id": pending_call, "content": output})
            pending_call = None
        else:
            # The execution transport changes; all task/domain instructions and
            # example code stay those of the old official AppWorld pipeline.
            content = content.replace(
                "- Make sure to end code blocks with ``` followed by a newline(\\n).",
                "- Execute each Python chunk using mcp_appworld_execute_python's code argument.",
            )
            messages.append({"role": "user", "content": content})
    if pending_call is not None or messages[-1]["role"] != "user":
        raise ValueError("Incomplete AppWorld prompt")
    return {
        "profile": "appworld_native", "source": str(source),
        "source_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "system_prompt": appworld_system_prompt(), "prefix": messages[:-1],
        "query": messages[-1]["content"], "example_count": example_count,
    }


def write_profile(task, appworld_root, root, conversation_id, output_path) -> dict:
    profile = render_profile(task, appworld_root)
    profile["conversation_id"] = conversation_id
    payload = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
    # Save both the shared handoff and a permanent copy beside task events.
    for path in (Path(output_path), profile_path(root, conversation_id)):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    return profile
