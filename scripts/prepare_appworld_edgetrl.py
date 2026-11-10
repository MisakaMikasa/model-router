#!/usr/bin/env python3
"""Prepare an isolated JiuwenSwarm home and static EdgeTRL pool-2 instance.

Run through appworld_edgetrl.sh using the pinned JiuwenSwarm environment.
Does not start services, invoke models, or enable training.
"""

from __future__ import annotations

from pathlib import Path
import json
import shutil
import sys

from ruamel.yaml import YAML

import _e2e_common as common
import start_jiuwenswarm

sys.path.insert(0, str(common.REPO / "examples" / "appworld"))
from patch_jw_config import patch


def main():
    config = common.Config()
    instance = Path(config.require("EDGETRL_INSTANCE"))
    backend = Path(config.require("EDGETRL_REPO"))
    target = instance / "conf" / "config.yaml"
    if not target.exists():
        yaml = YAML()
        template = backend / "examples" / "appworld_pool2" / "grpo_instance_config.yaml"
        settings = yaml.load(template.read_text())
        old_instance = "/home/r50058044/EdgeTRL_pool2_grpo_inst"

        def relocate(value):
            if isinstance(value, str):
                return value.replace(old_instance, str(instance))
            if isinstance(value, dict):
                for key in value:
                    value[key] = relocate(value[key])
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    value[index] = relocate(item)
            return value

        relocate(settings)
        for section, port, nccl in (
            ("inference", 37710, 37733),
            ("judge", 37712, 37734),
            ("router", 37713, 37735),
        ):
            settings[section]["port"] = port
            settings[section]["nccl_port"] = nccl
        settings["proxy"]["host"] = "127.0.0.1"
        settings["proxy"]["port"] = 37711
        settings["inference"]["training_enabled"] = False
        settings["router"]["training_enabled"] = False
        settings["router"].pop("training", None)
        settings["router"]["model_path"] = "/data/r50058044/models/Qwen3.5-0.8B"
        for key in (
            "cuda_visible_devices_inference", "cuda_visible_devices_judge",
            "cuda_visible_devices_router", "cuda_visible_devices_training",
        ):
            settings["runtime"][key] = config.get("EDGETRL_GPU", "0")
        settings["runtime"]["nccl_port_inference"] = 37733
        settings["runtime"]["nccl_port_judge"] = 37734
        for name in ("conf", "runtime", "logs", "rubrics", "skills", "venvs"):
            (instance / name).mkdir(parents=True, exist_ok=True)
        for source in (backend / "examples" / "rubrics").glob("*.md"):
            shutil.copy2(source, instance / "rubrics" / source.name)
        with target.open("w") as handle:
            yaml.dump(settings, handle)
        print("Created static EdgeTRL instance:", instance)
    else:
        print("Keeping existing EdgeTRL instance config:", target)

    # This initializes only the dedicated home and writes API_BASE and ports.
    start_jiuwenswarm.ensure_workspace(config)
    home = start_jiuwenswarm.home_dir(config)
    path = home / ".jiuwenswarm" / "config" / "config.yaml"
    yaml = YAML()
    settings = yaml.load(path.read_text())
    patch(settings, f"http://127.0.0.1:{config.get_int('AW_MCP_PORT', 8790)}/mcp",
          config.get_int("JW_MAX_ITERATIONS", 60))
    native_profile = config.get("AW_AGENT_PROFILE", "tina") == "appworld_native"
    defaults = settings.get("models", {}).get("defaults", [])
    budget_backup = path.with_name("appworld_prompt_budget.json")
    if native_profile and not budget_backup.exists():
        budget_backup.write_text(json.dumps([
            {"present": "max_completion_tokens" in model.get("model_config_obj", {}),
             "value": model.get("model_config_obj", {}).get("max_completion_tokens")}
            for model in defaults
        ], indent=2) + "\n")
    elif not native_profile and budget_backup.exists():
        previous = json.loads(budget_backup.read_text())
        if len(previous) != len(defaults):
            raise ValueError("Default model list changed; inspect appworld_prompt_budget.json before restoring")
        for model, saved in zip(defaults, previous):
            request = model.setdefault("model_config_obj", {})
            if saved["present"]:
                request["max_completion_tokens"] = saved["value"]
            else:
                request.pop("max_completion_tokens", None)
    # EdgeTRL buffers the cloud answer before emitting its first stream chunk.
    # Allow slow completions, with HTTP timeout above the first-chunk deadline.
    for model in defaults:
        client = model.setdefault("model_client_config", {})
        client["stream_first_chunk_timeout"] = 600
        client["timeout"] = 660
        if native_profile:
            # max_tokens alone is raised to EdgeTRL's 16,384-token cloud floor.
            # max_completion_tokens is the explicit override used by the old
            # AppWorld pipeline, and survives the pinned SDK's config path.
            model.setdefault("model_config_obj", {})["max_completion_tokens"] = config.get_int(
                "AW_MAX_COMPLETION_TOKENS", 10000)
    # AppWorld is text-only; avoid unrelated startup capability-probe calls.
    settings["react"]["enable_read_image_multimodal"] = False
    with path.open("w") as handle:
        yaml.dump(settings, handle)
    if not native_profile:
        budget_backup.unlink(missing_ok=True)

    # Use JiuwenSwarm's normal extension lifecycle. The allowlist replaces
    # gateway.keep_tools in Tina's original profiles, with no second router.
    from jiuwenswarm.agents.harness.common.plugins.rail_manager import get_rail_manager
    manager = get_rail_manager()
    name = "appworld_tools"
    if not any(item["name"] == name for item in manager.list_extensions()):
        manager.import_extension(str(common.REPO / "examples" / "appworld" / name))
    else:
        # Refresh only our own extension, so fixes are picked up on restart.
        shutil.copy2(common.REPO / "examples" / "appworld" / name / "rail.py",
                     manager._extensions_dir / name / "rail.py")
    manager.toggle_extension(name, True)
    name = "appworld_training"
    if not any(item["name"] == name for item in manager.list_extensions()):
        manager.import_extension(str(common.REPO / "examples" / "appworld" / name))
    else:
        shutil.copy2(common.REPO / "examples" / "appworld" / name / "rail.py",
                     manager._extensions_dir / name / "rail.py")
    manager.toggle_extension(name, True)
    name = "appworld_prompt"
    if not any(item["name"] == name for item in manager.list_extensions()):
        manager.import_extension(str(common.REPO / "examples" / "appworld" / name))
    else:
        shutil.copy2(common.REPO / "examples" / "appworld" / name / "rail.py",
                     manager._extensions_dir / name / "rail.py")
    manager.toggle_extension(name, native_profile)
    Path(config.require("JW_WORKSPACE_ROOT")).mkdir(parents=True, exist_ok=True)
    print("Configured MCP bridge and AppWorld tool allowlist:", path)
    print("Model endpoint:", start_jiuwenswarm.router_api_base(config))
    print("Passive training observer installed. Active only for --edgetrl manifests.")
    print("Backend training remains disabled until explicitly configured.")


if __name__ == "__main__":
    main()
