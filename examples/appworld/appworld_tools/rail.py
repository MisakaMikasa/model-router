"""Expose AppWorld's MCP tool when EdgeTRL replaces Tina's filtering gateway."""

from openjiuwen.harness.rails.base import DeepAgentRail
from jiuwenswarm.runtime.tool_allowlist import install_tool_allowlist


class AppWorldToolsRail(DeepAgentRail):
    # Initialize after the builtin rails have registered their tools.
    priority = -1000

    def init(self, agent):
        # The pinned SDK includes MCP *server descriptors* in list(), alongside
        # named tool cards. JiuwenSwarm's helper assumes every entry has .name.
        # Discovery of MCP tools uses list_tool_info() and the SDK's separate
        # server registry, so omit unnamed descriptors from this card view.
        original_list = agent.ability_manager.list
        agent.ability_manager.list = lambda: [
            card for card in original_list() if hasattr(card, "name")
        ]
        install_tool_allowlist(
            agent.ability_manager, ["mcp_appworld_execute_python"]
        )
