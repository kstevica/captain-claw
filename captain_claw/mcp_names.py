"""The name an agent gives a Flight Deck MCP tool, shared by the agent's
proxy tools (``tools.mcp_connector``) and Flight Deck, which signs a public
agent's visitor tools into the speaker assertion by that name
(``public_agents.connected_tool_names``)."""

from __future__ import annotations


def proxy_tool_name(server: str, tool: str) -> str:
    """``mcp_<server>_<tool>``: dots and spaces become ``_`` (provider tool
    names allow letters, digits, ``_`` and ``-``)."""
    safe_name = str(tool).replace(".", "_").replace(" ", "_")
    safe_server = str(server).replace(".", "_").replace(" ", "_")
    return f"mcp_{safe_server}_{safe_name}"
