"""High-level MCP Client Hub for the MacroTrack Agent.

Connects to one or multiple local MCP servers (e.g., Nutrition and Fitness),
discovers their tools dynamically, converts them to OpenAI/Gemini function definitions,
and enforces security policy and human confirmation before/during MCP execution.
"""

from __future__ import annotations
import json
from typing import Any, Callable, Dict, List, Optional
from mcp import Client, StdioServerParameters
from mcp.server import MCPServer
from mcp.types import Tool as MCPTool

from agent_project.mcp_server import set_mcp_confirm_handler
from agent_project.policy import execute_tool_with_policy, is_tool_allowed

# Map exposed MCP tool names to canonical policy registry names
MCP_TO_POLICY_NAME: Dict[str, str] = {
    "lookup_food": "lookup_local_food",
    "read_log": "read_daily_log",
    "log_meal": "log_meal_entry",
    "delete_meal": "delete_meal_entry",
}


class MCPClientHub:
    """Manages connections to multiple MCP servers and aggregates their tools."""

    def __init__(self, include_policy_tools: bool = False) -> None:
        self._servers: Dict[str, Any] = {}
        self._tool_to_server: Dict[str, str] = {}
        self._openai_tools: List[Dict[str, Any]] = []
        self._include_policy_tools = include_policy_tools

    def register_server(self, name: str, server: MCPServer | StdioServerParameters) -> None:
        """Register an MCP server instance or subprocess specification."""
        self._servers[name] = server

    async def initialize_tools(self) -> List[Dict[str, Any]]:
        """Connect to all registered servers, discover tools, and convert to OpenAI schemas."""
        self._tool_to_server.clear()
        self._openai_tools.clear()

        for srv_name, srv in self._servers.items():
            async with Client(srv) as client:
                res = await client.list_tools()
                for tool in res.tools:
                    self._tool_to_server[tool.name] = srv_name
                    self._openai_tools.append(self._convert_mcp_to_openai(tool))

        if self._include_policy_tools:
            from agent_project.tools import TOOL_DEFINITIONS

            seen = {tool_def["function"]["name"] for tool_def in self._openai_tools}
            for tool_def in TOOL_DEFINITIONS:
                if tool_def["function"]["name"] not in seen:
                    self._openai_tools.append(tool_def)
                    seen.add(tool_def["function"]["name"])

        return self._openai_tools

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Return the aggregated OpenAI function definitions for all registered MCP tools."""
        return self._openai_tools

    async def call_tool(
        self,
        tool_name: str,
        arguments_json: str,
        confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        """Dispatch a tool call through MCP while enforcing Python security policy."""
        canonical_name = MCP_TO_POLICY_NAME.get(tool_name, tool_name)

        # Direct local policy dispatch if invoked outside registered MCP servers
        srv_name = self._tool_to_server.get(tool_name)
        if not srv_name:
            if is_tool_allowed(canonical_name):
                return execute_tool_with_policy(
                    tool_name=canonical_name,
                    raw_args_str=arguments_json,
                    confirm_handler=confirm_handler,
                )
            return {
                "status": "error",
                "message": f"Tool '{tool_name}' was not found on any connected MCP server.",
            }

        srv = self._servers[srv_name]
        try:
            args_dict = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError as err:
            return {"status": "error", "message": f"Malformed JSON arguments: {err}"}

        # Inject confirm_handler safely into the Nutrition MCP server for the duration of this call
        set_mcp_confirm_handler(confirm_handler)
        try:
            async with Client(srv) as client:
                call_res = await client.call_tool(tool_name, args_dict)
                parsed_blocks = []
                for block in call_res.content:
                    if hasattr(block, "text"):
                        try:
                            parsed_blocks.append(json.loads(block.text))
                        except Exception:
                            parsed_blocks.append(block.text)

                if not parsed_blocks:
                    return {"status": "success", "result": None}
                if len(parsed_blocks) == 1:
                    single = parsed_blocks[0]
                    if isinstance(single, dict) and single.get("status") in {"confirmation_denied", "error"}:
                        return single
                    return {"status": "success", "result": single}
                return {"status": "success", "result": parsed_blocks}
        finally:
            set_mcp_confirm_handler(None)

    @staticmethod
    def _convert_mcp_to_openai(tool: MCPTool) -> Dict[str, Any]:
        """Transform an MCP tool definition into OpenAI function calling format."""
        schema = tool.input_schema or {"type": "object", "properties": {}}
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or f"Tool {tool.name}",
                "parameters": schema,
            },
        }


def create_default_mcp_hub() -> MCPClientHub:
    """Create a standard Hub preconfigured with both Nutrition and Fitness servers."""
    from agent_project.mcp_server import mcp as nutrition_server
    from agent_project.fitness_mcp_server import mcp as fitness_server

    hub = MCPClientHub()
    hub.register_server("nutrition", nutrition_server)
    hub.register_server("fitness", fitness_server)
    return hub


def create_hybrid_mcp_hub() -> MCPClientHub:
    """Create a Hub combining all policy-guarded food tools with the Fitness MCP server."""
    from agent_project.fitness_mcp_server import mcp as fitness_server

    hub = MCPClientHub(include_policy_tools=True)
    hub.register_server("fitness", fitness_server)
    return hub
