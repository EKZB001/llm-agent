"""MacroTrack Nutrition MCP Server.

Exposes domain tools over the Model Context Protocol (stdio transport),
routing every tool invocation through Python security policy (policy.py)
so sensitive operations cannot bypass validation or confirmation gates.
"""

from __future__ import annotations
import json
from typing import Any, Callable, Dict, List, Optional
from mcp.server import MCPServer

from agent_project.policy import execute_tool_with_policy

mcp = MCPServer("MacroTrack-Nutrition")

# Optional overrideable confirmation handler for MCP requests; defaults to policy CLI gate (fails closed on EOF)
_mcp_confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None


def set_mcp_confirm_handler(handler: Optional[Callable[[str, Dict[str, Any]], bool]]) -> None:
    """Configure the confirmation callback used by sensitive MCP tools."""
    global _mcp_confirm_handler
    _mcp_confirm_handler = handler


@mcp.tool()
def lookup_food(query: str) -> List[Dict[str, Any]] | Dict[str, Any]:
    """Search for matching food items in the local nutrition database by name.
    Returns list of items with calories, protein, fats, carbs, sugars, and salt per 100g.
    """
    res = execute_tool_with_policy(
        tool_name="lookup_local_food",
        raw_args_str=json.dumps({"query": query}),
    )
    if res.get("status") == "success":
        return res["result"]
    return res


@mcp.tool()
def read_log(date_str: str) -> Dict[str, Any]:
    """Fetch existing meal entries and cumulative daily macronutrient totals for a date (DD-MM-YYYY)."""
    res = execute_tool_with_policy(
        tool_name="read_daily_log",
        raw_args_str=json.dumps({"date_str": date_str}),
    )
    if res.get("status") == "success":
        return res["result"]
    return res


@mcp.tool()
def log_meal(
    date_str: str,
    meal_name: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Append a new structured meal entry with items and nutritional values into the daily log."""
    return execute_tool_with_policy(
        tool_name="log_meal_entry",
        raw_args_str=json.dumps({"date_str": date_str, "meal_name": meal_name, "items": items}),
    )


@mcp.tool()
def delete_meal(date_str: str, meal_id: str) -> Dict[str, Any]:
    """Permanently delete a meal entry by meal_id from the daily log (SENSITIVE — enforces policy confirmation)."""
    return execute_tool_with_policy(
        tool_name="delete_meal_entry",
        raw_args_str=json.dumps({"date_str": date_str, "meal_id": meal_id}),
        confirm_handler=_mcp_confirm_handler,
    )


if __name__ == "__main__":
    mcp.run()
