"""MacroTrack Nutrition MCP Server.

Exposes domain tools over the Model Context Protocol (stdio transport),
routing every tool invocation through Python security policy (policy.py)
so sensitive operations cannot bypass validation or confirmation gates.
"""

from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import json
from typing import Any, Callable, Dict, Iterator, List, Optional
from mcp.server import MCPServer

from agent_project.policy import execute_tool_with_policy

mcp = MCPServer("MacroTrack-Nutrition")

# Optional overrideable confirmation handler for MCP requests; defaults to policy CLI gate (fails closed on EOF)
_mcp_confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None
_scoped_mcp_confirm_handler: ContextVar[Optional[Callable[[str, Dict[str, Any]], bool]]] = ContextVar(
    "scoped_mcp_confirm_handler",
    default=None,
)


def set_mcp_confirm_handler(handler: Optional[Callable[[str, Dict[str, Any]], bool]]) -> None:
    """Configure the fallback confirmation callback used by sensitive MCP tools."""
    global _mcp_confirm_handler
    _mcp_confirm_handler = handler


@contextmanager
def scoped_mcp_confirm_handler(
    handler: Optional[Callable[[str, Dict[str, Any]], bool]],
) -> Iterator[None]:
    """Bind a per-task confirmation callback without mutating shared global state."""
    token = _scoped_mcp_confirm_handler.set(handler)
    try:
        yield
    finally:
        _scoped_mcp_confirm_handler.reset(token)


def _get_effective_confirm_handler() -> Optional[Callable[[str, Dict[str, Any]], bool]]:
    scoped = _scoped_mcp_confirm_handler.get()
    return scoped if scoped is not None else _mcp_confirm_handler


@mcp.tool()
def lookup_food(query: str) -> List[Dict[str, Any]] | Dict[str, Any]:
    """Search for matching food items in the local nutrition database by name.
    Returns matching items with their declared unit (typically per 100g) and macros.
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
        confirm_handler=_get_effective_confirm_handler(),
    )


if __name__ == "__main__":
    mcp.run()
