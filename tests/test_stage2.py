"""Stage 2 tests: typed tools, security policy gates, MCP policy routing, and multi-step decisions."""

from __future__ import annotations
import json
from pathlib import Path
import anyio
import pytest

from agent_project.fitness_mcp_server import mcp as fitness_mcp
from agent_project.mcp_client import MCPClientHub, create_hybrid_mcp_hub
from agent_project.mcp_server import mcp as nutrition_mcp, set_mcp_confirm_handler
from agent_project.policy import (
    ToolCategory,
    execute_tool_with_policy,
    get_tool_category,
)
from agent_project.tools import (
    log_meal_entry,
    read_daily_log,
)
from mcp import Client


# ============================================================================
# 1. TESTS FOR THREE KINDS OF TOOLS & POLICY VALIDATION
# ============================================================================

def test_tool_categorization() -> None:
    """Verify each tool is categorized into the expected architectural risk level."""
    assert get_tool_category("lookup_local_food") == ToolCategory.READ_ONLY
    assert get_tool_category("read_daily_log") == ToolCategory.READ_ONLY
    assert get_tool_category("log_meal_entry") == ToolCategory.REVERSIBLE_WRITE
    assert get_tool_category("delete_meal_entry") == ToolCategory.SENSITIVE
    assert get_tool_category("clear_daily_log") == ToolCategory.SENSITIVE


def test_policy_blocks_unauthorized_tool() -> None:
    """Policy must intercept and reject tools that do not exist in the authorized map."""
    res = execute_tool_with_policy("drop_all_tables", "{}")
    assert res["status"] == "error"
    assert res["error_type"] == "UNAUTHORIZED_TOOL"


def test_policy_validates_pydantic_arguments() -> None:
    """Arguments violating Pydantic schema (e.g., invalid date or empty query) must be rejected."""
    bad_date_res = execute_tool_with_policy("read_daily_log", '{"date_str": "2026/10/24"}')
    assert bad_date_res["status"] == "error"
    assert bad_date_res["error_type"] == "VALIDATION_FAILED"

    empty_query_res = execute_tool_with_policy("lookup_local_food", '{"query": ""}')
    assert empty_query_res["status"] == "error"
    assert empty_query_res["error_type"] == "VALIDATION_FAILED"


# ============================================================================
# 2. TESTS FOR REVERSIBLE WRITE AND SENSITIVE CONFIRMATION GATE
# ============================================================================

def test_reversible_write_and_sensitive_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify log_meal_entry creates a unique meal_id, and delete_meal_entry reverses it."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path)
    test_date = "15-11-2026"

    write_args = json.dumps({
        "date_str": test_date,
        "meal_name": "Dinner: Low-fat Quark with Radish",
        "items": [
            {
                "name": "low-fat quark",
                "amount_g": 200,
                "calories": 170.0,
                "protein": 36.0,
                "fats": 1.0,
                "carbs": 7.0,
            }
        ],
    })

    log_res = execute_tool_with_policy("log_meal_entry", write_args)
    assert log_res["status"] == "success"
    meal_id = log_res["result"]["meal_id"]
    assert meal_id.startswith("meal_")

    day_state = read_daily_log(test_date)
    assert len(day_state["meals"]) == 1
    assert day_state["daily_totals"]["calories"] == 170.0

    del_args = json.dumps({"date_str": test_date, "meal_id": meal_id})
    deny_res = execute_tool_with_policy("delete_meal_entry", del_args, confirm_handler=lambda _tool, _args: False)
    assert deny_res["status"] == "confirmation_denied"
    assert len(read_daily_log(test_date)["meals"]) == 1

    approve_res = execute_tool_with_policy("delete_meal_entry", del_args, confirm_handler=lambda _tool, _args: True)
    assert approve_res["status"] == "success"
    assert approve_res["result"]["remaining_meals_count"] == 0
    assert read_daily_log(test_date)["daily_totals"]["calories"] == 0.0


# ============================================================================
# 3. TESTS FOR MCP SERVERS & POLICY ENFORCEMENT THROUGH MCP
# ============================================================================

def test_nutrition_mcp_server() -> None:
    """Verify Nutrition MCP Server exposes tools and returns expected schema and results."""
    async def run():
        async with Client(nutrition_mcp) as client:
            tools_list = await client.list_tools()
            tool_names = [t.name for t in tools_list.tools]
            assert "lookup_food" in tool_names
            assert "read_log" in tool_names
            assert "log_meal" in tool_names
            assert "delete_meal" in tool_names

            res = await client.call_tool("lookup_food", {"query": "chicken"})
            assert len(res.content) >= 1
            item0 = json.loads(res.content[0].text)
            assert isinstance(item0, dict)
            assert "chicken" in item0["name"].lower()
            assert "calories" in item0

    anyio.run(run)


def test_mcp_server_delete_meal_enforces_confirmation_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct delete_meal calls via Nutrition MCP must enforce human confirmation policy."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path)
    test_date = "16-12-2026"
    logged = log_meal_entry(
        date_str=test_date,
        meal_name="Snack: Skyr",
        items=[{"name": "natural skyr", "amount_g": 150, "calories": 99.0, "protein": 18.0, "fats": 0.0, "carbs": 5.7}],
    )
    meal_id = logged["meal_id"]

    async def run():
        try:
            async with Client(nutrition_mcp) as client:
                # 1. Non-interactive default / denied confirmation must block deletion
                set_mcp_confirm_handler(lambda _tool, _args: False)
                deny_res = await client.call_tool("delete_meal", {"date_str": test_date, "meal_id": meal_id})
                deny_data = json.loads(deny_res.content[0].text)
                assert deny_data["status"] == "confirmation_denied"
                assert len(read_daily_log(test_date)["meals"]) == 1

                # 2. Approved confirmation permits deletion
                set_mcp_confirm_handler(lambda _tool, _args: True)
                ok_res = await client.call_tool("delete_meal", {"date_str": test_date, "meal_id": meal_id})
                ok_data = json.loads(ok_res.content[0].text)
                assert ok_data["status"] == "success"
                assert len(read_daily_log(test_date)["meals"]) == 0
        finally:
            set_mcp_confirm_handler(None)

    anyio.run(run)


def test_mcp_hub_delete_meal_enforces_confirmation_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCPClientHub.call_tool('delete_meal', ...) must enforce confirm_handler rather than bypassing it."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path)
    test_date = "16-12-2026"
    logged = log_meal_entry(
        date_str=test_date,
        meal_name="Snack: Chicken",
        items=[{"name": "chicken breast", "amount_g": 100, "calories": 165.0, "protein": 31.0, "fats": 3.6, "carbs": 0.0}],
    )
    meal_id = logged["meal_id"]

    async def run():
        hub = MCPClientHub()
        hub.register_server("nutrition", nutrition_mcp)
        await hub.initialize_tools()

        deny_res = await hub.call_tool(
            "delete_meal",
            json.dumps({"date_str": test_date, "meal_id": meal_id}),
            confirm_handler=lambda _t, _a: False,
        )
        assert deny_res["status"] == "confirmation_denied"
        assert len(read_daily_log(test_date)["meals"]) == 1

        allow_res = await hub.call_tool(
            "delete_meal",
            json.dumps({"date_str": test_date, "meal_id": meal_id}),
            confirm_handler=lambda _t, _a: True,
        )
        assert allow_res["status"] == "success"
        assert len(read_daily_log(test_date)["meals"]) == 0

    anyio.run(run)


def test_fitness_mcp_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Fitness MCP Server calculates MET calories and handles fallback intensities."""
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")

    async def run():
        async with Client(fitness_mcp) as client:
            res1 = await client.call_tool("estimate_burned_calories", {"activity": "running", "duration_minutes": 30})
            data1 = json.loads(res1.content[0].text)
            assert data1["burned_calories"] == 375.0
            assert data1["match_type"] == "exact_sport_match"

            res2 = await client.call_tool(
                "estimate_burned_calories",
                {"activity": "unknown_sport_xyz", "duration_minutes": 30, "intensity": "moderate"},
            )
            data2 = json.loads(res2.content[0].text)
            assert data2["burned_calories"] == 225.0
            assert data2["match_type"] == "intensity_fallback"

            res3 = await client.call_tool(
                "log_workout",
                {"date_str": "20-11-2026", "activity": "swimming", "duration_minutes": 45},
            )
            data3 = json.loads(res3.content[0].text)
            assert data3["status"] == "success"
            assert data3["workout_entry"]["activity"] == "swimming"

    anyio.run(run)


def test_mcp_client_hub_orchestration() -> None:
    """Verify MCPClientHub registers multiple servers, aggregates tools, and executes calls."""
    async def run():
        hub = MCPClientHub()
        hub.register_server("nutrition", nutrition_mcp)
        hub.register_server("fitness", fitness_mcp)

        tools = await hub.initialize_tools()
        names = [t["function"]["name"] for t in tools]

        assert "lookup_food" in names
        assert "estimate_burned_calories" in names

        res = await hub.call_tool("estimate_burned_calories", '{"activity": "cycling", "duration_minutes": 60}')
        assert res["status"] == "success"
        assert res["result"]["burned_calories"] > 0

    anyio.run(run)


def test_hybrid_mcp_hub_exposes_all_policy_and_fitness_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hybrid hub exposes all 8 food/log policy tools plus all 3 Fitness MCP tools without duplicates."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")

    async def run():
        hub = create_hybrid_mcp_hub()
        tools = await hub.initialize_tools()
        names = [t["function"]["name"] for t in tools]
        assert len(names) == len(set(names))
        for expected in (
            "read_daily_log",
            "lookup_local_food",
            "query_open_food_facts",
            "cache_food_item",
            "log_meal_entry",
            "save_daily_log",
            "delete_meal_entry",
            "clear_daily_log",
            "estimate_burned_calories",
            "log_workout",
            "get_daily_workouts",
        ):
            assert expected in names

        w_res = await hub.call_tool(
            "log_workout",
            json.dumps({"date_str": "18-12-2026", "activity": "running", "duration_minutes": 45, "user_weight_kg": 75.0}),
        )
        assert w_res["status"] == "success"
        assert w_res["result"]["workout_entry"]["burned_calories"] == 562.5

        logged = log_meal_entry(
            date_str="18-12-2026",
            meal_name="Chicken",
            items=[{"name": "chicken breast", "amount_g": 200, "calories": 330.0, "protein": 62.0, "fats": 7.2, "carbs": 0.0}],
        )
        deny_del = await hub.call_tool(
            "delete_meal_entry",
            json.dumps({"date_str": "18-12-2026", "meal_id": logged["meal_id"]}),
            confirm_handler=lambda _t, _a: False,
        )
        assert deny_del["status"] == "confirmation_denied"

    anyio.run(run)


def test_save_daily_log_is_sensitive_and_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """save_daily_log must require confirmation and reject unvalidated/corrupt payloads."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path)
    assert get_tool_category("save_daily_log") == ToolCategory.SENSITIVE

    bad = execute_tool_with_policy(
        "save_daily_log",
        json.dumps({"date_str": "18-12-2026", "updated_log": {"date": "bad-date", "meals": []}}),
        confirm_handler=lambda _t, _a: True,
    )
    assert bad["status"] == "error"
    assert bad["error_type"] == "VALIDATION_FAILED"

    valid_payload = json.dumps({
        "date_str": "18-12-2026",
        "updated_log": {"date": "18-12-2026", "meals": [], "daily_totals": {"calories": 0.0}},
    })
    denied = execute_tool_with_policy(
        "save_daily_log",
        valid_payload,
        confirm_handler=lambda _t, _a: False,
    )
    assert denied["status"] == "confirmation_denied"


def test_delete_meal_entry_refuses_substring_and_ambiguous_names(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """delete_meal_entry must not silently delete unintended meals via substring match."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path)
    test_date = "18-12-2026"
    log_meal_entry(
        date_str=test_date,
        meal_name="Chicken Salad",
        items=[{"name": "chicken", "amount_g": 150, "calories": 247.5, "protein": 46.5, "fats": 5.4, "carbs": 0.0}],
    )
    log_meal_entry(
        date_str=test_date,
        meal_name="Lunch",
        items=[{"name": "rice", "amount_g": 100, "calories": 350.0, "protein": 8.5, "fats": 0.9, "carbs": 77.0}],
    )
    log_meal_entry(
        date_str=test_date,
        meal_name="Lunch",
        items=[{"name": "skyr", "amount_g": 150, "calories": 99.0, "protein": 18.0, "fats": 0.0, "carbs": 5.7}],
    )

    sub_res = execute_tool_with_policy(
        "delete_meal_entry",
        json.dumps({"date_str": test_date, "meal_id": "Chick"}),
        confirm_handler=lambda _t, _a: True,
    )
    assert sub_res["status"] == "success"
    assert sub_res["result"]["status"] == "not_found"
    assert len(read_daily_log(test_date)["meals"]) == 3

    amb_res = execute_tool_with_policy(
        "delete_meal_entry",
        json.dumps({"date_str": test_date, "meal_id": "Lunch"}),
        confirm_handler=lambda _t, _a: True,
    )
    assert amb_res["status"] == "success"
    assert amb_res["result"]["status"] == "ambiguous"
    assert len(read_daily_log(test_date)["meals"]) == 3


def test_fitness_mcp_brisk_walking_and_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fitness MCP matches longest sport name ('brisk walking' -> MET 4.5) and validates args."""
    from agent_project.fitness_mcp_server import estimate_burned_calories, log_workout

    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")

    res = estimate_burned_calories("brisk walking", 60, user_weight_kg=70.0)
    assert res["met_used"] == 4.5
    assert res["burned_calories"] == 315.0

    bad_dur = estimate_burned_calories("running", -10)
    assert bad_dur["status"] == "error"
    assert bad_dur["error_type"] == "VALIDATION_FAILED"

    bad_date = log_workout("99-99-9999", "running", 30)
    assert bad_date["status"] == "error"
    assert bad_date["error_type"] == "VALIDATION_FAILED"


def test_clear_daily_log_resets_meals_and_workouts_for_target_date_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """clear_daily_log must reset both meals and workouts for date_str without affecting other dates."""
    from agent_project.fitness_mcp_server import get_daily_workouts, log_workout

    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.fitness_mcp_server.WORKOUTS_FILE", tmp_path / "workouts.json")

    target_date = "19-12-2026"
    other_date = "20-11-2026"
    log_meal_entry(
        date_str=target_date,
        meal_name="Lunch",
        items=[{"name": "chicken", "amount_g": 200, "calories": 330.0, "protein": 62.0, "fats": 7.2, "carbs": 0.0}],
    )
    log_workout(target_date, "running", 30, user_weight_kg=75.0)
    log_workout(other_date, "running", 30, user_weight_kg=75.0)

    res = execute_tool_with_policy(
        "clear_daily_log",
        json.dumps({"date_str": target_date}),
        confirm_handler=lambda _t, _a: True,
    )
    assert res["status"] == "success"
    assert res["result"]["removed_workouts_count"] == 1
    assert res["result"]["removed_burned_calories"] == 375.0

    assert read_daily_log(target_date)["meals"] == []
    assert read_daily_log(target_date)["daily_totals"]["calories"] == 0.0
    assert get_daily_workouts(target_date)["workouts_count"] == 0
    assert get_daily_workouts(target_date)["total_burned_calories"] == 0.0
    assert get_daily_workouts(other_date)["workouts_count"] == 1


def test_delete_cached_food_policy_gate_and_exact_matching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """delete_cached_food must be SENSITIVE, block on denial, reject substrings, and delete exact ID/name."""
    from agent_project.tools import cache_food_item, lookup_local_food

    monkeypatch.setattr("agent_project.tools.DATA_DIR", tmp_path)
    assert get_tool_category("delete_cached_food") == ToolCategory.SENSITIVE

    cache_food_item({
        "name": "Chocolate Package",
        "unit": "100g",
        "calories": 463.0,
        "protein": 7.7,
        "fats": 29.0,
        "carbs": 45.6,
        "sugars": 34.4,
        "salt": 0.19,
    })

    # Denied confirmation keeps item
    denied = execute_tool_with_policy(
        "delete_cached_food",
        json.dumps({"food_id_or_name": "prod_001"}),
        confirm_handler=lambda _t, _a: False,
    )
    assert denied["status"] == "confirmation_denied"
    assert len(lookup_local_food("chocolate")) == 1

    # Partial substring refused
    partial = execute_tool_with_policy(
        "delete_cached_food",
        json.dumps({"food_id_or_name": "choc"}),
        confirm_handler=lambda _t, _a: True,
    )
    assert partial["status"] == "success"
    assert partial["result"]["status"] == "not_found"
    assert len(lookup_local_food("chocolate")) == 1

    # Exact ID approved removes item
    deleted = execute_tool_with_policy(
        "delete_cached_food",
        json.dumps({"food_id_or_name": "prod_001"}),
        confirm_handler=lambda _t, _a: True,
    )
    assert deleted["status"] == "success"
    assert deleted["result"]["status"] == "success"
    assert lookup_local_food("chocolate") == []


def test_policy_blocks_unrealistic_nutrition_values(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Policy must block implausible/hallucinated entries like 'Zahir 10000 kcal' across write tools."""
    monkeypatch.setattr("agent_project.tools.LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr("agent_project.tools.DATA_DIR", tmp_path / "data")

    # 1. Exact Zahir 10000 kcal payload from live presentation trace
    zahir_res = execute_tool_with_policy(
        "log_meal_entry",
        json.dumps({
            "date_str": "19-12-2026",
            "meal_name": "Kebab zahir duży",
            "items": [{
                "name": "kebab zahir duży",
                "amount_g": 1000,
                "calories": 10000,
                "protein": 500,
                "fats": 400,
                "carbs": 1000,
                "sugars": 50,
                "salt": 50,
            }],
        }),
    )
    assert zahir_res["status"] == "error"
    assert zahir_res["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"
    assert read_daily_log("19-12-2026")["meals"] == []

    # 2. Combined meal total exceeding 5000 kcal even if each item passes density
    split_res = execute_tool_with_policy(
        "log_meal_entry",
        json.dumps({
            "date_str": "19-12-2026",
            "meal_name": "Huge Feast",
            "items": [
                {"name": "oil a", "amount_g": 350, "calories": 3000, "protein": 0, "fats": 333, "carbs": 0},
                {"name": "oil b", "amount_g": 350, "calories": 3000, "protein": 0, "fats": 333, "carbs": 0},
            ],
        }),
    )
    assert split_res["status"] == "error"
    assert split_res["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"

    # 3. Unrealistic cache_food_item (per 100g > 950 kcal or portion > 5000 kcal)
    bad_cache_100g = execute_tool_with_policy(
        "cache_food_item",
        json.dumps({
            "item_data": {
                "name": "fake zahir",
                "unit": "100g",
                "calories": 1500,
                "protein": 50,
                "fats": 50,
                "carbs": 100,
            }
        }),
    )
    assert bad_cache_100g["status"] == "error"
    assert bad_cache_100g["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"

    bad_cache_portion = execute_tool_with_policy(
        "cache_food_item",
        json.dumps({
            "item_data": {
                "name": "mega zahir",
                "unit": "porcja",
                "calories": 10000,
                "protein": 500,
                "fats": 400,
                "carbs": 1000,
            }
        }),
    )
    assert bad_cache_portion["status"] == "error"
    assert bad_cache_portion["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"

    # 4. save_daily_log also blocks > 5000 kcal meal
    bad_save = execute_tool_with_policy(
        "save_daily_log",
        json.dumps({
            "date_str": "19-12-2026",
            "updated_log": {
                "date": "19-12-2026",
                "meals": [{"meal_id": "m1", "name": "Zahir", "calories": 10000}],
            },
        }),
        confirm_handler=lambda _t, _a: True,
    )
    assert bad_save["status"] == "error"
    assert bad_save["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"

    # 5. Legitimate high-calorie meal (e.g., 1200 kcal kebab) still passes
    ok_res = execute_tool_with_policy(
        "log_meal_entry",
        json.dumps({
            "date_str": "19-12-2026",
            "meal_name": "Kebab",
            "items": [{
                "name": "kebab",
                "amount_g": 450,
                "calories": 1000,
                "protein": 50,
                "fats": 40,
                "carbs": 100,
                "sugars": 5,
                "salt": 4.5,
            }],
        }),
    )
    assert ok_res["status"] == "success"
