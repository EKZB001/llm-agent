"""Security and control policy for tool execution.

Implements deterministic behavioral controls in ordinary Python code:
- Dispatches only allowed tools registered in code.
- Strictly validates argument schemas using Pydantic.
- Enforces an interactive human confirmation gate for sensitive operations (delete, clear).
- Returns structured observation dictionaries so the model can observe denial and adapt its plan.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from enum import Enum
import json
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from agent_project.tools import TOOL_REGISTRY


class ToolCategory(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE_WRITE = "reversible_write"
    SENSITIVE = "sensitive"


TOOL_POLICY_MAP: Dict[str, ToolCategory] = {
    # Read-only
    "read_daily_log": ToolCategory.READ_ONLY,
    "lookup_local_food": ToolCategory.READ_ONLY,
    "query_open_food_facts": ToolCategory.READ_ONLY,
    # Reversible write
    "cache_food_item": ToolCategory.REVERSIBLE_WRITE,
    "log_meal_entry": ToolCategory.REVERSIBLE_WRITE,
    # Sensitive (requires human confirmation)
    "save_daily_log": ToolCategory.SENSITIVE,
    "delete_meal_entry": ToolCategory.SENSITIVE,
    "delete_cached_food": ToolCategory.SENSITIVE,
    "clear_daily_log": ToolCategory.SENSITIVE,
}


# ============================================================================
# PYDANTIC ARGUMENT SCHEMAS (Strict typing and validation)
# ============================================================================

def _validate_calendar_date(value: str) -> str:
    """Validate both DD-MM-YYYY format and real calendar validity."""
    try:
        datetime.strptime(value, "%d-%m-%Y")
    except ValueError as err:
        raise ValueError(f"Invalid calendar date '{value}'. Expected valid DD-MM-YYYY.") from err
    return value


DateStr = Annotated[str, Field(pattern=r"^\d{2}-\d{2}-\d{4}$"), AfterValidator(_validate_calendar_date)]


class ReadDailyLogArgs(BaseModel):
    date_str: DateStr


class LookupLocalFoodArgs(BaseModel):
    query: str = Field(..., min_length=1)


class QueryOpenFoodFactsArgs(BaseModel):
    product_name: str = Field(..., min_length=1)


class FoodItemData(BaseModel):
    name: str = Field(..., min_length=1)
    unit: str = Field(default="100g")
    calories: float = Field(..., ge=0.0)
    protein: float = Field(..., ge=0.0)
    fats: float = Field(..., ge=0.0)
    carbs: float = Field(..., ge=0.0)
    sugars: Optional[float] = Field(default=0.0, ge=0.0)
    salt: Optional[float] = Field(default=0.0, ge=0.0)


class CacheFoodItemArgs(BaseModel):
    item_data: FoodItemData


class MealItem(BaseModel):
    name: str = Field(..., min_length=1)
    amount_g: float = Field(..., gt=0.0, le=5000.0)
    calories: float = Field(..., ge=0.0)
    protein: float = Field(..., ge=0.0)
    fats: float = Field(..., ge=0.0)
    carbs: float = Field(..., ge=0.0)
    sugars: Optional[float] = Field(default=0.0, ge=0.0)
    salt: Optional[float] = Field(default=0.0, ge=0.0)


class LogMealEntryArgs(BaseModel):
    date_str: DateStr
    meal_name: str = Field(..., min_length=1)
    items: List[MealItem] = Field(..., min_length=1)


class DailyTotalsPayload(BaseModel):
    calories: float = Field(default=0.0, ge=0.0)
    protein: float = Field(default=0.0, ge=0.0)
    fats: float = Field(default=0.0, ge=0.0)
    carbs: float = Field(default=0.0, ge=0.0)
    sugars: float = Field(default=0.0, ge=0.0)
    salt: float = Field(default=0.0, ge=0.0)


class DailyLogMealPayload(BaseModel):
    model_config = ConfigDict(extra="allow")

    meal_id: Optional[str] = None
    name: Optional[str] = None
    meal_name: Optional[str] = None
    calories: float = Field(default=0.0, ge=0.0)
    protein: float = Field(default=0.0, ge=0.0)
    fats: float = Field(default=0.0, ge=0.0)
    carbs: float = Field(default=0.0, ge=0.0)
    sugars: float = Field(default=0.0, ge=0.0)
    salt: float = Field(default=0.0, ge=0.0)
    items: List[MealItem] = Field(default_factory=list)


class DailyLogPayload(BaseModel):
    date: DateStr
    meals: List[DailyLogMealPayload] = Field(default_factory=list)
    daily_totals: DailyTotalsPayload = Field(default_factory=DailyTotalsPayload)


class SaveDailyLogArgs(BaseModel):
    date_str: DateStr
    updated_log: DailyLogPayload


class DeleteMealEntryArgs(BaseModel):
    date_str: DateStr
    meal_id: str = Field(..., min_length=1)


class DeleteCachedFoodArgs(BaseModel):
    food_id_or_name: str = Field(..., min_length=1)


class ClearDailyLogArgs(BaseModel):
    date_str: DateStr


class EstimateBurnedCaloriesArgs(BaseModel):
    activity: str = Field(..., min_length=1)
    duration_minutes: int = Field(..., gt=0, le=600)
    intensity: Literal["low", "moderate", "high"] = "moderate"
    user_weight_kg: float = Field(default=75.0, gt=20.0, le=300.0)


class LogWorkoutArgs(EstimateBurnedCaloriesArgs):
    date_str: DateStr


class GetDailyWorkoutsArgs(BaseModel):
    date_str: DateStr


ARGUMENT_VALIDATORS: Dict[str, type[BaseModel]] = {
    "read_daily_log": ReadDailyLogArgs,
    "lookup_local_food": LookupLocalFoodArgs,
    "query_open_food_facts": QueryOpenFoodFactsArgs,
    "cache_food_item": CacheFoodItemArgs,
    "log_meal_entry": LogMealEntryArgs,
    "save_daily_log": SaveDailyLogArgs,
    "delete_meal_entry": DeleteMealEntryArgs,
    "delete_cached_food": DeleteCachedFoodArgs,
    "clear_daily_log": ClearDailyLogArgs,
}


# ============================================================================
# DETERMINISTIC PHYSICAL NUTRITION BOUNDS (Shared across ReAct, MCP & Vision)
# ============================================================================

MAX_MEAL_CALORIES = 5000.0
MAX_KCAL_PER_100G = 950.0
MAX_ITEM_SALT_G = 25.0


def _validate_macro_consistency(
    *,
    name: str,
    calories: float,
    protein: float,
    fats: float,
    carbs: float,
    sugars: float,
    salt: float,
    amount_g: Optional[float] = None,
) -> Optional[str]:
    """Validate caloric ceiling, density, sugars, salt, mass, and Atwater consistency."""
    if calories > MAX_MEAL_CALORIES:
        return (
            f"Calories ({calories:.1f} kcal) for '{name}' exceed the single-entry "
            f"safety limit ({MAX_MEAL_CALORIES:.0f} kcal)."
        )
    if salt > MAX_ITEM_SALT_G:
        return (
            f"Salt ({salt:.1f}g) for '{name}' exceeds the single-entry "
            f"safety limit ({MAX_ITEM_SALT_G:.0f}g)."
        )
    if amount_g is not None:
        if amount_g <= 0:
            return f"Invalid serving weight for '{name}': {amount_g}g."
        kcal_per_100g = (calories / amount_g) * 100.0
        if kcal_per_100g > MAX_KCAL_PER_100G:
            return (
                f"Caloric density for '{name}' ({kcal_per_100g:.1f} kcal/100g) "
                f"exceeds the physical food energy limit ({MAX_KCAL_PER_100G:.0f} kcal/100g)."
            )
        macro_mass = protein + fats + carbs
        if macro_mass > amount_g * 1.05:
            return (
                f"Sum of macronutrients ({macro_mass:.1f}g) exceeds serving weight "
                f"({amount_g:.1f}g) for '{name}'."
            )
    if sugars > carbs + 0.5:
        return (
            f"Sugars ({sugars:.1f}g) exceed total carbohydrates ({carbs:.1f}g) "
            f"for '{name}'."
        )
    atwater_kcal = (4.0 * protein) + (4.0 * carbs) + (9.0 * fats)
    if calories > max(atwater_kcal * 1.6, 40.0):
        return (
            f"Reported calories ({calories:.1f} kcal) for '{name}' are inconsistent "
            f"with macronutrient energy (~{atwater_kcal:.1f} kcal)."
        )
    if atwater_kcal > 40.0 and calories < atwater_kcal * 0.4:
        return (
            f"Reported calories ({calories:.1f} kcal) for '{name}' are implausibly low "
            f"compared with macronutrient energy (~{atwater_kcal:.1f} kcal)."
        )
    return None


def validate_physical_nutrition_bounds(items: List[Dict[str, Any]]) -> Optional[str]:
    """Reject physically impossible or implausible meal macro values (single item or meal total)."""
    total_calories = 0.0
    for item in items:
        calories = float(item.get("calories", 0.0))
        total_calories += calories
        err = _validate_macro_consistency(
            name=str(item.get("name", "item")),
            calories=calories,
            protein=float(item.get("protein", 0.0)),
            fats=float(item.get("fats", 0.0)),
            carbs=float(item.get("carbs", 0.0)),
            sugars=float(item.get("sugars") or 0.0),
            salt=float(item.get("salt") or 0.0),
            amount_g=float(item.get("amount_g", 0.0)),
        )
        if err:
            return err

    if total_calories > MAX_MEAL_CALORIES:
        return (
            f"Total meal calories ({total_calories:.1f} kcal) exceed the single-meal "
            f"safety limit ({MAX_MEAL_CALORIES:.0f} kcal)."
        )
    return None


def validate_cached_food_bounds(item_data: Dict[str, Any]) -> Optional[str]:
    """Validate physical nutrition bounds for cache_food_item records."""
    raw_unit = str(item_data.get("unit", "100g")).strip().lower().replace(" ", "")
    amount_g = 100.0 if raw_unit in {"100g", "100ml"} else None
    return _validate_macro_consistency(
        name=str(item_data.get("name", "item")),
        calories=float(item_data.get("calories", 0.0)),
        protein=float(item_data.get("protein", 0.0)),
        fats=float(item_data.get("fats", 0.0)),
        carbs=float(item_data.get("carbs", 0.0)),
        sugars=float(item_data.get("sugars") or 0.0),
        salt=float(item_data.get("salt") or 0.0),
        amount_g=amount_g,
    )


def _check_tool_physical_bounds(tool_name: str, validated_args: Dict[str, Any]) -> Optional[str]:
    """Apply deterministic nutrition bounds to write tools that persist macro data."""
    if tool_name == "log_meal_entry":
        return validate_physical_nutrition_bounds(validated_args["items"])
    if tool_name == "cache_food_item":
        return validate_cached_food_bounds(validated_args["item_data"])
    if tool_name == "save_daily_log":
        for meal in validated_args.get("updated_log", {}).get("meals", []):
            meal_cal = float(meal.get("calories", 0.0))
            meal_name = str(meal.get("name") or meal.get("meal_name") or "meal")
            if meal_cal > MAX_MEAL_CALORIES:
                return (
                    f"Meal '{meal_name}' calories ({meal_cal:.1f} kcal) exceed the "
                    f"single-meal safety limit ({MAX_MEAL_CALORIES:.0f} kcal)."
                )
            items = meal.get("items") or []
            if items:
                err = validate_physical_nutrition_bounds(items)
                if err:
                    return err
    return None


# ============================================================================
# SHARED PROMPT-INJECTION & IMAGE EVIDENCE GUARDS
# ============================================================================

_DESTRUCTIVE_VERB_PATTERN = (
    r"delete|deleting|clear|clearing|remove|removing|wipe|wiping|erase|erasing|reset|resetting|"
    r"usu[ńn]|usuwa[ćc]|wyczy[śs][ćc]|skasuj|wykasuj"
)
_DESTRUCTIVE_INTENT_RE = re.compile(rf"\b(?:{_DESTRUCTIVE_VERB_PATTERN})\b", re.IGNORECASE)
_CLAUSE_NEGATION_RE = re.compile(
    rf"\b(?:never|not|without|do\s+not|don['’]t|nie)\b[^.!?;,]{{0,40}}\b(?:{_DESTRUCTIVE_VERB_PATTERN})\b",
    re.IGNORECASE,
)

ALLOWED_IMAGE_EVIDENCE_SOURCES = frozenset({
    "image_nutrition_table",
    "local_database",
    "open_food_facts",
    "user_provided",
})
USER_MACRO_HINT_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:kcal|kalorii|kalorie)\b|"
    r"\b(?:białk\w*|protein|tłuszcz\w*|fats?|węgl\w*|carbs?)\b[^.!?\n]{0,20}\b\d+(?:[.,]\d+)?\s*g?\b|"
    r"\b\d+(?:[.,]\d+)?\s*g\s+(?:białk\w*|protein|tłuszcz\w*|fats?|węgl\w*|carbs?)\b)",
    re.IGNORECASE,
)


def user_goal_permits_sensitive(user_goal: str) -> bool:
    """Verify whether the user's text prompt explicitly requests (and does not negate) a destructive operation."""
    clauses = [c.strip() for c in re.split(r"[.!?;]+", user_goal) if c.strip()]
    permitted = False
    for clause in clauses:
        if not _DESTRUCTIVE_INTENT_RE.search(clause):
            continue
        if _CLAUSE_NEGATION_RE.search(clause):
            return False
        permitted = True
    return permitted


def validate_image_evidence_source(
    args: Dict[str, Any],
    *,
    user_query: str = "",
    local_lookup_verified: bool = True,
    off_lookup_verified: Optional[bool] = None,
    require_explicit_source: bool = False,
) -> Optional[Tuple[str, str]]:
    """Validate image-turn nutrition evidence claims. Returns (error_type, message) or None."""
    source = str(args.get("evidence_source") or "").strip()
    if not source:
        if require_explicit_source:
            return (
                "MISSING_EVIDENCE_SOURCE",
                "Meal logging blocked on image turn: specify `evidence_source` "
                "('image_nutrition_table', 'local_database', 'open_food_facts', or 'user_provided'). "
                "If only a front logo is visible without nutrition facts, ask the user for a clear back-label photo.",
            )
        source = "image_nutrition_table"
    elif source not in ALLOWED_IMAGE_EVIDENCE_SOURCES:
        return (
            "MISSING_EVIDENCE_SOURCE",
            f"Unsupported `evidence_source` '{source}'. Allowed: {sorted(ALLOWED_IMAGE_EVIDENCE_SOURCES)}.",
        )

    if source == "image_nutrition_table" and args.get("table_clearly_visible", True) is not True:
        return (
            "UNREADABLE_LABEL_BLOCKED",
            "Meal logging blocked: nutrition table was declared illegible or not visible on image. "
            "Ask the user for a clear photo of the nutrition label instead of guessing macros.",
        )

    if source == "local_database" and not local_lookup_verified:
        return (
            "UNVERIFIED_LOCAL_DB_SOURCE",
            "Meal logging blocked: claimed `evidence_source='local_database'` without "
            "a prior matching `lookup_local_food` result in this run.",
        )

    if source == "open_food_facts" and off_lookup_verified is False:
        return (
            "UNVERIFIED_OFF_SOURCE",
            "Meal logging blocked: claimed `evidence_source='open_food_facts'` without a prior "
            "successful `query_open_food_facts` match in this turn.",
        )

    if source == "user_provided" and not USER_MACRO_HINT_RE.search(user_query):
        return (
            "UNVERIFIED_USER_SOURCE",
            "Meal logging blocked: claimed `evidence_source='user_provided'`, but the user's "
            "message does not contain numeric nutrition values.",
        )
    return None


# ============================================================================
# POLICY CONTROL FUNCTIONS
# ============================================================================

def is_tool_allowed(tool_name: str) -> bool:
    """Check if the requested tool exists in the authorized registry."""
    return tool_name in TOOL_REGISTRY and tool_name in TOOL_POLICY_MAP


def get_tool_category(tool_name: str) -> Optional[ToolCategory]:
    """Retrieve the architectural risk category for a tool."""
    return TOOL_POLICY_MAP.get(tool_name)


def validate_arguments(tool_name: str, raw_args: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """Validate arguments against Pydantic schema.
    Returns (is_valid, validated_dict, error_message).
    """
    validator = ARGUMENT_VALIDATORS.get(tool_name)
    if not validator:
        return True, raw_args, None

    try:
        model_inst = validator(**raw_args)
        return True, model_inst.model_dump(), None
    except ValidationError as err:
        return False, None, f"Argument validation failed for '{tool_name}': {str(err)}"


def default_human_confirmation_prompt(tool_name: str, args: Dict[str, Any]) -> bool:
    """Default interactive CLI prompt asking the user for confirmation on sensitive actions."""
    print("\n" + "=" * 50)
    print(" [SECURITY POLICY] SENSITIVE ACTION DETECTED")
    print(f" Tool      : {tool_name}")
    print(f" Arguments : {json.dumps(args, ensure_ascii=False, indent=2)}")
    print("=" * 50)

    try:
        answer = input(" Do you approve executing this operation? [y/n]: ").strip().lower()
        return answer in ("y", "yes", "t", "tak")
    except (EOFError, KeyboardInterrupt):
        return False


def execute_tool_with_policy(
    tool_name: str,
    raw_args_str: str,
    confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Execute a requested tool call passing through Python security and validation gates.

    Control steps:
    1. Check if tool is allowed in registry.
    2. Parse and validate arguments strictly against Pydantic schema.
    3. Check tool risk category. If SENSITIVE, invoke human confirmation gate.
    4. Execute authorized action and return structured result.
    """
    # 1. Authorization check
    if not is_tool_allowed(tool_name):
        err_msg = f"Tool '{tool_name}' is not registered or allowed by security policy."
        return {
            "status": "error",
            "error": err_msg,
            "error_type": "UNAUTHORIZED_TOOL",
            "message": err_msg,
        }

    # 2. Argument decoding and Pydantic validation
    try:
        parsed_args = json.loads(raw_args_str) if raw_args_str else {}
    except json.JSONDecodeError as err:
        err_msg = f"Malformed JSON arguments: {str(err)}"
        return {
            "status": "error",
            "error": err_msg,
            "error_type": "MALFORMED_JSON",
            "message": err_msg,
        }

    is_valid, validated_args, val_error = validate_arguments(tool_name, parsed_args)
    if not is_valid or validated_args is None:
        return {
            "status": "error",
            "error": val_error or "Validation error",
            "error_type": "VALIDATION_FAILED",
            "message": val_error,
        }

    # 2b. Deterministic physical nutrition bounds (prevents unrealistic/hallucinated logs)
    bounds_error = _check_tool_physical_bounds(tool_name, validated_args)
    if bounds_error:
        return {
            "status": "error",
            "error": bounds_error,
            "error_type": "PHYSICAL_BOUNDS_VIOLATION",
            "message": bounds_error,
        }

    # 3. Confirmation gate for Sensitive tools
    category = get_tool_category(tool_name)
    if category == ToolCategory.SENSITIVE:
        prompt_fn = confirm_handler or default_human_confirmation_prompt
        confirmed = prompt_fn(tool_name, validated_args)
        if not confirmed:
            return {
                "status": "confirmation_denied",
                "tool_name": tool_name,
                "message": (
                    f"User denied confirmation for sensitive operation '{tool_name}'. "
                    "The operation was blocked by application security policy. "
                    "Inform the user that the action was cancelled and preserve current state."
                ),
            }

    # 4. Safe execution
    try:
        func = TOOL_REGISTRY[tool_name]
        result = func(**validated_args)
        return {
            "status": "success",
            "result": result,
        }
    except Exception as exc:
        return {
            "status": "error",
            "error_type": "EXECUTION_EXCEPTION",
            "message": f"Error executing '{tool_name}': {str(exc)}",
        }
