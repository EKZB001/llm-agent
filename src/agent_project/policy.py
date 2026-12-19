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
    amount_g: float = Field(..., gt=0.0)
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
