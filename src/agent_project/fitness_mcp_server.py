"""MacroTrack Fitness & Workouts MCP Server.

Provides tools for calculating calorie burn using sports science MET standards
and tracking daily physical activities. Runs over stdio transport.
"""

from __future__ import annotations
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List
from mcp.server import MCPServer
from pydantic import ValidationError

from agent_project.policy import (
    EstimateBurnedCaloriesArgs,
    GetDailyWorkoutsArgs,
    LogWorkoutArgs,
)
from agent_project.tools import _atomic_write_json, _next_numeric_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXERCISE_DB_FILE = PROJECT_ROOT / "data" / "exercise_db.json"
WORKOUTS_FILE = PROJECT_ROOT / "data" / "workouts.json"

_FITNESS_FILE_LOCK = threading.RLock()

mcp = MCPServer("MacroTrack-Fitness")

DEFAULT_INTENSITY_MET = {
    "low": 3.5,       # ~4.4 kcal/min for 75kg
    "moderate": 6.0,  # ~7.5 kcal/min for 75kg
    "high": 10.0,     # ~12.5 kcal/min for 75kg
}


def _load_exercises() -> List[Dict[str, Any]]:
    if not EXERCISE_DB_FILE.exists():
        return []
    with open(EXERCISE_DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_workouts() -> List[Dict[str, Any]]:
    if not WORKOUTS_FILE.exists():
        return []
    with open(WORKOUTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_workouts(workouts: List[Dict[str, Any]]) -> None:
    _atomic_write_json(WORKOUTS_FILE, workouts)


_EXERCISE_ALIASES: Dict[str, str] = {
    "weightlifting": "strength training",
    "weight lifting": "strength training",
    "lifting weights": "strength training",
    "siłownia": "gym",
    "trening siłowy": "strength training",
    "bieganie": "running",
    "rower": "cycling",
    "pływanie": "swimming",
    "spacer": "walking",
    "szybki marsz": "brisk walking",
}


def _match_exercise(clean_name: str, exercises: List[Dict[str, Any]]) -> Dict[str, Any] | None:
    """Match an exercise preferring aliases/exact match, then longest whole-word/substring match."""
    canonical = _EXERCISE_ALIASES.get(clean_name, clean_name)
    exact = next((ex for ex in exercises if ex["name"].strip().lower() == canonical), None)
    if exact:
        return exact

    for alias, target in _EXERCISE_ALIASES.items():
        if alias in clean_name:
            aliased = next((ex for ex in exercises if ex["name"].strip().lower() == target), None)
            if aliased:
                return aliased

    word_matches = [
        ex
        for ex in exercises
        if re.search(rf"\b{re.escape(ex['name'].strip().lower())}\b", canonical)
    ]
    if word_matches:
        return max(word_matches, key=lambda ex: len(ex["name"]))

    partial_matches = [
        ex
        for ex in exercises
        if ex["name"].strip().lower() in canonical or canonical in ex["name"].strip().lower()
    ]
    if partial_matches:
        return max(partial_matches, key=lambda ex: len(ex["name"]))
    return None


@mcp.tool()
def estimate_burned_calories(
    activity: str,
    duration_minutes: int,
    intensity: str = "moderate",
    user_weight_kg: float = 75.0,
) -> Dict[str, Any]:
    """Estimate calories burned for a physical activity using the MET formula.
    Supports ~22 specific sports, with fallback to intensity categories (low, moderate, high).
    Formula: Calories = MET * weight_kg * (duration_minutes / 60)
    """
    try:
        validated = EstimateBurnedCaloriesArgs(
            activity=activity,
            duration_minutes=duration_minutes,
            intensity=intensity.strip().lower(),
            user_weight_kg=user_weight_kg,
        )
    except ValidationError as err:
        return {
            "status": "error",
            "error_type": "VALIDATION_FAILED",
            "message": f"Invalid arguments for estimate_burned_calories: {err}",
        }

    clean_name = validated.activity.strip().lower()
    exercises = _load_exercises()
    matched_ex = _match_exercise(clean_name, exercises)

    if matched_ex:
        met = matched_ex["met"]
        match_type = "exact_sport_match"
        note = f"Matched activity in exercise database: '{matched_ex['name']}' (MET {met})."
    else:
        met = DEFAULT_INTENSITY_MET.get(validated.intensity, DEFAULT_INTENSITY_MET["moderate"])
        match_type = "intensity_fallback"
        note = (
            f"Activity '{validated.activity}' is not in the local database. "
            f"Applied safe fallback multiplier for '{validated.intensity}' intensity (MET {met})."
        )

    burned = round(met * validated.user_weight_kg * (validated.duration_minutes / 60.0), 1)

    return {
        "activity": validated.activity,
        "duration_minutes": validated.duration_minutes,
        "burned_calories": burned,
        "met_used": met,
        "match_type": match_type,
        "note": note,
    }


@mcp.tool()
def log_workout(
    date_str: str,
    activity: str,
    duration_minutes: int,
    intensity: str = "moderate",
    user_weight_kg: float = 75.0,
) -> Dict[str, Any]:
    """Record a completed workout session with computed calorie burn into data/workouts.json."""
    try:
        validated = LogWorkoutArgs(
            date_str=date_str,
            activity=activity,
            duration_minutes=duration_minutes,
            intensity=intensity.strip().lower(),
            user_weight_kg=user_weight_kg,
        )
    except ValidationError as err:
        return {
            "status": "error",
            "error_type": "VALIDATION_FAILED",
            "message": f"Invalid arguments for log_workout: {err}",
        }

    burn_info = estimate_burned_calories(
        activity=validated.activity,
        duration_minutes=validated.duration_minutes,
        intensity=validated.intensity,
        user_weight_kg=validated.user_weight_kg,
    )
    if burn_info.get("status") == "error":
        return burn_info

    with _FITNESS_FILE_LOCK:
        workouts = _load_workouts()
        workout_id = _next_numeric_id(workouts, "workout_id", "work_")

        entry = {
            "workout_id": workout_id,
            "date": validated.date_str,
            "activity": validated.activity,
            "duration_minutes": validated.duration_minutes,
            "burned_calories": burn_info["burned_calories"],
            "match_type": burn_info["match_type"],
        }
        workouts.append(entry)
        _save_workouts(workouts)

        daily_total = round(
            sum(w["burned_calories"] for w in workouts if w.get("date") == validated.date_str),
            1,
        )

    return {
        "status": "success",
        "workout_entry": entry,
        "daily_total_burned_calories": daily_total,
    }


@mcp.tool()
def get_daily_workouts(date_str: str) -> Dict[str, Any]:
    """Retrieve all logged workouts and cumulative burned calories for a date (DD-MM-YYYY)."""
    try:
        validated = GetDailyWorkoutsArgs(date_str=date_str)
    except ValidationError as err:
        return {
            "status": "error",
            "error_type": "VALIDATION_FAILED",
            "message": f"Invalid arguments for get_daily_workouts: {err}",
        }

    with _FITNESS_FILE_LOCK:
        workouts = _load_workouts()
        days_workouts = [w for w in workouts if w.get("date") == validated.date_str]
        total_burned = round(sum(w.get("burned_calories", 0.0) for w in days_workouts), 1)

    return {
        "date": validated.date_str,
        "workouts_count": len(days_workouts),
        "total_burned_calories": total_burned,
        "workouts": days_workouts,
    }


def clear_daily_workouts(date_str: str) -> Dict[str, Any]:
    """Remove all logged workouts for a given date (DD-MM-YYYY).
    Intentionally NOT exposed as an unguarded MCP tool; called via policy-gated clear_daily_log.
    """
    try:
        validated = GetDailyWorkoutsArgs(date_str=date_str)
    except ValidationError as err:
        return {
            "status": "error",
            "error_type": "VALIDATION_FAILED",
            "message": f"Invalid arguments for clear_daily_workouts: {err}",
        }

    with _FITNESS_FILE_LOCK:
        workouts = _load_workouts()
        removed = [w for w in workouts if w.get("date") == validated.date_str]
        remaining = [w for w in workouts if w.get("date") != validated.date_str]
        removed_burned = round(sum(float(w.get("burned_calories", 0.0)) for w in removed), 1)
        if removed:
            _save_workouts(remaining)

    return {
        "status": "success",
        "cleared_date": validated.date_str,
        "removed_workouts_count": len(removed),
        "removed_burned_calories": removed_burned,
        "remaining_workouts_count": len(remaining),
    }


if __name__ == "__main__":
    mcp.run()
