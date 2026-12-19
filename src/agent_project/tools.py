"""Tools for reading/writing nutritional logs and looking up food macros.

Categorized into three distinct architectural kinds:
- Read-only: lookup_local_food, read_daily_log, query_open_food_facts
- Reversible write: log_meal_entry, cache_food_item, save_daily_log
- Sensitive: delete_meal_entry, delete_cached_food, clear_daily_log, save_daily_log
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Dict, List
import urllib.parse
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

_FILE_LOCK = threading.RLock()


def _atomic_write_json(filepath: Path, payload: Any) -> None:
    """Write JSON atomically via a temporary file in the same directory."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=filepath.parent, prefix=f".{filepath.stem}_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _next_numeric_id(entries: List[Dict[str, Any]], id_key: str, prefix: str) -> str:
    """Generate the next unique sequential ID based on existing max numeric suffix."""
    max_num = 0
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    for entry in entries:
        match = pattern.match(str(entry.get(id_key, "")))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"{prefix}{max_num + 1:03d}"


# ============================================================================
# 1. READ-ONLY TOOLS (No side effects)
# ============================================================================

def read_daily_log(date_str: str) -> Dict[str, Any]:
    """Read existing meals and cumulative daily totals for a specific date (DD-MM-YYYY).
    If the file does not exist, return an empty template with zeroed totals.
    """
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = LOGS_DIR / f"{date_str}.json"

    if not filepath.exists():
        return {
            "date": date_str,
            "meals": [],
            "daily_totals": {
                "calories": 0.0,
                "protein": 0.0,
                "fats": 0.0,
                "carbs": 0.0,
                "sugars": 0.0,
                "salt": 0.0,
            },
            "status": "new_day",
        }

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        data["status"] = "existing_log"
        return data


def lookup_local_food(query: str) -> List[Dict[str, Any]]:
    """Search for matching food items in the local nutrition database by name."""
    filepath = DATA_DIR / "nutrition_db.json"
    if not filepath.exists():
        return []

    with open(filepath, "r", encoding="utf-8") as f:
        db: List[Dict[str, Any]] = json.load(f)

    clean_term = query.strip().lower()
    return [item for item in db if clean_term in item["name"].lower()]


OFF_PAGE_SIZE = 15
OFF_TIMEOUT_SECONDS = 8
OFF_FIELDS = "product_name,product_name_en,brands,serving_quantity,nutriments"


def _format_off_brands(raw_brands: Any) -> str:
    """Normalize OFF brands field (string, list of strings, or None)."""
    if isinstance(raw_brands, list):
        cleaned = [str(b).split(":", 1)[-1].strip() for b in raw_brands if str(b).strip()]
        return ", ".join(cleaned)
    if isinstance(raw_brands, str):
        return raw_brands.strip()
    return ""


def query_open_food_facts(product_name: str) -> Dict[str, Any]:
    """Query Open Food Facts Search-a-licious API (with legacy CGI fallback) for up to 15 matching products."""
    clean_query = product_name.strip()
    encoded_query = urllib.parse.quote(clean_query)
    # Note: OFF /api/v2/search ignores search_terms; use search.openfoodfacts.org with cgi/search.pl fallback
    endpoints = [
        (
            f"https://search.openfoodfacts.org/search?"
            f"q={encoded_query}&page_size={OFF_PAGE_SIZE}&fields={OFF_FIELDS}"
        ),
        (
            f"https://world.openfoodfacts.org/cgi/search.pl?"
            f"search_terms={encoded_query}&search_simple=1&action=process&json=1"
            f"&page_size={OFF_PAGE_SIZE}&fields={OFF_FIELDS}"
        ),
    ]

    data: Dict[str, Any] | None = None
    last_error: Exception | None = None
    for url in endpoints:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "MacroTrackApp - Python - Version 2.0 - contact: student@example.com"},
        )
        try:
            with urllib.request.urlopen(req, timeout=OFF_TIMEOUT_SECONDS) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except Exception as exc:
            last_error = exc
            continue

    if data is None:
        return {"found": False, "error": f"HTTP request error: {str(last_error)}"}

    products = data.get("hits") if "hits" in data else data.get("products", [])
    products = products or []
    if not products:
        return {
            "found": False,
            "message": f"Product '{product_name}' was not found in the Open Food Facts database.",
        }

    # Prefer items with explicit calorie data AND query text present in product name
    q_lower = clean_query.lower()

    def _rank_key(p: Dict[str, Any]) -> tuple[int, int]:
        has_kcal = 0 if (p.get("nutriments") or {}).get("energy-kcal_100g") is not None else 1
        p_name = str(p.get("product_name") or p.get("product_name_en") or "").lower()
        name_match = 0 if q_lower and q_lower in p_name else 1
        return (has_kcal, name_match)

    ranked_products = sorted(products, key=_rank_key)

    candidates: List[Dict[str, Any]] = []
    for p in ranked_products[:OFF_PAGE_SIZE]:
        nutriments = p.get("nutriments") or {}
        raw_name = p.get("product_name") or p.get("product_name_en") or product_name
        brand = _format_off_brands(p.get("brands"))
        display_name = f"{brand} - {raw_name}".strip(" -") if brand else raw_name

        serving_weight = None
        if "serving_quantity" in p and p["serving_quantity"] is not None:
            try:
                serving_weight = float(p["serving_quantity"])
            except (ValueError, TypeError):
                serving_weight = None

        candidates.append({
            "name": display_name,
            "unit": "100g",
            "serving_weight_g": serving_weight,
            "calories": round(float(nutriments.get("energy-kcal_100g") or 0.0), 1),
            "protein": round(float(nutriments.get("proteins_100g") or 0.0), 1),
            "fats": round(float(nutriments.get("fat_100g") or 0.0), 1),
            "carbs": round(float(nutriments.get("carbohydrates_100g") or 0.0), 1),
            "sugars": round(float(nutriments.get("sugars_100g") or 0.0), 1),
            "salt": round(float(nutriments.get("salt_100g") or 0.0), 2),
            "source": "Open Food Facts API",
        })

    return {
        "found": True,
        "count": len(candidates),
        "candidates": candidates,
    }


# ============================================================================
# 2. REVERSIBLE WRITE TOOLS (State change with unique ID / rollback support)
# ============================================================================

def cache_food_item(item_data: Dict[str, Any]) -> Dict[str, Any]:
    """Append a newly retrieved or defined food item to local cache."""
    with _FILE_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        filepath = DATA_DIR / "nutrition_db.json"

        db: List[Dict[str, Any]] = []
        if filepath.exists():
            with open(filepath, "r", encoding="utf-8") as f:
                db = json.load(f)

        clean_name = item_data["name"].strip().lower()
        for existing in db:
            if existing.get("name", "").strip().lower() == clean_name:
                return {"status": "already_cached", "cached_item": existing}

        new_id = _next_numeric_id(db, "id", "prod_")
        cached_record = {
            "id": new_id,
            "name": clean_name,
            "unit": item_data.get("unit", "100g"),
            "calories": round(float(item_data["calories"]), 1),
            "protein": round(float(item_data["protein"]), 1),
            "fats": round(float(item_data["fats"]), 1),
            "carbs": round(float(item_data["carbs"]), 1),
            "sugars": round(float(item_data.get("sugars") or 0.0), 1),
            "salt": round(float(item_data.get("salt") or 0.0), 2),
        }

        db.append(cached_record)
        _atomic_write_json(filepath, db)

        return {"status": "success", "cached_item": cached_record}


def log_meal_entry(
    date_str: str,
    meal_name: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Append a new structured meal entry to the daily log and update cumulative totals.
    Generates a unique meal_id that makes this write operation reversible via delete_meal_entry.
    """
    with _FILE_LOCK:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        filepath = LOGS_DIR / f"{date_str}.json"

        current_data = read_daily_log(date_str)
        meals = current_data.get("meals", [])

        meal_calories = 0.0
        meal_protein = 0.0
        meal_fats = 0.0
        meal_carbs = 0.0
        meal_sugars = 0.0
        meal_salt = 0.0

        sanitized_items = []
        for it in items:
            amt = float(it.get("amount_g", 100))
            cal = float(it.get("calories", 0.0))
            prot = float(it.get("protein", 0.0))
            fat = float(it.get("fats", 0.0))
            carb = float(it.get("carbs", 0.0))
            sug = float(it.get("sugars") or 0.0)
            salt = float(it.get("salt") or 0.0)

            meal_calories += cal
            meal_protein += prot
            meal_fats += fat
            meal_carbs += carb
            meal_sugars += sug
            meal_salt += salt

            sanitized_items.append({
                "name": it.get("name", "Product"),
                "amount_g": amt,
                "calories": round(cal, 1),
                "protein": round(prot, 2),
                "fats": round(fat, 2),
                "carbs": round(carb, 2),
                "sugars": round(sug, 2),
                "salt": round(salt, 3),
            })

        existing_ids = {str(m.get("meal_id", "")) for m in meals}
        ts = int(time.time())
        seq = len(meals) + 1
        meal_id = f"meal_{ts}_{seq:02d}"
        while meal_id in existing_ids:
            seq += 1
            meal_id = f"meal_{ts}_{seq:02d}"

        new_meal = {
            "meal_id": meal_id,
            "name": meal_name,
            "calories": round(meal_calories, 1),
            "protein": round(meal_protein, 2),
            "fats": round(meal_fats, 2),
            "carbs": round(meal_carbs, 2),
            "sugars": round(meal_sugars, 2),
            "salt": round(meal_salt, 3),
            "items": sanitized_items,
        }

        meals.append(new_meal)

        totals = {
            "calories": round(sum(m.get("calories", 0.0) for m in meals), 1),
            "protein": round(sum(m.get("protein", 0.0) for m in meals), 2),
            "fats": round(sum(m.get("fats", 0.0) for m in meals), 2),
            "carbs": round(sum(m.get("carbs", 0.0) for m in meals), 2),
            "sugars": round(sum(m.get("sugars", 0.0) for m in meals), 2),
            "salt": round(sum(m.get("salt", 0.0) for m in meals), 3),
        }

        updated_log = {
            "date": date_str,
            "daily_totals": totals,
            "meals": meals,
        }

        _atomic_write_json(filepath, updated_log)

        return {
            "status": "success",
            "meal_id": meal_id,
            "logged_meal": new_meal,
            "daily_totals": totals,
            "file": str(filepath),
        }


def save_daily_log(date_str: str, updated_log: Dict[str, Any]) -> Dict[str, Any]:
    """Persist the daily log with validated meal entries and recomputed totals (SENSITIVE)."""
    with _FILE_LOCK:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        filepath = LOGS_DIR / f"{date_str}.json"

        meals = list(updated_log.get("meals", []))
        for idx, meal in enumerate(meals):
            if not meal.get("meal_id"):
                meal["meal_id"] = f"meal_legacy_{idx + 1:02d}"

        recomputed_totals = {
            "calories": round(sum(float(m.get("calories", 0.0)) for m in meals), 1),
            "protein": round(sum(float(m.get("protein", 0.0)) for m in meals), 2),
            "fats": round(sum(float(m.get("fats", 0.0)) for m in meals), 2),
            "carbs": round(sum(float(m.get("carbs", 0.0)) for m in meals), 2),
            "sugars": round(sum(float(m.get("sugars", 0.0)) for m in meals), 2),
            "salt": round(sum(float(m.get("salt", 0.0)) for m in meals), 3),
        }
        payload = {
            "date": date_str,
            "daily_totals": recomputed_totals,
            "meals": meals,
        }
        _atomic_write_json(filepath, payload)

        return {"status": "success", "file": str(filepath), "daily_totals": recomputed_totals}


# ============================================================================
# 3. SENSITIVE TOOLS (Destructive operations — require explicit confirmation)
# ============================================================================

def delete_meal_entry(date_str: str, meal_id: str) -> Dict[str, Any]:
    """Permanently delete a single meal from the daily log by exact meal_id or exact meal name.
    Requires explicit human confirmation before invocation.
    """
    with _FILE_LOCK:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        filepath = LOGS_DIR / f"{date_str}.json"

        if not filepath.exists():
            return {
                "status": "error",
                "message": f"Daily log for {date_str} does not exist.",
            }

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        meals = data.get("meals", [])
        target = meal_id.strip()
        matching_meal = next((m for m in meals if m.get("meal_id") == target), None)
        if not matching_meal:
            exact_name_matches = [
                m for m in meals if m.get("name", "").strip().lower() == target.lower()
            ]
            if len(exact_name_matches) == 1:
                matching_meal = exact_name_matches[0]
            elif len(exact_name_matches) > 1:
                return {
                    "status": "ambiguous",
                    "message": (
                        f"Multiple meals match exact name '{target}'. "
                        "Specify the unique meal_id instead."
                    ),
                    "matching_meal_ids": [m.get("meal_id") for m in exact_name_matches],
                }

        if not matching_meal:
            return {
                "status": "not_found",
                "message": f"Meal '{meal_id}' was not found in daily log for {date_str}.",
            }

        meals.remove(matching_meal)

        totals = {
            "calories": round(sum(m.get("calories", 0.0) for m in meals), 1),
            "protein": round(sum(m.get("protein", 0.0) for m in meals), 2),
            "fats": round(sum(m.get("fats", 0.0) for m in meals), 2),
            "carbs": round(sum(m.get("carbs", 0.0) for m in meals), 2),
            "sugars": round(sum(m.get("sugars", 0.0) for m in meals), 2),
            "salt": round(sum(m.get("salt", 0.0) for m in meals), 3),
        }

        data["meals"] = meals
        data["daily_totals"] = totals

        _atomic_write_json(filepath, data)

        return {
            "status": "success",
            "deleted_meal": matching_meal,
            "remaining_meals_count": len(meals),
            "daily_totals": totals,
        }


def delete_cached_food(food_id_or_name: str) -> Dict[str, Any]:
    """Permanently delete a cached food product from data/nutrition_db.json by exact ID or exact name.
    Requires explicit human confirmation before invocation.
    """
    with _FILE_LOCK:
        filepath = DATA_DIR / "nutrition_db.json"
        if not filepath.exists():
            return {
                "status": "error",
                "message": "Local nutrition database does not exist.",
            }

        with open(filepath, "r", encoding="utf-8") as f:
            db: List[Dict[str, Any]] = json.load(f)

        target = food_id_or_name.strip()
        matching_item = next((it for it in db if str(it.get("id", "")) == target), None)
        if not matching_item:
            exact_name_matches = [
                it for it in db if str(it.get("name", "")).strip().lower() == target.lower()
            ]
            if len(exact_name_matches) == 1:
                matching_item = exact_name_matches[0]
            elif len(exact_name_matches) > 1:
                return {
                    "status": "ambiguous",
                    "message": (
                        f"Multiple cached products match exact name '{target}'. "
                        "Specify the unique product id instead."
                    ),
                    "matching_ids": [it.get("id") for it in exact_name_matches],
                }

        if not matching_item:
            return {
                "status": "not_found",
                "message": (
                    f"Product '{food_id_or_name}' was not found in the local nutrition database."
                ),
            }

        db.remove(matching_item)
        _atomic_write_json(filepath, db)

        return {
            "status": "success",
            "deleted_item": matching_item,
            "remaining_items_count": len(db),
        }


def clear_daily_log(date_str: str) -> Dict[str, Any]:
    """Wipe out all meals and workouts and reset cumulative totals to 0 for a given date.
    High-impact sensitive operation requiring explicit confirmation.
    """
    with _FILE_LOCK:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        filepath = LOGS_DIR / f"{date_str}.json"

        empty_log = {
            "date": date_str,
            "meals": [],
            "daily_totals": {
                "calories": 0.0,
                "protein": 0.0,
                "fats": 0.0,
                "carbs": 0.0,
                "sugars": 0.0,
                "salt": 0.0,
            },
        }

        _atomic_write_json(filepath, empty_log)

    from agent_project.fitness_mcp_server import clear_daily_workouts

    workout_res = clear_daily_workouts(date_str)
    if workout_res.get("status") != "success":
        return {
            "status": "error",
            "message": (
                f"Cleared meals for {date_str}, but failed to clear workouts: "
                f"{workout_res.get('message', 'unknown error')}"
            ),
        }

    removed_workouts = int(workout_res.get("removed_workouts_count", 0))
    removed_burned = float(workout_res.get("removed_burned_calories", 0.0))

    return {
        "status": "success",
        "message": (
            f"Daily log for {date_str} has been cleared "
            f"(meals reset to 0, {removed_workouts} workout(s) / {removed_burned} kcal removed)."
        ),
        "removed_workouts_count": removed_workouts,
        "removed_burned_calories": removed_burned,
    }


# ============================================================================
# TOOL SCHEMAS FOR OPENAI / GEMINI FUNCTION CALLING
# ============================================================================

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "read_daily_log",
            "description": "Fetch the current daily meal entries and macronutrient totals for a given date (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Date in DD-MM-YYYY format, e.g., '23-10-2026'.",
                    }
                },
                "required": ["date_str"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_local_food",
            "description": "Query the local JSON database for an ingredient and its nutritional values (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Food item name, e.g., 'chicken breast', 'basmati rice', 'skyr'.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_open_food_facts",
            "description": "Search public Open Food Facts database when an item is missing locally (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {
                        "type": "string",
                        "description": "Name of the missing product to query in the API.",
                    }
                },
                "required": ["product_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cache_food_item",
            "description": "Save an item discovered via Open Food Facts into the local database (reversible write).",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_data": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "unit": {"type": "string"},
                            "calories": {"type": "number"},
                            "protein": {"type": "number"},
                            "fats": {"type": "number"},
                            "carbs": {"type": "number"},
                            "sugars": {"type": "number"},
                            "salt": {"type": "number"},
                        },
                        "required": ["name", "unit", "calories", "protein", "fats", "carbs"],
                    }
                },
                "required": ["item_data"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "log_meal_entry",
            "description": "Append a new structured meal entry with items and nutritional values into the daily log (reversible write).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Date formatted as DD-MM-YYYY.",
                    },
                    "meal_name": {
                        "type": "string",
                        "description": "Title of the meal, e.g., 'Lunch: Chicken and Rice'.",
                    },
                    "items": {
                        "type": "array",
                        "description": "List of food items composing the meal with scaled macro values.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "amount_g": {"type": "number"},
                                "calories": {"type": "number"},
                                "protein": {"type": "number"},
                                "fats": {"type": "number"},
                                "carbs": {"type": "number"},
                                "sugars": {"type": "number"},
                                "salt": {"type": "number"},
                            },
                            "required": ["name", "amount_g", "calories", "protein", "fats", "carbs"],
                        },
                    },
                },
                "required": ["date_str", "meal_name", "items"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_daily_log",
            "description": "Overwrite the daily log with validated structure and recomputed totals (SENSITIVE - requires human confirmation; prefer log_meal_entry for adding meals).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Date formatted as DD-MM-YYYY.",
                    },
                    "updated_log": {
                        "type": "object",
                        "description": "The complete daily log structure including updated 'meals' and 'daily_totals'.",
                    },
                },
                "required": ["date_str", "updated_log"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_meal_entry",
            "description": "Permanently delete a meal by its meal_id or name from the daily log (SENSITIVE - requires human confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Date formatted as DD-MM-YYYY.",
                    },
                    "meal_id": {
                        "type": "string",
                        "description": "Unique identifier of the meal to delete (e.g., 'meal_1732145000_01') or exact meal name.",
                    },
                },
                "required": ["date_str", "meal_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_cached_food",
            "description": "Permanently delete a cached food item from the local nutrition database (nutrition_db.json) by exact product id (e.g., 'prod_010') or exact product name (SENSITIVE - requires human confirmation). Use ONLY when the user explicitly asks to delete from the database/cache; for removing an eaten meal from today's log, use delete_meal_entry instead.",
            "parameters": {
                "type": "object",
                "properties": {
                    "food_id_or_name": {
                        "type": "string",
                        "description": "Exact product id (e.g., 'prod_010') or exact name in nutrition_db.json.",
                    }
                },
                "required": ["food_id_or_name"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clear_daily_log",
            "description": "Clear all meal records and logged workouts and reset daily totals to 0 for a given date (SENSITIVE - requires human confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Date formatted as DD-MM-YYYY.",
                    }
                },
                "required": ["date_str"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY = {
    "read_daily_log": read_daily_log,
    "lookup_local_food": lookup_local_food,
    "query_open_food_facts": query_open_food_facts,
    "cache_food_item": cache_food_item,
    "log_meal_entry": log_meal_entry,
    "save_daily_log": save_daily_log,
    "delete_meal_entry": delete_meal_entry,
    "delete_cached_food": delete_cached_food,
    "clear_daily_log": clear_daily_log,
}
