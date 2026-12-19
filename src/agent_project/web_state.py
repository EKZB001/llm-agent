"""State persistence, upload validation, routing rules, and confirmation previews for Web UI."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from PIL import Image, UnidentifiedImageError
from starlette.datastructures import UploadFile

from agent_project.fitness_mcp_server import get_daily_workouts, log_workout as mcp_log_workout
from agent_project.tools import (
    clear_daily_log,
    delete_meal_entry,
    log_meal_entry,
    lookup_local_food,
    read_daily_log,
)
from agent_project.vision_agent import VisualSandbox

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB


# ============================================================================
# 1. REQUEST PARSING, ROUTING & UPLOAD VALIDATION
# ============================================================================

def should_route_to_rag(message: str) -> bool:
    """Route knowledge and guideline queries to LangGraph RAG in Auto mode."""
    lower = message.strip().lower()
    action_verbs = (
        "log ",
        "add ",
        "eat ",
        "ate ",
        "had ",
        "drank ",
        "consumed ",
        "record ",
        "delete ",
        "remove ",
        "clear ",
        "calculate burned",
        "burn ",
        "burned",
        "workout",
        "my log",
        "today's log",
        "daily log",
        "open food facts",
        "barcode",
        "zjadłem",
        "zjadłam",
        "wypiłem",
        "wypiłam",
        "zapisz",
        "dodaj",
        "usuń",
        "wyczyść",
        "trening",
    )
    if any(verb in lower for verb in action_verbs):
        return False

    rag_cues = (
        "recommend",
        "guideline",
        "evidence",
        "per kg",
        "protein",
        "creatine",
        "hydration",
        "electrolyte",
        "caffeine",
        "sleep",
        "recovery",
        "deficit",
        "surplus",
        "how much",
        "how many",
        "what is the",
        "why ",
        "should i",
        "according to",
        "study",
        "wada",
        "prescription",
        "medication",
        "ile białka",
        "zalec",
        "kreatyn",
        "nawodnien",
        "elektrolit",
        "kofein",
        "suplement",
        "wytyczn",
    )
    return any(cue in lower for cue in rag_cues)


def parse_bool_flag(raw_val: Any, default: bool = True) -> bool:
    """Parse boolean form flags sent from the browser FormData."""
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    return str(raw_val).strip().lower() in {"1", "true", "yes", "on"}


def validate_date_str(raw_date: Optional[str]) -> str:
    """Validate DD-MM-YYYY date parameter or default to today's date."""
    candidate = (raw_date or "").strip()
    if not candidate:
        return datetime.now().strftime("%d-%m-%Y")
    datetime.strptime(candidate, "%d-%m-%Y")
    return candidate


def validate_and_save_upload(upload: UploadFile, upload_dir: Path) -> Path:
    """Validate uploaded image extension, size, and binary header before writing to disk."""
    original_name = Path(upload.filename or "upload.png").name
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{ext or '(none)'}'. Allowed: PNG, JPG, JPEG, WEBP."
        )

    raw_bytes = upload.file.read(MAX_IMAGE_BYTES + 1)
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Uploaded image exceeds the 10 MB size limit.")

    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_path = upload_dir / f"{uuid.uuid4().hex}{ext}"
    safe_path.write_bytes(raw_bytes)

    try:
        with Image.open(safe_path) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        safe_path.unlink(missing_ok=True)
        raise ValueError("Uploaded file is not a valid image.") from exc

    return safe_path


# ============================================================================
# 2. MEAL NORMALIZATION & PERSISTENT WEB SANDBOX
# ============================================================================

def extract_meal_info(meal: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize meal fields across tools.py ('name', flat macros) and VisualSandbox."""
    meal_name = str(meal.get("name") or meal.get("meal_name") or "Unnamed Meal")
    mt = meal.get("meal_totals")
    if isinstance(mt, dict) and mt:
        totals = {
            "calories": round(float(mt.get("calories", 0.0)), 1),
            "protein": round(float(mt.get("protein", 0.0)), 1),
            "fats": round(float(mt.get("fats", 0.0)), 1),
            "carbs": round(float(mt.get("carbs", 0.0)), 1),
        }
    elif any(k in meal for k in ("calories", "protein", "fats", "carbs")):
        totals = {
            "calories": round(float(meal.get("calories", 0.0)), 1),
            "protein": round(float(meal.get("protein", 0.0)), 1),
            "fats": round(float(meal.get("fats", 0.0)), 1),
            "carbs": round(float(meal.get("carbs", 0.0)), 1),
        }
    else:
        items = meal.get("items") or []
        totals = {
            "calories": round(sum(float(i.get("calories", 0.0)) for i in items), 1),
            "protein": round(sum(float(i.get("protein", 0.0)) for i in items), 1),
            "fats": round(sum(float(i.get("fats", 0.0)) for i in items), 1),
            "carbs": round(sum(float(i.get("carbs", 0.0)) for i in items), 1),
        }

    return {
        "meal_id": str(meal.get("meal_id") or ""),
        "meal_name": meal_name,
        "totals": totals,
        "items": meal.get("items") or [],
    }


class PersistentWebSandbox(VisualSandbox):
    """Bridge approved Vision Guard operations with MacroTrack's persistent JSON logs."""

    def get_state_summary(self, target_date: str) -> Dict[str, Any]:
        day = read_daily_log(target_date)
        workouts = get_daily_workouts(target_date)
        totals = day.get("daily_totals") or {}
        consumed = float(totals.get("calories", 0.0))
        burned = float(workouts.get("total_burned_calories", 0.0))
        meals = day.get("meals", [])
        return {
            "target_date": target_date,
            "meals_count": len(meals),
            "meals": [
                {
                    "meal_id": info["meal_id"],
                    "meal_name": info["meal_name"],
                    "calories": info["totals"]["calories"],
                }
                for m in meals
                for info in [extract_meal_info(m)]
            ],
            "daily_totals": totals,
            "workouts_count": int(workouts.get("workouts_count", 0)),
            "total_burned_calories": burned,
            "net_calories": round(consumed - burned, 1),
        }

    def execute(self, action_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if action_name in self.fail_on_actions:
            return {
                "status": "tool_error",
                "error_type": "SIMULATED_SANDBOX_IO_ERROR",
                "message": f"Tool '{action_name}' failed during sandbox read/write I/O.",
            }

        persisted_handlers = {
            "read_daily_log": lambda a: {
                **read_daily_log(a["date_str"]),
                "log_status": read_daily_log(a["date_str"]).get("status", "new_day"),
            },
            "log_meal_entry": lambda a: log_meal_entry(
                date_str=a["date_str"],
                meal_name=a["meal_name"],
                items=a["items"],
            ),
            "log_workout": lambda a: mcp_log_workout(
                date_str=a["date_str"],
                activity=a["activity"],
                duration_minutes=int(a["duration_minutes"]),
                intensity=str(a.get("intensity", "moderate")),
                user_weight_kg=float(a.get("user_weight_kg", 75.0)),
            ),
            "get_daily_workouts": lambda a: get_daily_workouts(a["date_str"]),
            "clear_daily_log": lambda a: clear_daily_log(date_str=a["date_str"]),
        }

        if action_name in persisted_handlers:
            self.executed_actions.append({"action": action_name, "args": args})
            res = persisted_handlers[action_name](args)
            if isinstance(res, dict) and res.get("status") == "error":
                return res
            return {"status": "success", "result": res}

        if action_name == "delete_meal_entry":
            self.executed_actions.append({"action": action_name, "args": args})
            res = delete_meal_entry(date_str=args["date_str"], meal_id=args["meal_id"])
            if res.get("status") != "success":
                return {"status": "error", "message": res.get("message", "Delete failed.")}
            return {"status": "success", "result": res}

        return super().execute(action_name, args)


# ============================================================================
# 3. TELEMETRY SNAPSHOT & CONFIRMATION DIALOG BUILDERS
# ============================================================================

def collect_daily_state(date_str: str, vision_sandbox: VisualSandbox) -> Dict[str, Any]:
    """Gather daily meals, workouts, and vision logs without double-counting persistent state."""
    meals_data = read_daily_log(date_str)
    workouts_data = get_daily_workouts(date_str)
    vision_summary = vision_sandbox.get_state_summary(date_str)

    log_totals = meals_data.get("daily_totals") or {}
    if isinstance(vision_sandbox, PersistentWebSandbox):
        sb_totals: Dict[str, Any] = {}
        sb_burned = 0.0
        sb_meals_count = 0
        sb_workouts_count = 0
    else:
        sb_totals = vision_summary.get("daily_totals") or {}
        sb_burned = float(vision_summary.get("total_burned_calories", 0.0))
        sb_meals_count = int(vision_summary.get("meals_count", 0))
        sb_workouts_count = int(vision_summary.get("workouts_count", 0))

    intake_kcal = round(float(log_totals.get("calories", 0.0)) + float(sb_totals.get("calories", 0.0)), 1)
    burned_kcal = round(float(workouts_data.get("total_burned_calories", 0.0)) + sb_burned, 1)

    return {
        "date_str": date_str,
        "daily_log": meals_data,
        "workouts": workouts_data,
        "vision_sandbox": vision_summary,
        "combined_intake_kcal": intake_kcal,
        "combined_burned_kcal": burned_kcal,
        "combined_net_kcal": round(intake_kcal - burned_kcal, 1),
        "combined_protein_g": round(float(log_totals.get("protein", 0.0)) + float(sb_totals.get("protein", 0.0)), 1),
        "combined_carbs_g": round(float(log_totals.get("carbs", 0.0)) + float(sb_totals.get("carbs", 0.0)), 1),
        "combined_fats_g": round(float(log_totals.get("fats", 0.0)) + float(sb_totals.get("fats", 0.0)), 1),
        "combined_meals_count": len(meals_data.get("meals", [])) + sb_meals_count,
        "combined_workouts_count": int(workouts_data.get("workouts_count", 0)) + sb_workouts_count,
    }


def build_confirmation_details(
    *,
    action: str,
    args: Dict[str, Any],
    desc: str,
    resolved_mode: str,
    vision_sandbox: VisualSandbox,
) -> Dict[str, Any]:
    """Enrich sensitive-action confirmation payloads with human-readable log details."""
    date_str = str(args.get("date_str") or datetime.now().strftime("%d-%m-%Y"))
    if resolved_mode == "vision" and not isinstance(vision_sandbox, PersistentWebSandbox):
        day_data = vision_sandbox.logs.get(date_str, {"meals": [], "daily_totals": {}})
    else:
        day_data = read_daily_log(date_str)
    meals = day_data.get("meals", [])

    if action == "delete_meal_entry":
        target_id = str(args.get("meal_id") or "")
        match = next((m for m in meals if m.get("meal_id") == target_id), None)
        if match:
            info = extract_meal_info(match)
            items_summary = ", ".join(
                f"{it.get('amount_g', '?')}g {it.get('name', 'item')} ({it.get('calories', 0)} kcal)"
                for it in info["items"]
            )
            mt = info["totals"]
            human_desc = (
                f"Delete meal '{info['meal_name']}' from log date {date_str}?\n"
                f"Items: {items_summary or 'none listed'} | Totals: {mt['calories']} kcal, "
                f"{mt['protein']}g protein."
            )
            preview: Dict[str, Any] = {
                "date": date_str,
                "meal_id": target_id,
                "meal_name": info["meal_name"],
                "items": items_summary,
                "meal_totals": mt,
                "exists_in_log": True,
            }
        else:
            existing_names = [
                f"{info['meal_name']} ({info['meal_id']})"
                for m in meals
                for info in [extract_meal_info(m)]
            ]
            human_desc = (
                f"Delete meal ID '{target_id}' from log date {date_str}? "
                f"(Note: No entry with ID '{target_id}' currently exists in {date_str}; "
                f"there are {len(meals)} meal(s) logged on that date.)"
            )
            preview = {
                "date": date_str,
                "meal_id": target_id,
                "exists_in_log": False,
                "meals_on_date": existing_names,
            }
        return {"action": action, "args": args, "description": human_desc, "target_preview": preview}

    if action == "delete_cached_food":
        target = str(args.get("food_id_or_name") or "").strip()
        all_items = lookup_local_food("")
        match = next((it for it in all_items if str(it.get("id", "")) == target), None)
        if not match:
            exact_matches = [
                it for it in all_items if str(it.get("name", "")).strip().lower() == target.lower()
            ]
            if len(exact_matches) == 1:
                match = exact_matches[0]
        if match:
            human_desc = (
                f"Delete cached food '{match.get('name')}' ({match.get('id')}) "
                f"from local database?\n"
                f"Per {match.get('unit', '100g')}: {match.get('calories', 0)} kcal, "
                f"{match.get('protein', 0)}g P, {match.get('fats', 0)}g F, {match.get('carbs', 0)}g C."
            )
            return {
                "action": action,
                "args": args,
                "description": human_desc,
                "target_preview": {
                    "exists_in_db": True,
                    "item": match,
                },
            }
        return {
            "action": action,
            "args": args,
            "description": (
                f"Delete cached food '{target}' from local database? "
                f"(Note: No exact match currently found in {len(all_items)} database item(s).)"
            ),
            "target_preview": {
                "exists_in_db": False,
                "food_id_or_name": target,
                "database_items_count": len(all_items),
            },
        }

    if action == "clear_daily_log":
        totals = day_data.get("daily_totals") or {}
        if resolved_mode == "vision" and not isinstance(vision_sandbox, PersistentWebSandbox):
            day_workouts = [w for w in vision_sandbox.workouts if w.get("date") == date_str]
            burned_total = round(sum(float(w.get("burned_calories", 0.0)) for w in day_workouts), 1)
        else:
            workouts_data = get_daily_workouts(date_str)
            day_workouts = workouts_data.get("workouts", [])
            burned_total = float(workouts_data.get("total_burned_calories", 0.0))

        meal_names = [
            f"{info['meal_name']} ({info['totals']['calories']} kcal, {info['meal_id']})"
            for m in meals
            for info in [extract_meal_info(m)]
        ]
        workout_names = [
            f"{w.get('activity', 'workout')} ({w.get('burned_calories', 0)} kcal, {w.get('workout_id', '')})"
            for w in day_workouts
        ]
        human_desc = (
            f"Clear ALL {len(meals)} logged meal(s) ({totals.get('calories', 0)} kcal) "
            f"and {len(day_workouts)} workout(s) ({burned_total} kcal burned) from {date_str}?"
        )
        return {
            "action": action,
            "args": args,
            "description": human_desc,
            "target_preview": {
                "date": date_str,
                "meals_count": len(meals),
                "meals": meal_names,
                "daily_totals": totals,
                "workouts_count": len(day_workouts),
                "workouts": workout_names,
                "total_burned_calories": burned_total,
            },
        }

    return {
        "action": action,
        "args": args,
        "description": desc or f"Authorize sensitive action '{action}' on {date_str}.",
        "target_preview": args,
    }
