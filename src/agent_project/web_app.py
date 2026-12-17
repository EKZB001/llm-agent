"""Starlette Web UI & API server for the MacroTrack multimodal AI agent."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from agent_project.agent import run_agent_loop
from agent_project.demo_e2e import BACKUP_TRACE_PATH, replay_backup_demo
from agent_project.fitness_mcp_server import get_daily_workouts, log_workout as mcp_log_workout
from agent_project.graph_agent import run_rag_graph
from agent_project.model_router import discover_available_models, get_default_model
from agent_project.rag_index import LocalRAGIndex, build_or_load_index
from agent_project.tools import (
    clear_daily_log,
    delete_meal_entry,
    log_meal_entry,
    read_daily_log,
)
from agent_project.vision_agent import VisualSandbox, run_visual_control_loop

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_UPLOAD_DIR = PROJECT_ROOT / "traces" / "web_uploads"
ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

_RAG_INDEX_LOCK = threading.Lock()
_CACHED_RAG_INDEX: Optional[LocalRAGIndex] = None


def get_shared_rag_index() -> LocalRAGIndex:
    """Return a cached LocalRAGIndex built once per server process."""
    global _CACHED_RAG_INDEX
    with _RAG_INDEX_LOCK:
        if _CACHED_RAG_INDEX is None:
            _CACHED_RAG_INDEX = build_or_load_index()
        return _CACHED_RAG_INDEX


def _should_route_to_rag(message: str) -> bool:
    """Route knowledge/guideline queries to LangGraph RAG in Auto mode."""
    lower = message.strip().lower()
    action_verbs = (
        "log ",
        "add ",
        "eat ",
        "ate ",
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
    )
    return any(cue in lower for cue in rag_cues)


def _validate_and_save_upload(upload: UploadFile, upload_dir: Path) -> Path:
    """Validate uploaded image extension, size, and binary header before saving."""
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


def _parse_bool(raw_val: Any, default: bool = True) -> bool:
    if raw_val is None:
        return default
    if isinstance(raw_val, bool):
        return raw_val
    return str(raw_val).strip().lower() in {"1", "true", "yes", "on"}


def _validate_date_str(raw_date: Optional[str]) -> str:
    candidate = (raw_date or "").strip()
    if not candidate:
        return datetime.now().strftime("%d-%m-%Y")
    datetime.strptime(candidate, "%d-%m-%Y")
    return candidate


def _extract_meal_info(meal: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize meal fields across tools.py ('name', top-level macros) and VisualSandbox."""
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
    """Persist approved Vision Guard logs directly into MacroTrack's daily JSON logs."""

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
                for info in [_extract_meal_info(m)]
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

        if action_name == "read_daily_log":
            self.executed_actions.append({"action": action_name, "args": args})
            data = read_daily_log(args["date_str"])
            return {"status": "success", "result": {**data, "log_status": data.get("status", "new_day")}}

        if action_name == "log_meal_entry":
            self.executed_actions.append({"action": action_name, "args": args})
            res = log_meal_entry(
                date_str=args["date_str"],
                meal_name=args["meal_name"],
                items=args["items"],
            )
            return {"status": "success", "result": res}

        if action_name == "log_workout":
            self.executed_actions.append({"action": action_name, "args": args})
            res = mcp_log_workout(
                date_str=args["date_str"],
                activity=args["activity"],
                duration_minutes=int(args["duration_minutes"]),
                intensity=str(args.get("intensity", "moderate")),
                user_weight_kg=float(args.get("user_weight_kg", 75.0)),
            )
            return {"status": "success", "result": res}

        if action_name == "get_daily_workouts":
            self.executed_actions.append({"action": action_name, "args": args})
            return {"status": "success", "result": get_daily_workouts(args["date_str"])}

        if action_name == "delete_meal_entry":
            self.executed_actions.append({"action": action_name, "args": args})
            res = delete_meal_entry(date_str=args["date_str"], meal_id=args["meal_id"])
            if res.get("status") != "success":
                return {"status": "error", "message": res.get("message", "Delete failed.")}
            return {"status": "success", "result": res}

        if action_name == "clear_daily_log":
            self.executed_actions.append({"action": action_name, "args": args})
            res = clear_daily_log(date_str=args["date_str"])
            return {"status": "success", "result": res}

        return super().execute(action_name, args)


def _collect_daily_state(date_str: str, vision_sandbox: VisualSandbox) -> Dict[str, Any]:
    """Gather current meals, workouts, and vision logs without double-counting persistent logs."""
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
    protein_g = round(float(log_totals.get("protein", 0.0)) + float(sb_totals.get("protein", 0.0)), 1)
    carbs_g = round(float(log_totals.get("carbs", 0.0)) + float(sb_totals.get("carbs", 0.0)), 1)
    fats_g = round(float(log_totals.get("fats", 0.0)) + float(sb_totals.get("fats", 0.0)), 1)

    return {
        "date_str": date_str,
        "daily_log": meals_data,
        "workouts": workouts_data,
        "vision_sandbox": vision_summary,
        "combined_intake_kcal": intake_kcal,
        "combined_burned_kcal": burned_kcal,
        "combined_net_kcal": round(intake_kcal - burned_kcal, 1),
        "combined_protein_g": protein_g,
        "combined_carbs_g": carbs_g,
        "combined_fats_g": fats_g,
        "combined_meals_count": len(meals_data.get("meals", [])) + sb_meals_count,
        "combined_workouts_count": int(workouts_data.get("workouts_count", 0)) + sb_workouts_count,
    }


def _default_chat_runner(
    *,
    message: str,
    confirm_handler: Callable[[str, Dict[str, Any]], bool],
    model_name: str,
    auto_fallback: bool,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    answer = run_agent_loop(
        user_query=message,
        confirm_handler=confirm_handler,
        model_name=model_name,
        auto_fallback=auto_fallback,
        metadata_out=meta,
        conversation_history=conversation_history,
    )
    return {
        "answer": answer,
        "status": meta.get("status", "COMPLETED"),
        "mode_used": "chat",
        "model_used": meta.get("model_used", model_name),
        "steps": meta.get("steps", 1),
        "prompt_tokens": meta.get("prompt_tokens", 0),
        "completion_tokens": meta.get("completion_tokens", 0),
        "cost_usd": meta.get("cost_usd", 0.0),
        "tool_executions": meta.get("tool_executions", []),
        "blocked_actions": meta.get("blocked_actions", []),
        "citations": [],
    }


def _default_rag_runner(
    *,
    message: str,
    date_str: str,
    model_name: str,
    auto_fallback: bool,
) -> Dict[str, Any]:
    idx = get_shared_rag_index()
    state = run_rag_graph(
        user_query=message,
        target_date=date_str,
        rag_index=idx,
        model_name=model_name,
        auto_fallback=auto_fallback,
    )
    p_tok = int(state.get("total_prompt_tokens", 0))
    c_tok = int(state.get("total_completion_tokens", 0))
    return {
        "answer": state.get("final_answer") or "No response produced.",
        "status": state.get("outcome_status", "COMPLETED"),
        "mode_used": "rag",
        "model_used": state.get("model_used", model_name),
        "steps": len(state.get("step_trace", [])),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": round((p_tok * 0.0000001) + (c_tok * 0.0000004), 6),
        "tool_executions": state.get("tool_observations", []),
        "blocked_actions": [],
        "citations": state.get("verified_citations", []),
    }


def _default_vision_runner(
    *,
    message: str,
    image_path: Path,
    date_str: str,
    sandbox: VisualSandbox,
    confirm_handler: Callable[[str, Dict[str, Any], str], bool],
    model_name: str,
    auto_fallback: bool,
) -> Dict[str, Any]:
    res = run_visual_control_loop(
        user_goal=message,
        image_path=image_path,
        target_date=date_str,
        sandbox=sandbox,
        confirm_handler=confirm_handler,
        model_name=model_name,
        auto_fallback=auto_fallback,
    )
    return {
        "answer": res.get("final_answer", "No response produced."),
        "status": res.get("status", "COMPLETED"),
        "mode_used": "vision",
        "model_used": res.get("model_used", model_name),
        "decision_basis": res.get("decision_basis", ""),
        "steps": res.get("steps", 1),
        "prompt_tokens": res.get("total_prompt_tokens", 0),
        "completion_tokens": res.get("total_completion_tokens", 0),
        "cost_usd": res.get("total_cost_usd", 0.0),
        "tool_executions": res.get("executed_actions", []),
        "blocked_actions": res.get("blocked_actions", []),
        "citations": [],
        "sandbox_state": res.get("sandbox_state"),
    }


def _build_confirmation_details(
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
            info = _extract_meal_info(match)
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
                for info in [_extract_meal_info(m)]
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
        return {
            "action": action,
            "args": args,
            "description": human_desc,
            "target_preview": preview,
        }

    if action == "clear_daily_log":
        totals = day_data.get("daily_totals") or {}
        meal_names = [
            f"{info['meal_name']} ({info['totals']['calories']} kcal, {info['meal_id']})"
            for m in meals
            for info in [_extract_meal_info(m)]
        ]
        human_desc = (
            f"Clear ALL {len(meals)} logged meal(s) from {date_str} "
            f"(total {totals.get('calories', 0)} kcal)?"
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
            },
        }

    return {
        "action": action,
        "args": args,
        "description": desc or f"Authorize sensitive action '{action}' on {date_str}.",
        "target_preview": args,
    }


def create_app(
    *,
    chat_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    rag_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    vision_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    model_discovery_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    upload_dir: Optional[Path] = None,
    confirmation_timeout_s: float = 180.0,
) -> Starlette:
    """Create the Starlette web application with optional injected runners for tests."""
    run_chat = chat_runner or _default_chat_runner
    run_rag = rag_runner or _default_rag_runner
    run_vision = vision_runner or _default_vision_runner
    list_models = model_discovery_fn or discover_available_models
    active_upload_dir = upload_dir or DEFAULT_UPLOAD_DIR

    vision_sandbox = PersistentWebSandbox()
    jobs_lock = threading.Lock()
    jobs: Dict[str, Dict[str, Any]] = {}
    sessions_lock = threading.Lock()
    sessions: Dict[str, List[Dict[str, str]]] = {}
    max_history_messages = 10  # 5 user/assistant exchanges (~150-400 extra tokens)

    async def index_page(request: Any) -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    async def health(request: Any) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "macrotrack-web"})

    async def get_models(request: Any) -> JSONResponse:
        info = await run_in_threadpool(list_models)
        return JSONResponse(info)

    async def get_state(request: Any) -> JSONResponse:
        raw_date = request.query_params.get("date_str")
        try:
            date_str = _validate_date_str(raw_date)
        except ValueError:
            return JSONResponse(
                {"error": "Invalid date_str format. Expected DD-MM-YYYY."},
                status_code=400,
            )
        snapshot = await run_in_threadpool(_collect_daily_state, date_str, vision_sandbox)
        return JSONResponse(snapshot)

    async def post_chat(request: Any) -> JSONResponse:
        try:
            form = await request.form()
        except Exception:
            return JSONResponse({"error": "Invalid multipart form request."}, status_code=400)

        message = str(form.get("message") or "").strip()
        user_display_message = message or "[Uploaded nutrition/workout image]"
        session_id = str(form.get("session_id") or "default").strip()[:64] or "default"
        mode = str(form.get("mode") or "auto").strip().lower()
        model_name = str(form.get("model") or get_default_model()).strip()
        auto_fallback = _parse_bool(form.get("auto_fallback"), default=True)
        try:
            date_str = _validate_date_str(form.get("date_str"))
        except ValueError:
            return JSONResponse(
                {"error": "Invalid date_str format. Expected DD-MM-YYYY."},
                status_code=400,
            )

        if mode not in {"auto", "chat", "rag", "vision"}:
            return JSONResponse({"error": f"Unsupported mode '{mode}'."}, status_code=400)

        upload = form.get("image")
        saved_image_path: Optional[Path] = None
        if isinstance(upload, UploadFile) and (upload.filename or "").strip():
            try:
                saved_image_path = await run_in_threadpool(
                    _validate_and_save_upload, upload, active_upload_dir
                )
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)

        if not message and not saved_image_path:
            return JSONResponse(
                {"error": "Please enter a message or attach a nutrition/workout image."},
                status_code=400,
            )

        if not message and saved_image_path:
            message = (
                "Inspect this nutrition/workout image ONLY (read-only). Extract exact macro values "
                "(per 100g/serving and package size if clearly visible), summarize them clearly, "
                "and ask the user how many grams or servings they ate before logging anything."
            )

        resolved_mode = mode
        if saved_image_path is not None:
            resolved_mode = "vision"
        elif mode in {"auto", "vision"}:
            resolved_mode = "rag" if _should_route_to_rag(message) else "chat"

        with sessions_lock:
            history_snapshot = list(sessions.get(session_id, []))

        job_id = uuid.uuid4().hex[:12]
        job: Dict[str, Any] = {
            "status": "running",
            "ready_event": threading.Event(),
            "confirm_event": threading.Event(),
            "confirm_decision": False,
            "confirmation": None,
            "result": None,
            "error": None,
            "date_str": date_str,
        }
        with jobs_lock:
            jobs[job_id] = job

        def _request_confirmation(action: str, args: Dict[str, Any], desc: str = "") -> bool:
            job["confirmation"] = _build_confirmation_details(
                action=action,
                args=args,
                desc=desc,
                resolved_mode=resolved_mode,
                vision_sandbox=vision_sandbox,
            )
            job["status"] = "needs_confirmation"
            job["confirm_event"].clear()
            job["ready_event"].set()

            got_reply = job["confirm_event"].wait(timeout=confirmation_timeout_s)
            return bool(got_reply and job["confirm_decision"])

        def _worker() -> None:
            t0 = time.time()
            try:
                if resolved_mode == "vision":
                    assert saved_image_path is not None
                    out = run_vision(
                        message=message,
                        image_path=saved_image_path,
                        date_str=date_str,
                        sandbox=vision_sandbox,
                        confirm_handler=lambda a, args, desc: _request_confirmation(a, args, desc),
                        model_name=model_name,
                        auto_fallback=auto_fallback,
                    )
                elif resolved_mode == "rag":
                    out = run_rag(
                        message=message,
                        date_str=date_str,
                        model_name=model_name,
                        auto_fallback=auto_fallback,
                    )
                else:
                    out = run_chat(
                        message=message,
                        confirm_handler=lambda a, args: _request_confirmation(a, args, ""),
                        model_name=model_name,
                        auto_fallback=auto_fallback,
                        conversation_history=history_snapshot,
                    )

                # Store concise sliding-window digest (text-only, never re-sending image bytes)
                answer_text = str(out.get("answer") or "").strip()
                basis_text = str(out.get("decision_basis") or "").strip()
                digest = answer_text
                if resolved_mode == "vision" and basis_text:
                    digest = f"[Vision Label Digest] {answer_text} (Basis: {basis_text})"
                with sessions_lock:
                    hist = sessions.setdefault(session_id, [])
                    hist.append({"role": "user", "content": user_display_message[:500]})
                    hist.append({"role": "assistant", "content": digest[:700]})
                    if len(hist) > max_history_messages:
                        sessions[session_id] = hist[-max_history_messages:]
                    if len(sessions) > 40:
                        oldest_key = next(iter(sessions))
                        if oldest_key != session_id:
                            sessions.pop(oldest_key, None)

                out["latency_s"] = round(time.time() - t0, 3)
                out["requested_model"] = model_name
                out["fallback_triggered"] = out.get("model_used", model_name) != model_name
                out["state_snapshot"] = _collect_daily_state(date_str, vision_sandbox)
                job["result"] = out
                job["status"] = "completed"
            except Exception as exc:
                job["error"] = str(exc)
                job["status"] = "error"
            finally:
                if saved_image_path is not None:
                    saved_image_path.unlink(missing_ok=True)
                job["ready_event"].set()

        threading.Thread(target=_worker, daemon=True).start()
        return await _await_job_transition(job_id, job, jobs, jobs_lock, confirmation_timeout_s)

    async def post_confirm(request: Any) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

        job_id = str(body.get("job_id") or "").strip()
        approved = bool(body.get("approved", False))
        with jobs_lock:
            job = jobs.get(job_id)

        if job is None:
            return JSONResponse({"error": "Confirmation session expired or not found."}, status_code=404)
        if job["status"] != "needs_confirmation":
            return JSONResponse({"error": "No pending confirmation for this session."}, status_code=409)

        job["ready_event"].clear()
        job["confirm_decision"] = approved
        job["status"] = "running"
        job["confirm_event"].set()
        return await _await_job_transition(job_id, job, jobs, jobs_lock, confirmation_timeout_s)

    async def post_replay(request: Any) -> JSONResponse:
        events = await run_in_threadpool(replay_backup_demo, BACKUP_TRACE_PATH)
        return JSONResponse({
            "status": "COMPLETED",
            "mode_used": "offline_replay",
            "trace_file": str(BACKUP_TRACE_PATH.name),
            "events_count": len(events),
            "events": events,
        })

    routes = [
        Route("/", index_page, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/models", get_models, methods=["GET"]),
        Route("/api/state", get_state, methods=["GET"]),
        Route("/api/chat", post_chat, methods=["POST"]),
        Route("/api/confirm", post_confirm, methods=["POST"]),
        Route("/api/replay", post_replay, methods=["POST"]),
    ]
    return Starlette(routes=routes)


async def _await_job_transition(
    job_id: str,
    job: Dict[str, Any],
    jobs: Dict[str, Dict[str, Any]],
    jobs_lock: threading.Lock,
    timeout_s: float,
) -> JSONResponse:
    """Wait for the worker thread to request confirmation, finish, or fail."""
    signaled = await run_in_threadpool(job["ready_event"].wait, timeout_s)
    if not signaled:
        with jobs_lock:
            jobs.pop(job_id, None)
        return JSONResponse({"error": "Agent request timed out."}, status_code=504)

    if job["status"] == "needs_confirmation":
        return JSONResponse({
            "status": "needs_confirmation",
            "job_id": job_id,
            "confirmation": job["confirmation"],
        })

    with jobs_lock:
        jobs.pop(job_id, None)

    if job["status"] == "error":
        return JSONResponse({"error": job["error"] or "Agent execution failed."}, status_code=500)

    return JSONResponse(job["result"])


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the MacroTrack Web Chat UI server.")
    parser.add_argument("--host", default=os.getenv("WEB_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("WEB_PORT", "8000")))
    args = parser.parse_args()

    print(f"MacroTrack Web UI running at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
