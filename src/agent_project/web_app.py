"""Starlette Web UI & API server for the MacroTrack multimodal AI agent."""

from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import uuid

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_project.agent import run_agent_loop
from agent_project.demo_e2e import BACKUP_TRACE_PATH, replay_backup_demo
from agent_project.graph_agent import run_rag_graph
from agent_project.mcp_client import create_hybrid_mcp_hub
from agent_project.model_router import discover_available_models, get_default_model
from agent_project.tracing import calculate_cost
from agent_project.unified_agent import get_shared_rag_index, run_unified_agent
from agent_project.vision_agent import VisualSandbox, run_visual_control_loop
from agent_project.web_state import (
    PersistentWebSandbox,
    build_confirmation_details,
    collect_daily_state,
    parse_bool_flag,
    should_route_to_rag,
    validate_and_save_upload,
    validate_date_str,
)

# Backward-compatible re-exports for existing imports/tests
_build_confirmation_details = build_confirmation_details

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_UPLOAD_DIR = PROJECT_ROOT / "traces" / "web_uploads"
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._:/@+-]{1,160}$")

# ============================================================================
# 1. DEFAULT AGENT RUNNERS (Unified default + legacy runners for tests/CLI)
# ============================================================================

def _default_unified_runner(
    *,
    message: str,
    date_str: str,
    image_path: Optional[Path],
    confirm_handler: Callable[[str, Dict[str, Any]], bool],
    clarification_handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    model_name: str,
    auto_fallback: bool,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    return run_unified_agent(
        user_query=message,
        target_date=date_str,
        image_path=image_path,
        confirm_handler=confirm_handler,
        clarification_handler=clarification_handler,
        conversation_history=conversation_history,
        rag_index=get_shared_rag_index(),
        model_name=model_name,
        auto_fallback=auto_fallback,
    )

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
        hub=create_hybrid_mcp_hub(),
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
    used_model = state.get("model_used", model_name)
    return {
        "answer": state.get("final_answer") or "No response produced.",
        "status": state.get("outcome_status", "COMPLETED"),
        "mode_used": "rag",
        "model_used": used_model,
        "steps": len(state.get("step_trace", [])),
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "cost_usd": calculate_cost(p_tok, c_tok, model_name=used_model),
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


# ============================================================================
# 2. JOB COORDINATION & STARLETTE APPLICATION FACTORY
# ============================================================================

async def _await_job_transition(
    job_id: str,
    job: Dict[str, Any],
    jobs: Dict[str, Dict[str, Any]],
    jobs_lock: threading.Lock,
    timeout_s: float,
) -> JSONResponse:
    """Wait for the worker thread to request confirmation/clarification, finish, or fail."""
    signaled = await run_in_threadpool(job["ready_event"].wait, timeout_s)
    if not signaled:
        with jobs_lock:
            job["abandoned"] = True
            job["confirm_decision"] = False
            job["clarify_decision"] = {"choice": "skip"}
            jobs.pop(job_id, None)
        job["confirm_event"].set()
        job["clarify_event"].set()
        return JSONResponse({"error": "Agent request timed out."}, status_code=504)

    with jobs_lock:
        status = job["status"]
        confirmation = job["confirmation"]
        clarification = job["clarification"]
        error_msg = job["error"]
        result = job["result"]
        if status not in {"needs_confirmation", "needs_clarification"}:
            jobs.pop(job_id, None)

    if status == "needs_confirmation":
        return JSONResponse({
            "status": "needs_confirmation",
            "job_id": job_id,
            "confirmation": confirmation,
        })

    if status == "needs_clarification":
        return JSONResponse({
            "status": "needs_clarification",
            "job_id": job_id,
            "clarification": clarification,
        })

    if status == "error":
        return JSONResponse({"error": error_msg or "Agent execution failed."}, status_code=500)

    return JSONResponse(result)


def create_app(
    *,
    unified_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    chat_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    rag_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    vision_runner: Optional[Callable[..., Dict[str, Any]]] = None,
    model_discovery_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    upload_dir: Optional[Path] = None,
    confirmation_timeout_s: float = 180.0,
) -> Starlette:
    """Create the Starlette web application with optional injected runners for tests."""
    has_legacy_overrides = any(r is not None for r in (chat_runner, rag_runner, vision_runner))
    run_unified = unified_runner or _default_unified_runner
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
    max_history_messages = 10  # Keep last 5 user/assistant exchanges (~150-400 extra tokens)

    async def index_page(request: Any) -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    async def health(request: Any) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "macrotrack-web"})

    async def get_models(request: Any) -> JSONResponse:
        return JSONResponse(await run_in_threadpool(list_models))

    async def get_state(request: Any) -> JSONResponse:
        try:
            date_str = validate_date_str(request.query_params.get("date_str"))
        except ValueError:
            return JSONResponse({"error": "Invalid date_str format. Expected DD-MM-YYYY."}, status_code=400)
        return JSONResponse(await run_in_threadpool(collect_daily_state, date_str, vision_sandbox))

    async def post_chat(request: Any) -> JSONResponse:
        try:
            form = await request.form()
        except Exception:
            return JSONResponse({"error": "Invalid multipart form request."}, status_code=400)

        message = str(form.get("message") or "").strip()
        user_display_message = message or "[Uploaded nutrition/workout image]"
        session_id = str(form.get("session_id") or "default").strip()[:64] or "default"
        mode = str(form.get("mode") or "unified").strip().lower()
        model_name = str(form.get("model") or get_default_model()).strip()
        if not _MODEL_ID_RE.match(model_name):
            return JSONResponse({"error": "Invalid model identifier."}, status_code=400)
        auto_fallback = parse_bool_flag(form.get("auto_fallback"), default=True)

        try:
            date_str = validate_date_str(form.get("date_str"))
        except ValueError:
            return JSONResponse({"error": "Invalid date_str format. Expected DD-MM-YYYY."}, status_code=400)

        if mode not in {"unified", "auto", "chat", "rag", "vision"}:
            return JSONResponse({"error": f"Unsupported mode '{mode}'."}, status_code=400)

        upload = form.get("image")
        saved_image_path: Optional[Path] = None
        if isinstance(upload, UploadFile) and (upload.filename or "").strip():
            try:
                saved_image_path = await run_in_threadpool(
                    validate_and_save_upload, upload, active_upload_dir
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

        if mode == "unified" or (mode == "auto" and not has_legacy_overrides):
            resolved_mode = "unified"
        else:
            resolved_mode = mode
            if saved_image_path is not None:
                resolved_mode = "vision"
            elif mode in {"auto", "vision"}:
                resolved_mode = "rag" if should_route_to_rag(message) else "chat"

        with sessions_lock:
            history_snapshot = list(sessions.get(session_id, []))

        job_id = uuid.uuid4().hex[:12]
        clarify_upload_paths: List[Path] = []
        job: Dict[str, Any] = {
            "status": "running",
            "ready_event": threading.Event(),
            "confirm_event": threading.Event(),
            "confirm_decision": False,
            "clarify_event": threading.Event(),
            "clarify_decision": {"choice": "skip"},
            "clarify_upload_paths": clarify_upload_paths,
            "abandoned": False,
            "confirmation": None,
            "clarification": None,
            "result": None,
            "error": None,
        }
        with jobs_lock:
            jobs[job_id] = job

        def _request_confirmation(action: str, args: Dict[str, Any], desc: str = "") -> bool:
            details = build_confirmation_details(
                action=action,
                args=args,
                desc=desc,
                resolved_mode=resolved_mode,
                vision_sandbox=vision_sandbox,
            )
            with jobs_lock:
                if job["abandoned"]:
                    return False
                job["confirmation"] = details
                job["status"] = "needs_confirmation"
                job["confirm_event"].clear()
            job["ready_event"].set()

            got_reply = job["confirm_event"].wait(timeout=confirmation_timeout_s)
            with jobs_lock:
                if not got_reply or job["abandoned"]:
                    job["abandoned"] = True
                    jobs.pop(job_id, None)
                    return False
                return bool(job["confirm_decision"])

        def _request_clarification(payload: Dict[str, Any]) -> Dict[str, Any]:
            with jobs_lock:
                if job["abandoned"]:
                    return {"choice": "skip"}
                job["clarification"] = payload
                job["status"] = "needs_clarification"
                job["clarify_event"].clear()
            job["ready_event"].set()

            got_reply = job["clarify_event"].wait(timeout=confirmation_timeout_s)
            with jobs_lock:
                if not got_reply or job["abandoned"]:
                    job["abandoned"] = True
                    jobs.pop(job_id, None)
                    return {"choice": "skip"}
                return dict(job["clarify_decision"] or {"choice": "skip"})

        def _record_session_digest(out: Dict[str, Any]) -> None:
            answer_text = str(out.get("answer") or "").strip()
            basis_text = str(out.get("decision_basis") or "").strip()
            tool_notes: List[str] = []
            for exec_rec in out.get("tool_executions") or []:
                if not isinstance(exec_rec, dict):
                    continue
                t_name = exec_rec.get("tool_name")
                t_out = exec_rec.get("output")
                if not isinstance(t_out, dict) or t_out.get("status") != "success":
                    continue
                inner = t_out.get("result")
                if not isinstance(inner, dict):
                    continue
                if t_name == "cache_food_item" and isinstance(inner.get("cached_item"), dict):
                    ci = inner["cached_item"]
                    tool_notes.append(f"[Cached DB item: {ci.get('id')} \"{ci.get('name')}\"]")
                elif t_name == "log_meal_entry" and inner.get("meal_id"):
                    meal = inner.get("logged_meal") or {}
                    tool_notes.append(f"[Logged meal: {inner.get('meal_id')} \"{meal.get('name', '')}\"]")
                elif t_name == "log_workout" and isinstance(inner.get("workout_entry"), dict):
                    we = inner["workout_entry"]
                    tool_notes.append(
                        f"[Logged workout: {we.get('workout_id')} {we.get('activity')} "
                        f"({we.get('burned_calories')} kcal)]"
                    )

            notes_suffix = (" " + " ".join(tool_notes)) if tool_notes else ""
            digest = (
                f"[Vision Label Digest] {answer_text} (Basis: {basis_text})"
                if resolved_mode == "vision" and basis_text
                else (
                    f"[Vision Turn] {answer_text}{notes_suffix}"
                    if resolved_mode == "unified" and saved_image_path is not None
                    else f"{answer_text}{notes_suffix}"
                )
            )
            with sessions_lock:
                hist = sessions.setdefault(session_id, [])
                hist.append({"role": "user", "content": user_display_message[:500]})
                hist.append({"role": "assistant", "content": digest[:1200]})
                if len(hist) > max_history_messages:
                    sessions[session_id] = hist[-max_history_messages:]
                if len(sessions) > 40:
                    oldest = next(iter(sessions))
                    if oldest != session_id:
                        sessions.pop(oldest, None)

        def _worker() -> None:
            t0 = time.time()
            try:
                if resolved_mode == "unified":
                    unified_kwargs: Dict[str, Any] = {
                        "message": message,
                        "date_str": date_str,
                        "image_path": saved_image_path,
                        "confirm_handler": lambda a, args: _request_confirmation(a, args, ""),
                        "model_name": model_name,
                        "auto_fallback": auto_fallback,
                        "conversation_history": history_snapshot,
                    }
                    try:
                        sig = inspect.signature(run_unified)
                        accepts_clarify = "clarification_handler" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                    except (TypeError, ValueError):
                        accepts_clarify = False
                    if accepts_clarify:
                        unified_kwargs["clarification_handler"] = _request_clarification
                    out = run_unified(**unified_kwargs)
                elif resolved_mode == "vision":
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

                _record_session_digest(out)
                out["latency_s"] = round(time.time() - t0, 3)
                out["requested_model"] = model_name
                out["fallback_triggered"] = out.get("model_used", model_name) != model_name
                out["state_snapshot"] = collect_daily_state(date_str, vision_sandbox)
                with jobs_lock:
                    job["result"] = out
                    job["status"] = "completed"
            except Exception as exc:
                with jobs_lock:
                    job["error"] = str(exc)
                    job["status"] = "error"
            finally:
                if saved_image_path is not None:
                    saved_image_path.unlink(missing_ok=True)
                for extra_img in clarify_upload_paths:
                    extra_img.unlink(missing_ok=True)
                with jobs_lock:
                    if job["abandoned"]:
                        jobs.pop(job_id, None)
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

    async def post_clarify(request: Any) -> JSONResponse:
        content_type = (request.headers.get("content-type") or "").lower()
        uploaded_path: Optional[Path] = None
        if "multipart/form-data" in content_type:
            try:
                form = await request.form()
            except Exception:
                return JSONResponse({"error": "Invalid multipart form request."}, status_code=400)
            job_id = str(form.get("job_id") or "").strip()
            choice = str(form.get("choice") or "skip").strip()
            custom_text = str(form.get("custom_text") or "").strip()
            upload = form.get("image")
            if isinstance(upload, UploadFile) and (upload.filename or "").strip():
                try:
                    uploaded_path = await run_in_threadpool(
                        validate_and_save_upload, upload, active_upload_dir
                    )
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, status_code=400)
        else:
            try:
                body = await request.json()
            except Exception:
                return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
            job_id = str(body.get("job_id") or "").strip()
            choice = str(body.get("choice") or "skip").strip()
            custom_text = str(body.get("custom_text") or "").strip()

        if choice not in {"accept_estimate", "custom_input", "skip"}:
            if uploaded_path is not None:
                uploaded_path.unlink(missing_ok=True)
            return JSONResponse({"error": f"Invalid clarification choice '{choice}'."}, status_code=400)

        with jobs_lock:
            job = jobs.get(job_id)
            if job is None:
                if uploaded_path is not None:
                    uploaded_path.unlink(missing_ok=True)
                return JSONResponse({"error": "Clarification session expired or not found."}, status_code=404)
            if job["status"] != "needs_clarification":
                if uploaded_path is not None:
                    uploaded_path.unlink(missing_ok=True)
                return JSONResponse({"error": "No pending clarification for this session."}, status_code=409)
            if uploaded_path is not None:
                job["clarify_upload_paths"].append(uploaded_path)
            job["ready_event"].clear()
            job["clarify_decision"] = {
                "choice": choice,
                "custom_text": custom_text,
                "image_path": str(uploaded_path) if uploaded_path is not None else "",
            }
            job["status"] = "running"
        job["clarify_event"].set()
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
        Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
        Route("/health", health, methods=["GET"]),
        Route("/api/models", get_models, methods=["GET"]),
        Route("/api/state", get_state, methods=["GET"]),
        Route("/api/chat", post_chat, methods=["POST"]),
        Route("/api/confirm", post_confirm, methods=["POST"]),
        Route("/api/clarify", post_clarify, methods=["POST"]),
        Route("/api/replay", post_replay, methods=["POST"]),
    ]
    async def _no_stale_static_cache(request: Any, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    return Starlette(
        routes=routes,
        middleware=[Middleware(BaseHTTPMiddleware, dispatch=_no_stale_static_cache)],
    )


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
