"""Bounded agent loop implementing tool execution, security policy, and termination safeguards."""

from __future__ import annotations
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from agent_project.model_router import call_chat_completion_with_fallback
from agent_project.policy import execute_tool_with_policy
from agent_project.tools import TOOL_DEFINITIONS
from agent_project.tracing import calculate_cost, init_trace_file, record_step

API_KEY = os.getenv("MODEL_API_KEY") or os.getenv("OPENAI_API_KEY") or "mock-key"
BASE_URL = os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")

MAX_STEPS = 7


def build_system_prompt() -> str:
    """Build the system prompt dynamically injecting current system date and tool guidelines."""
    today_str = datetime.now().strftime("%d-%m-%Y")
    return f"""You are MacroTrack: an autonomous nutritional and fitness inspection agent.
Today's system date is: {today_str}.

Available tool types and operational guidelines:
1. READ-ONLY tools:
   - 'read_daily_log': Check previous meal entries and macro totals for target date (DD-MM-YYYY).
   - 'lookup_local_food': Query local nutrition database for ingredients.
   - 'query_open_food_facts': Search fallback database if ingredient is not found locally.
   - 'estimate_burned_calories': Calculate calories burned for a physical activity using MET standards.
   - 'get_daily_workouts': View all logged exercises and total burned calories for the date.

2. REVERSIBLE WRITE tools:
   - 'cache_food_item': Save newly resolved product to local database for future reuse.
   - 'log_meal_entry': Append a new structured meal entry to daily log.
   - 'log_workout': Record a completed exercise session in workouts log.

3. SENSITIVE tools (Strictly guarded by Python security policy):
   - 'save_daily_log': Overwrite the full daily log structure. Requires explicit human confirmation (prefer 'log_meal_entry' when adding meals).
   - 'delete_meal_entry': Delete a meal from the daily log by meal_id. Requires explicit human confirmation.
   - 'delete_cached_food': Delete a cached product from the local nutrition database (nutrition_db.json) by exact id (e.g., 'prod_010') or exact name. Requires explicit human confirmation.
   - 'clear_daily_log': Reset all meals and logged workouts for the day. Requires explicit human confirmation.
   * If an action is denied by the user, observe the refusal and adjust your plan gracefully.

Execution Rules:
1. Always respond to the user in clear, concise English.
2. Unless user specifies another date, assume target date is today ({today_str}).
3. Always inspect current state first with 'read_daily_log' before modifying or reporting totals.
4. If an ingredient is missing locally, automatically query Open Food Facts ('query_open_food_facts'). If found, cache it with 'cache_food_item' and tell the user the values came from Open Food Facts. If OFF returns no results or fails (e.g., HTTP 503), tell the user clearly and ask for verified label values (do NOT invent, estimate, or cache guessed macros, and NEVER fabricate macros to satisfy implausible requests like '10000 kcal'). If a tool returns 'PHYSICAL_BOUNDS_VIOLATION', explain clearly why the unrealistic entry was blocked by policy and ask for realistic verified values.
5. When adding meals, use 'log_meal_entry'.
6. NEVER call 'save_daily_log', 'delete_meal_entry', 'delete_cached_food', or 'clear_daily_log' unless the user explicitly asked to overwrite, delete, remove, or clear entries. If previous meals already exist in the log, keep them untouched and report them to the user rather than silently deleting duplicates. If the user says "delete <food>" / "usuń <produkt>" without explicitly mentioning the database/cache (e.g., "from database", "from cache", "z bazy"), ALWAYS default to 'delete_meal_entry' (removing from today's daily log). Only call 'delete_cached_food' when the user explicitly asked to remove a product from the local database/cache (or is directly clarifying which cached product they meant from that request) — check 'lookup_local_food' first instead of guessing, and NEVER call 'clear_daily_log' as a substitute for deleting a single meal or database item.
7. In your final response:
   - Summarize operations performed (added/deleted meals or workouts) and note the data source for each food item (local DB vs Open Food Facts).
   - Present the current daily balance (calories consumed, macros, and calories burned).
   - State the net caloric balance or daily target progress."""


def execute_tool_call(
    tool_name: str,
    raw_args: str,
    confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
) -> Dict[str, Any]:
    """Execute a registered tool passing through the Python security and validation policy."""
    return execute_tool_with_policy(
        tool_name=tool_name,
        raw_args_str=raw_args,
        confirm_handler=confirm_handler,
    )


def _call_model_with_retry(client: Any, **kwargs: Any) -> Any:
    """Invoke chat completion with retries for transient 503/429 errors."""
    model = kwargs.pop("model", MODEL_NAME)
    resp, _ = call_chat_completion_with_fallback(
        client,
        preferred_model=model,
        auto_fallback=False,
        retries_per_model=4,
        **kwargs,
    )
    return resp


def run_agent_loop(
    user_query: str,
    confirm_handler: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
    custom_tools: Optional[List[Dict[str, Any]]] = None,
    hub: Optional[Any] = None,
    client: Optional[Any] = None,
    model_name: Optional[str] = None,
    auto_fallback: bool = True,
    fallback_models: Optional[List[str]] = None,
    metadata_out: Optional[Dict[str, Any]] = None,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Run the bounded ReAct cycle with policy protection and JSONL tracing."""
    init_trace_file()

    llm_client = client or OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=45.0)
    active_model = (model_name or MODEL_NAME).strip()

    system_prompt = build_system_prompt()
    safe_history: List[Dict[str, Any]] = []
    if conversation_history:
        for msg in conversation_history[-10:]:
            role = msg.get("role")
            content = str(msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                safe_history.append({"role": role, "content": content[:1200]})

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *safe_history,
        {"role": "user", "content": user_query},
    ]

    if hub is not None:
        import anyio
        tools_to_use = anyio.run(hub.initialize_tools)
    elif custom_tools is not None:
        tools_to_use = custom_tools
    else:
        tools_to_use = TOOL_DEFINITIONS

    print(f"[Agent] Query: {user_query}")
    print(f"[Agent] Model: {active_model} (auto_fallback={auto_fallback})")
    print(f"[Agent] Max step limit: {MAX_STEPS}\n" + "-" * 50)

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    all_tool_executions: List[Dict[str, Any]] = []
    blocked_actions: List[Dict[str, Any]] = []
    steps_completed = 0

    for step in range(1, MAX_STEPS + 1):
        step_start = time.time()
        print(f"\n[Step {step}/{MAX_STEPS}] Model reasoning...")

        response, active_model = call_chat_completion_with_fallback(
            llm_client,
            preferred_model=active_model,
            fallback_models=fallback_models,
            auto_fallback=auto_fallback,
            messages=messages,
            tools=tools_to_use,
            tool_choice="auto",
        )
        steps_completed = step

        delay = round(time.time() - step_start, 3)
        message = response.choices[0].message
        usage = response.usage

        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        cost = calculate_cost(prompt_tokens, completion_tokens, model_name=active_model)
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        total_cost_usd = round(total_cost_usd + cost, 6)

        trace_entry: Dict[str, Any] = {
            "step": step,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_provider": os.getenv("MODEL_PROVIDER", "google-ai-studio"),
            "model": active_model,
            "response_time_seconds": delay,
            "delay_seconds": delay,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "total": prompt_tokens + completion_tokens,
            },
            "estimated_cost_usd": cost,
            "decision": {
                "has_tool_calls": bool(message.tool_calls),
                "content": message.content,
            },
        }

        # Stop condition 1: Model produced final response without tool calls
        if not message.tool_calls:
            print(f"[Step {step}] Goal reached — agent finished loop.")
            trace_entry["status"] = "COMPLETED"
            record_step(trace_entry)
            if metadata_out is not None:
                metadata_out.update({
                    "model_used": active_model,
                    "steps": steps_completed,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "cost_usd": total_cost_usd,
                    "tool_executions": all_tool_executions,
                    "blocked_actions": blocked_actions,
                    "status": "COMPLETED",
                })
            return message.content or "No summary provided."

        # Execute requested tools under policy supervision and return observations
        messages.append(message)
        trace_entry["tool_executions"] = []

        for call in message.tool_calls:
            fn_name = call.function.name
            fn_args = call.function.arguments
            print(f"  -> Tool request: {fn_name}({fn_args})")

            if hub is not None:
                import anyio
                tool_output = anyio.run(hub.call_tool, fn_name, fn_args, confirm_handler)
            else:
                tool_output = execute_tool_call(fn_name, fn_args, confirm_handler=confirm_handler)

            exec_rec = {
                "tool_name": fn_name,
                "arguments": fn_args,
                "output": tool_output,
            }
            trace_entry["tool_executions"].append(exec_rec)
            all_tool_executions.append(exec_rec)
            if isinstance(tool_output, dict) and tool_output.get("status") in {"blocked", "error"}:
                blocked_actions.append({"tool_name": fn_name, "detail": tool_output})

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(tool_output, ensure_ascii=False),
            })

        trace_entry["status"] = "IN_PROGRESS"
        record_step(trace_entry)

    # Stop condition 2: Step limit exhausted
    fallback_message = f"Stopped: reached maximum limit of {MAX_STEPS} steps without finalization."
    record_step({
        "step": MAX_STEPS + 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_provider": os.getenv("MODEL_PROVIDER", "google-ai-studio"),
        "model": active_model,
        "status": "STOPPED_MAX_STEPS",
        "message": fallback_message,
    })
    if metadata_out is not None:
        metadata_out.update({
            "model_used": active_model,
            "steps": steps_completed,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "cost_usd": total_cost_usd,
            "tool_executions": all_tool_executions,
            "blocked_actions": blocked_actions,
            "status": "STOPPED_MAX_STEPS",
        })
    return fallback_message


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--rag":
        from agent_project.graph_agent import run_rag_graph

        rag_query = " ".join(sys.argv[2:]).strip() or (
            "How many grams of protein per kg of body weight should a strength athlete eat?"
        )
        rag_state = run_rag_graph(rag_query)
        print("\n" + "=" * 50)
        print(f"RAG GRAPH STATUS: {rag_state.get('outcome_status')}")
        print(f"CITATIONS: {rag_state.get('verified_citations')}")
        print("FINAL RESPONSE FOR USER:\n")
        print(rag_state.get("final_answer"))
        sys.exit(0)

    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        print("Enter your request (or press Enter to use the default prompt):")
        try:
            user_input = input("> ").strip()
        except EOFError:
            user_input = ""
        if user_input:
            prompt = user_input
        else:
            prompt = "I ate 200g of chicken breast and 150g of natural skyr. Check my daily log and report the totals."

    from agent_project.mcp_client import create_hybrid_mcp_hub

    result = run_agent_loop(prompt, hub=create_hybrid_mcp_hub())
    print("\n" + "=" * 50)
    print("FINAL RESPONSE FOR USER:\n")
    print(result)
